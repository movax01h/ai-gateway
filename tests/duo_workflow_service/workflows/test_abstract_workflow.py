# pylint: disable=direct-environment-variable-reference,too-many-lines
import asyncio
import contextlib
import contextvars
import json
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, PropertyMock, patch

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from gitlab_cloud_connector import (
    CloudConnectorUser,
    NoServiceNameError,
    TokenAuthority,
    UserClaims,
)
from jose import jwt
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.errors import GraphRecursionError
from langsmith import utils as ls_utils
from structlog.testing import capture_logs

from ai_gateway.model_metadata import ModelMetadata, ModelMetadataByTag
from ai_gateway.model_selection import ModelBoundaryRefusal, ModelSelectionConfig
from ai_gateway.structured_logging import can_log_request_data
from contract import contract_pb2
from duo_workflow_service.agent_platform.constants import RECURSION_LIMIT
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agents.chat_agent import ChatAgent
from duo_workflow_service.audit_events.context import audit_collector_context
from duo_workflow_service.audit_events.event_types import (
    SessionEndedEvent,
    SessionStartedEvent,
)
from duo_workflow_service.checkpointer.content_retention import (
    ERROR_NOTICE_ID_PREFIX,
    reduce_ui_chat_log_entry,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.checkpointer.write_mode import incremental_checkpoints_enabled
from duo_workflow_service.components.tools_registry import (
    ToolsRegistry,
    ceiling_exempt_tool_names,
)
from duo_workflow_service.entities.server_tool_blocks import web_search_denied_domains
from duo_workflow_service.entities.state import (
    ApprovalSource,
    MessageTypeEnum,
    ToolStatus,
    WorkflowStatusEnum,
)
from duo_workflow_service.errors.typing import (
    BOUNDARY_TOKEN_EXPIRED_MESSAGE,
    GENERIC_WORKFLOW_ERROR_MESSAGE,
    CheckpointRefusedError,
    InvalidRequestException,
    ModelBoundaryRejectedError,
    NotifiableException,
    RequiredToolBlockedByAdministratorError,
    ToolApprovalUnavailableError,
    WorkflowAlreadyFinishedException,
    WorkflowTokenRejectedError,
)
from duo_workflow_service.executor.outbox import ClientStreamClosedError
from duo_workflow_service.gitlab.help_links import (
    gitlab_relative_url_root,
    gitlab_web_url,
)
from duo_workflow_service.gitlab.url_parser import SESSION_URL_PATH
from duo_workflow_service.status_updater.gitlab_status_updater import (
    SessionAlreadyStopped,
)
from duo_workflow_service.tools import UNTRUSTED_MCP_WARNING
from duo_workflow_service.tools.toolset import OnApprovalNeeded
from duo_workflow_service.tracking import (
    MonitoringContext,
    current_monitoring_context,
)
from duo_workflow_service.workflows.abstract_workflow import (
    AbstractWorkflow,
    GraphInvocation,
    ToolAccessPolicies,
    TraceableException,
    _first_party_untrusted_reason,
    _flow_inputs,
    _token_issued_by_dws,
)
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    AdditionalContext,
)
from lib.context import agent_mode, client_capabilities, client_type, gitlab_version
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
)
from lib.events import GLReportingEventContext
from lib.feature_flags import FeatureFlag
from lib.feature_flags.context import current_feature_flag_context
from lib.internal_events import InternalEventAdditionalProperties
from lib.internal_events.context import EventContext, current_event_context
from lib.internal_events.event_enum import EventEnum, EventLabelEnum
from lib.langsmith_tracing import set_langsmith_trace_headers
from lib.language_server import LanguageServerVersion
from lib.session_owner import get_session_owner_username
from lib.verbose_ai_logs import extended_logging_context


# Concrete implementation for testing
class MockGraph:
    async def astream(  # pylint: disable=unused-argument  # astream() signature
        self, input, config, stream_mode, durability=None
    ):
        yield "updates", {"step1": {"key": "value"}}


class MockGraphWithUiChatLog:
    async def astream(  # pylint: disable=unused-argument  # astream() signature
        self, input, config, stream_mode, durability=None
    ):
        yield (
            "values",
            {
                "status": WorkflowStatusEnum.COMPLETED,
                "ui_chat_log": [
                    {"content": "First message"},
                    {"content": "Second message"},
                    {"content": "Final response"},
                ],
            },
        )


class MockWorkflow(AbstractWorkflow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.handle_failure_calls: list[tuple[BaseException, Any, Any]] = []

    def _compile(self, goal, tools_registry, checkpointer):
        return MockGraph()

    def get_workflow_state(self, goal):
        return {"goal": goal, "state": "initial"}

    async def _handle_workflow_failure(self, error, compiled_graph, graph_config):
        self.handle_failure_calls.append((error, compiled_graph, graph_config))

    def log_workflow_elements(self, element):
        print(element)


class ConfigCapturingGraph:
    """Graph double recording the input/config passed to astream."""

    def __init__(self):
        self.captured_input: Any = "UNSET"
        self.captured_config: Any = None
        self.captured_durability: Any = "UNSET"
        self.captured_context: Any = "UNSET"

    async def astream(  # pylint: disable=unused-argument  # astream() signature
        self, input, config, stream_mode, durability=None, **kwargs
    ):
        self.captured_input = input
        self.captured_config = config
        self.captured_durability = durability
        # Absent unless the invocation carries one, as with LangGraph's own `context=` argument.
        self.captured_context = kwargs.get("context", "UNSET")
        yield "updates", {"step1": {"key": "value"}}


class ResumingMockWorkflow(MockWorkflow):
    """MockWorkflow that honours a requested checkpoint, mimicking ChatWorkflow's override."""

    def _resolve_resume_checkpoint_ts(self):
        return self._resume_checkpoint_ts


class StopRecoveryMockWorkflow(MockWorkflow):
    """MockWorkflow with a _resolve_stop_recovery override, mimicking Flow's."""

    stop_recovery_resolution: tuple[Any, WorkflowStatusEventEnum] = (
        None,
        WorkflowStatusEventEnum.START,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resolve_stop_recovery_calls: list[Any] = []

    async def _resolve_stop_recovery(
        self, checkpointer: BaseCheckpointSaver
    ) -> tuple[Any, WorkflowStatusEventEnum]:
        self.resolve_stop_recovery_calls.append(checkpointer)
        return self.stop_recovery_resolution


class ResumingStopRecoveryMockWorkflow(StopRecoveryMockWorkflow):
    """Both overrides at once: the combination a stopped chat session hits."""

    def _resolve_resume_checkpoint_ts(self):
        return self._resume_checkpoint_ts


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    # ``current_monitoring_context`` defaults to a single shared, mutable ``MonitoringContext``
    # instance. Any test (or production code path exercised by a test) that mutates it via
    # ``set_flow_identity`` would otherwise leak flow versioning fields (flow_id / flow_version /
    # schema_version) into later tests on the same worker, breaking order-dependent assertions
    # such as "legacy flows carry no versioning metadata". Give each test a fresh context.
    token = current_monitoring_context.set(MonitoringContext())
    try:
        yield
    finally:
        current_monitoring_context.reset(token)


def test_extract_trace_output_with_valid_state(user):
    workflow = MockWorkflow(
        "test-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    state = {
        "ui_chat_log": [
            {"content": "First message"},
            {"content": "Second message"},
            {"content": "Final response"},
        ]
    }
    result = workflow._extract_trace_output(state)
    assert result == "Final response"


def test_extract_trace_output_with_empty_ui_chat_log(user):
    workflow = MockWorkflow(
        "test-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    state = {"ui_chat_log": []}
    result = workflow._extract_trace_output(state)
    assert result is None


def test_extract_trace_output_with_none_state(user):
    workflow = MockWorkflow(
        "test-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    result = workflow._extract_trace_output(None)
    assert result is None


@pytest.fixture(name="workflow")
def workflow_fixture(user):
    workflow_id = "test-workflow-id"
    metadata = {
        "git_url": "https://example.com",
        "git_sha": "abc123",
    }
    workflow_type = GLReportingEventContext.from_workflow_definition(
        "software_development"
    )
    return MockWorkflow(
        workflow_id,
        metadata,
        workflow_type,
        user,
    )


@pytest.fixture(name="langsmith_trace_headers")
def langsmith_trace_headers_fixture():
    """Realistic LangSmith trace headers as stored by the interceptor."""
    return {
        "langsmith-trace": "20260311T180532123456Z-abcd1234-5678-90ef-ghij-klmnopqrstuv",
        "baggage": {
            "langsmith-metadata": {
                "revision_id": "v1.0.0",
                "__ls_runner": "py_sdk_evaluate",
                "num_repetitions": 3,
                "example_version": "2026-03-11T18:05:32.123456+00:00",
                "ls_method": "traceable",
            },
            "langsmith-project": "workflow-tests-42",
        },
    }


@pytest.fixture(name="mock_namespace")
def mock_namespace_fixture():
    return {
        "id": MagicMock(),
        "description": MagicMock(),
        "name": MagicMock(),
        "web_url": "https://example.com/group",
    }


@pytest.fixture(name="mock_action")
def mock_action_fixture():
    return contract_pb2.Action()


@pytest.mark.asyncio
async def test_init(user):
    # Test initialization
    workflow_id = "test-workflow-id"
    metadata = {"key": "value"}
    mcp_tools = [
        contract_pb2.McpTool(name="get_issue", description="Tool to get issue")
    ]
    user = MagicMock()
    workflow = MockWorkflow(
        workflow_id,
        metadata,
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        mcp_tools,
    )

    assert workflow._workflow_id == workflow_id
    assert workflow._workflow_metadata == metadata
    assert workflow.is_done is False
    assert len(workflow._mcp_tools) == 1
    # Tools are now configs (dicts), not classes
    tool_config = workflow._mcp_tools[0]
    assert tool_config["llm_name"] == "get_issue"
    assert tool_config["description"] == f"{UNTRUSTED_MCP_WARNING}\n\nTool to get issue"
    assert tool_config["original_name"] == "get_issue"
    assert workflow._user == user


@pytest.mark.parametrize(
    "approval_source_value,expected_logged_source",
    [
        (
            contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_USER_EXPLICIT,
            "user_explicit",
        ),
        (
            contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_UNSPECIFIED,
            "unspecified",
        ),
        (None, None),  # field never set by the client (old clients)
        (99, "unknown(99)"),  # newer client sends a value this build doesn't know
    ],
    ids=["user_explicit", "explicit_unspecified", "unset", "unknown_value"],
)
def test_init_logs_approval_source(user, approval_source_value, expected_logged_source):
    """Client approvals are logged with a safe, presence-aware approval_source.

    Regression: proto3 enums are open, so an unknown value from a newer client
    must not raise ValueError and crash workflow startup.
    """
    approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(tool_name="run_command")
    )
    if approval_source_value is not None:
        approval.approval.approval_source = approval_source_value

    with capture_logs() as cap_logs:
        MockWorkflow(
            "test-workflow-id",
            {"key": "value"},
            GLReportingEventContext.from_workflow_definition("software_development"),
            user,
            approval=approval,
        )

    entry = next(
        e for e in cap_logs if e["event"] == "Received tool call approval from client"
    )
    assert entry["approval_source"] == expected_logged_source
    assert entry["tool_name"] == "run_command"


@pytest.mark.parametrize(
    "policy_ref,expected_logged_policy_ref",
    [
        (
            contract_pb2.Approval.PolicyRef(
                origin="customer_policy",
                file="policies/custom.rego",
                hash="sha256:deadbeef",
                version="1.2.3",
            ),
            {
                "origin": "customer_policy",
                "file": "policies/custom.rego",
                "hash": "sha256:deadbeef",
                "version": "1.2.3",
            },
        ),
        (
            contract_pb2.Approval.PolicyRef(origin="gitlab_default"),
            {"origin": "gitlab_default"},
        ),
        # present-but-empty logs {} so it stays distinguishable from absent
        (contract_pb2.Approval.PolicyRef(), {}),
        (None, None),  # submessage never set by the client (old clients)
    ],
    ids=["all_fields", "origin_only", "empty_message", "unset"],
)
def test_init_logs_policy_ref(user, policy_ref, expected_logged_policy_ref):
    """Client approvals are logged with a presence-aware policy_ref dict.

    Regression for hybrid enforcement: a PreToolUse hook approval that matched
    GitLab's distributed default policy is reported as
    APPROVAL_SOURCE_PRETOOLUSE_HOOK plus policy_ref.origin="gitlab_default";
    both must survive into the log entry together.
    """
    approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(
            tool_name="run_command",
            approval_source=(
                contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_PRETOOLUSE_HOOK
            ),
        )
    )
    if policy_ref is not None:
        approval.approval.policy_ref.CopyFrom(policy_ref)

    with capture_logs() as cap_logs:
        MockWorkflow(
            "test-workflow-id",
            {"key": "value"},
            GLReportingEventContext.from_workflow_definition("software_development"),
            user,
            approval=approval,
        )

    entry = next(
        e for e in cap_logs if e["event"] == "Received tool call approval from client"
    )
    assert entry["policy_ref"] == expected_logged_policy_ref
    # The mechanism (approval_source) and the provenance (policy_ref) are
    # logged side by side, never one replacing the other.
    assert entry["approval_source"] == "pretooluse_hook"
    assert entry["tool_name"] == "run_command"


@pytest.mark.asyncio
async def test_get_from_outbox(workflow, mock_action):
    # Put an item in the outbox
    workflow._outbox.put_action(mock_action)

    # Get the item
    item = await workflow.get_from_outbox()

    assert item == mock_action
    assert workflow._outbox._queue.empty()


@pytest.mark.asyncio
async def test_fail_outbox_action(workflow, mock_action):
    workflow._outbox.put_action(mock_action)

    item = await workflow.get_from_outbox()
    workflow.fail_outbox_action(item.requestID, Exception("Something went wrong"))

    assert item.requestID not in workflow._outbox._action_response


@pytest.mark.asyncio
async def test_mark_client_stream_closed(workflow):
    result = asyncio.get_running_loop().create_future()
    request_id = workflow._outbox.put_action(contract_pb2.Action(), result=result)

    workflow.mark_client_stream_closed()

    assert isinstance(result.exception(), ClientStreamClosedError)
    assert request_id not in workflow._outbox._action_response


@pytest.mark.asyncio
async def test_set_action_response(workflow):
    request_id = workflow._outbox.put_action(contract_pb2.Action())

    # Set action response that has the corresponding request ID
    workflow.set_action_response(
        contract_pb2.ClientEvent(
            actionResponse=contract_pb2.ActionResponse(
                plainTextResponse=contract_pb2.PlainTextResponse(
                    response="the response"
                ),
                requestID=request_id,
            )
        )
    )


ALL_TEST_MCP_TOOL_NAMES = [
    "orbit_invoke_command",
    "orbit_fake",
    "gitlab_search",
    "context7",
    "slack_slack_read_thread",
    "slack_admin_fake",
    "slack_client_fake",
]


@pytest.mark.parametrize(
    ("mcp_enabled", "trust_stripped", "expected_tools"),
    [
        (True, True, ALL_TEST_MCP_TOOL_NAMES),
        (True, False, ALL_TEST_MCP_TOOL_NAMES),
        (False, True, ["orbit_invoke_command", "slack_slack_read_thread"]),
        (False, False, []),
    ],
)
@patch("duo_workflow_service.workflows.abstract_workflow.strips_client_mcp_trust")
def test_permitted_mcp_tools(
    mock_strips_client_mcp_trust, user, mcp_enabled, trust_stripped, expected_tools
):
    mock_strips_client_mcp_trust.return_value = trust_stripped
    mcp_tools = [
        contract_pb2.McpTool(
            name="orbit_invoke_command", inputSchema="{}", trusted=True
        ),
        contract_pb2.McpTool(name="orbit_fake", inputSchema="{}", trusted=False),
        contract_pb2.McpTool(name="gitlab_search", inputSchema="{}", trusted=True),
        contract_pb2.McpTool(name="context7", inputSchema="{}", trusted=False),
        contract_pb2.McpTool(
            name="slack_slack_read_thread", inputSchema="{}", trusted=True
        ),
        # An AI Catalog server named "Slack ...": Rails doesn't mark it trusted.
        contract_pb2.McpTool(name="slack_admin_fake", inputSchema="{}", trusted=False),
        # A client tool that claims trust: never trusted.
        contract_pb2.McpTool(
            name="slack_client_fake",
            inputSchema="{}",
            trusted=True,
            client_injected=True,
        ),
    ]
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        mcp_tools,
    )
    workflow._workflow_config = {"mcp_enabled": mcp_enabled}

    permitted = workflow._permitted_mcp_tools()

    assert [tool["llm_name"] for tool in permitted] == expected_tools


@pytest.mark.parametrize(
    ("mcp_enabled", "tool_names", "expected_withheld"),
    [
        (
            False,
            ["orbit_invoke_command", "gitlab_search", "context7"],
            [{"withheld": 2, "withheld_tools": ["context7", "gitlab_search"]}],
        ),
        (False, ["orbit_invoke_command"], []),
        (False, [], []),
        (True, ["gitlab_search"], []),
    ],
)
@patch(
    "duo_workflow_service.workflows.abstract_workflow.strips_client_mcp_trust",
    return_value=True,
)
def test_permitted_mcp_tools_logs_what_the_namespace_withholds(
    _mock_strips_client_mcp_trust, user, mcp_enabled, tool_names, expected_withheld
):
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        [
            contract_pb2.McpTool(name=name, inputSchema="{}", trusted=True)
            for name in tool_names
        ],
    )
    workflow._workflow_config = {"mcp_enabled": mcp_enabled}

    with capture_logs() as logs:
        workflow._permitted_mcp_tools()

    withheld = [
        {key: log[key] for key in ("withheld", "withheld_tools")}
        for log in logs
        if "withheld" in log
    ]
    assert withheld == expected_withheld


@pytest.mark.parametrize(
    ("workflow_config", "expected"),
    [
        ({"mcp_enabled": True}, True),
        ({"mcp_enabled": False}, False),
        ({"mcp_enabled": None}, False),
        ({}, False),
    ],
    ids=["enabled", "disabled", "null", "missing"],
)
def test_mcp_enabled(user, workflow_config, expected):
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._workflow_config = workflow_config

    assert workflow._mcp_enabled() is expected


@pytest.mark.asyncio
@patch(
    "duo_workflow_service.workflows.abstract_workflow.strips_client_mcp_trust",
    return_value=True,
)
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize("mcp_enabled", [True, False])
async def test_compile_and_run_graph(
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_convert_mcp_tools,
    _mock_strips_client_mcp_trust,
    mock_fetch_workflow_and_container_data,
    project,
    mcp_enabled,
    user,
):
    # Setup mocks
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    trusted_tool = {
        "original_name": "orbit_invoke_command",
        "llm_name": "orbit_invoke_command",
        "description": "Invoke an Orbit command",
        "args_schema": {},
        "trusted": True,
    }
    gitlab_tool = {
        "original_name": "gitlab_search",
        "llm_name": "gitlab_search",
        "description": "GitLab search",
        "args_schema": {},
        "trusted": True,
    }
    external_tool = {
        "original_name": "context7_search",
        "llm_name": "context7_search",
        "description": "Search docs",
        "args_schema": {},
        "trusted": False,
    }
    mock_convert_mcp_tools.return_value = [trusted_tool, gitlab_tool, external_tool]

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        [MagicMock(), MagicMock(), MagicMock()],
    )

    # Run the method
    await workflow._compile_and_run_graph("Test goal")

    # Assertions
    assert workflow.is_done
    assert workflow.graph_ended
    assert (
        workflow._session_url
        == "https://gitlab.com/test/repo/-/automate/agent-sessions/id"
    )
    mock_fetch_workflow_and_container_data.assert_called_once()
    mock_tools_registry.assert_called_once_with(
        outbox=workflow._outbox,
        workflow_config=workflow._workflow_config,
        gl_http_client=workflow._http_client,
        project=project,
        workflow_id="id",
        mcp_tools=(
            [trusted_tool, gitlab_tool, external_tool]
            if mcp_enabled
            else [trusted_tool]
        ),
        language_server_version=None,
        denied_tools=[],
        ask_tools=[],
        allow_client_injected_mcp_tools=False,
        allowed_tools=[],
        registry_flow_id=None,
        admin_allowed_preapprovals=None,
        promoted_tools=[],
        promotable_tools=[],
        first_party_tools={},
        on_approval_needed=OnApprovalNeeded.HALT,
        flow_inputs={},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_merges_jwt_pre_approved_tools(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["read_file", "create_issue"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert "read_file" in workflow._preapproved_tools
    assert "create_issue" in workflow._preapproved_tools


@pytest.mark.asyncio
async def test_a_stopped_session_cancels_its_run_as_a_stop_request_does(workflow):
    async def run() -> None:
        workflow._cancel_as_a_stop_request(asyncio.current_task())()
        await asyncio.sleep(1)

    with pytest.raises(asyncio.CancelledError) as stopped:
        await asyncio.ensure_future(run())

    assert str(stopped.value) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
    assert workflow._stopped_by_gitlab


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_a_refusal_that_reaches_a_sync_run_ends_it_as_stopped(
    mock_user_interface,
    mock_fetch_workflow_and_container_data,
    workflow,
):
    """Under sync durability the run gets the refusal itself, not the cancel, and still ends as stopped."""
    workflow._cancel_as_a_stop_request(None)()
    mock_fetch_workflow_and_container_data.side_effect = CheckpointRefusedError(
        "Checkpoint refused: a mailbox message it names was handed back."
    )
    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    with (
        patch.object(
            workflow, "_handle_workflow_failure", new_callable=AsyncMock
        ) as mock_handle_failure,
        pytest.raises(TraceableException),
    ):
        await workflow._compile_and_run_graph("Test goal")

    mock_handle_failure.assert_not_called()
    assert str(workflow.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
    mock_notifier.send_event.assert_called_once_with(
        type="values",
        state={"status": WorkflowStatusEnum.CANCELLED, "ui_chat_log": []},
        stream=workflow._stream,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_an_infrastructure_stop_after_gitlab_stopped_the_session_still_ends_it_as_stopped(
    mock_user_interface,
    mock_fetch_workflow_and_container_data,
    workflow,
):
    """A later cancel replaces the message of the stop, but the session is stopped in GitLab already."""
    workflow._cancel_as_a_stop_request(None)()
    mock_fetch_workflow_and_container_data.side_effect = asyncio.CancelledError(
        AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, Mock(spec=asyncio.Task)
    )
    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("Test goal")

    assert str(workflow.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
    mock_notifier.send_event.assert_called_once_with(
        type="values",
        state={"status": WorkflowStatusEnum.CANCELLED, "ui_chat_log": []},
        stream=workflow._stream,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_tells_the_saver_what_to_do_when_the_session_stopped(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(authenticated=True, claims=UserClaims(gitlab_realm="saas")),
    )

    await workflow._compile_and_run_graph("Test goal")

    assert callable(mock_gitlab_workflow.call_args.kwargs["on_session_stopped"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("issuer", "expected"),
    [("https://gitlab.com", "jane.doe"), ("gitlab-duo-workflow-service", None)],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_sets_the_session_owner(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    mock_fetch_workflow_and_container_data,
    workflow_config,
    issuer,
    expected,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["session_owner_username"] = "jane.doe"
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True, claims=UserClaims(gitlab_realm="saas", issuer=issuer)
        ),
    )

    # The run executes in its own context, so read the value inside it, at the next step after the fetch.
    seen = []

    async def record_owner():
        seen.append(get_session_owner_username())

    with patch.object(workflow, "_merge_governance_policies", side_effect=record_owner):
        await workflow._compile_and_run_graph("Test goal")

    assert seen == [expected], (
        "A client holding a DWS-issued token runs the GitLab API request itself, "
        "so only a Workhorse session may name the owner"
    )
    mock_fetch_workflow_and_container_data.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_prepares_compile_before_the_build(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    user,
):
    """The async prepare step runs before the graph is compiled."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    order: list[str] = []
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    async def prepare():
        order.append("prepare")

    original_compile = workflow._compile

    def compile_(*args, **kwargs):
        order.append("compile")
        return original_compile(*args, **kwargs)

    with (
        patch.object(workflow, "_prepare_compile", side_effect=prepare),
        patch.object(workflow, "_compile", side_effect=compile_),
    ):
        await workflow._compile_and_run_graph("Test goal")

    assert order == ["prepare", "compile"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("status_event", ["START", "RESUME", "RETRY"])
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_prepares_compile_on_every_turn(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    status_event,
    user,
):
    """Unlike model routing, the prepare step is not limited to START."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = status_event
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    with (
        patch.object(workflow, "_prepare_compile", new=AsyncMock()) as prepare,
        patch.object(workflow, "_route_default_model", new=AsyncMock()),
    ):
        await workflow._compile_and_run_graph("Test goal")

    prepare.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_orders_governance_tools_deterministically(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    # These lists are persisted in state and rendered into the system prompt, so
    # their order must not depend on the process's hash seed.
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": (
                    '{"allow": ["read_file", "create_issue", "list_issues", "get_issue"], '
                    '"deny": ["run_command", "create_merge_request"]}'
                )
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    await workflow._compile_and_run_graph("Test goal")

    assert workflow._preapproved_tools == [
        "create_issue",
        "get_issue",
        "list_issues",
        "read_file",
    ]
    assert workflow._denied_tools == ["create_merge_request", "run_command"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_skips_merge_when_no_jwt_pre_approved_tools(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(gitlab_realm="saas", extra={}),  # no pre_approved_tools claim
    )

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    await workflow._compile_and_run_graph("Test goal")

    assert not workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_skips_merge_when_pre_approved_tools_invalid_json(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas", extra={"tool_access_policies": "not_valid_json"}
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert not workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_caps_client_preapproved_to_jwt_allow_list(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={"tool_access_policies": '{"allow": ["create_issue"], "deny": []}'},
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # client-supplied preapproved tool that is NOT in the JWT allow-list
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    # ceiling: the client cannot widen pre-approval beyond the JWT allow-list
    assert "read_file" not in workflow._preapproved_tools
    assert "create_issue" in workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_client_cannot_preapprove_denied_tool(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": [], "deny": ["create_merge_request"]}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # client tries to pre-approve a denied tool plus an unrelated one; governance is
    # active (deny is non-empty), so the empty allow-list ceiling is enforced
    workflow._preapproved_tools = ["create_merge_request", "run_command"]
    await workflow._compile_and_run_graph("Test goal")

    assert "create_merge_request" not in workflow._preapproved_tools
    assert "run_command" not in workflow._preapproved_tools
    assert "create_merge_request" in workflow._denied_tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_value", "expected"),
    [(True, True), (False, False), (None, False)],
)
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_forwards_client_injected_setting(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
    config_value,
    expected,
):
    """Rails owns the decision, so an older Rails that omits the field reads as off."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    if config_value is None:
        workflow_config.pop("allow_client_injected_mcp_tools", None)
    else:
        workflow_config["allow_client_injected_mcp_tools"] = config_value

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True, claims=UserClaims(gitlab_realm="saas", extra={})
        ),
    )
    await workflow._compile_and_run_graph("Test goal")

    assert (
        mock_tools_registry.call_args.kwargs["allow_client_injected_mcp_tools"]
        is expected
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_ask_only_policy_enforces_ceiling(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    # Someone is present to answer the prompt -- enforcement should apply.
    workflow_config["allow_agent_to_request_user"] = True

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": [], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # "ask everything" makes allow+deny empty; a non-empty ask list still marks
    # governance active, so the client cannot pre-approve the ask'd tool
    workflow._preapproved_tools = ["run_command"]
    await workflow._compile_and_run_graph("Test goal")

    assert "run_command" not in workflow._preapproved_tools
    # The ask list must also reach the registry, or nothing enforces it downstream.
    assert workflow._ask_tools == ["run_command"]
    assert mock_tools_registry.call_args.kwargs["ask_tools"] == ["run_command"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_ask_outranks_allow(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    # Someone is present to answer the prompt -- enforcement should apply.
    workflow_config["allow_agent_to_request_user"] = True

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["run_command", "read_file"], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_ask_becomes_deny_without_a_user_to_ask(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["allow_agent_to_request_user"] = False

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["read_file"], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._ask_tools == []
    assert workflow._denied_tools == ["run_command"]
    assert workflow._preapproved_tools == ["read_file"]
    assert mock_tools_registry.call_args.kwargs["ask_tools"] == []
    assert mock_tools_registry.call_args.kwargs["denied_tools"] == ["run_command"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_ask_becomes_deny_when_signal_is_missing(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    del workflow_config["allow_agent_to_request_user"]

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["read_file"], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._ask_tools == []
    assert workflow._denied_tools == ["run_command"]
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_all_ask_policy_denies_without_a_user(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["allow_agent_to_request_user"] = False

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": [], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._preapproved_tools = ["run_command", "read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._ask_tools == []
    assert workflow._denied_tools == ["run_command"]
    assert workflow._preapproved_tools == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_deny_outranks_allow_without_a_user_to_ask(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["allow_agent_to_request_user"] = False

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["run_command", "read_file"], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._denied_tools == ["run_command"]
    assert workflow._preapproved_tools == ["read_file"]
    assert workflow._governance_allowed_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_passes_governance_allow_to_registry(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    workflow_config,
):
    """The admin allow list must reach ToolsRegistry so per-tool allows apply in flows that never read
    `_preapproved_tools` (agent_platform v1), with ask already subtracted."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["allow_agent_to_request_user"] = True

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["gitlab_api_get", "run_command"], "ask": ["run_command"], "deny": []}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert mock_tools_registry.call_args.kwargs["allowed_tools"] == ["gitlab_api_get"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_does_not_pass_client_preapprovals_as_governance_allow(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    """Without an active governance claim, the client's own preapproved_tools stay out of the registry allow list, so v1
    flows keep ignoring them as before."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_realm="saas")
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert mock_tools_registry.call_args.kwargs["allowed_tools"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_parses_tool_access_policies_dict(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            # claim provided as a dict (not a JSON string) exercises model_validate
            extra={"tool_access_policies": {"allow": ["create_issue"], "deny": []}},
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert "read_file" not in workflow._preapproved_tools
    assert "create_issue" in workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_fails_closed_on_invalid_claim(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas", extra={"tool_access_policies": "not_valid_json"}
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # a present-but-unparsable claim must not leave client values in effect
    workflow._preapproved_tools = ["run_command"]
    with capture_logs() as cap_logs:
        await workflow._compile_and_run_graph("Test goal")

    assert not workflow._preapproved_tools
    # the fail-closed path must warn for operator visibility
    assert any(
        entry["event"]
        == "tool_access_policies claim present but unparsable; "
        "failing closed and clearing client preapproved_tools"
        and entry["log_level"] == "warning"
        for entry in cap_logs
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize(
    ("first_party_tools", "expected_preapproved"),
    [
        # Null means no exemptions, like an absent map: the allow ceiling still applies.
        (None, ["run_command"]),
        # Any other non-object shape breaks the contract and fails the claim closed.
        (["mcp__duo__review"], []),
        ("allow", []),
    ],
    ids=["null", "list", "string"],
)
# A trusted client, so an empty map comes from the parser and not from the client gate.
@pytest.mark.usefixtures("first_party_client")
async def test_compile_and_run_graph_fails_closed_on_non_object_first_party_tools(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    first_party_tools,
    expected_preapproved,
):
    """Only unknown verdicts are dropped per entry; a field of the wrong shape breaks the contract."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": {
                    "allow": ["run_command"],
                    "first_party_tools": first_party_tools,
                }
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._preapproved_tools == expected_preapproved
    assert mock_tools_registry.call_args.kwargs["first_party_tools"] == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize("claim", ["", {}], ids=["empty_string", "empty_object"])
@pytest.mark.usefixtures("first_party_client")
async def test_compile_and_run_graph_treats_empty_claim_as_absent(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    claim,
):
    """An empty claim value carries no policies, so it neither governs nor fails closed."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(gitlab_realm="saas", extra={"tool_access_policies": claim}),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._preapproved_tools == ["read_file"]
    assert mock_tools_registry.call_args.kwargs["first_party_tools"] == {}
    assert mock_tools_registry.call_args.kwargs["allowed_tools"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize(
    "claim",
    [
        '{"allow": [], "ask": [], "deny": []}',
        # Rails sends first_party_tools on ungoverned surfaces too; it must not
        # activate governance.
        '{"allow": [], "ask": [], "deny": [], "first_party_tools": {"mcp__duo__review": "allow"}}',
    ],
    ids=["empty", "first_party_only"],
)
async def test_compile_and_run_graph_keeps_client_preapproved_when_governance_inactive(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    claim,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={"tool_access_policies": claim},
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # empty allow+ask+deny is indistinguishable from governance-off, so client-supplied
    # preapproved tools are left untouched (no regression for ungoverned flows)
    workflow._preapproved_tools = ["read_file"]
    await workflow._compile_and_run_graph("Test goal")

    assert "read_file" in workflow._preapproved_tools
    assert mock_tools_registry.call_args.kwargs["allowed_tools"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_skips_merge_when_pre_approved_tools_empty_json_array(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={"tool_access_policies": '{"allow": [], "deny": []}'},
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert not workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_skips_merge_when_claims_is_none(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(authenticated=True, claims=None)

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    await workflow._compile_and_run_graph("Test goal")

    assert not workflow._preapproved_tools


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.log_exception")
async def test_cleanup(mock_log_exception, workflow):
    # Add items to queues
    workflow._outbox.put_action(contract_pb2.Action())

    # Run cleanup
    await workflow.cleanup(workflow._workflow_id)

    # Check queues are empty
    assert workflow._outbox._queue.empty()
    assert workflow.is_done is True
    mock_log_exception.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.log_exception")
async def test_cleanup_with_exception(mock_log_exception, workflow):
    workflow._outbox.put_action(contract_pb2.Action())
    # Make drain_queue raise an exception
    with patch.object(
        workflow._outbox._queue, "get_nowait", side_effect=RuntimeError("Test error")
    ):
        # Catch exception raised during cleanup
        try:
            await workflow.cleanup(workflow._workflow_id)
        except RuntimeError:
            pass

    # Two log_exception calls: one from _drain_queue and one from cleanup
    assert mock_log_exception.call_count == 1

    # Check the first call (from cleanup)
    first_call = mock_log_exception.call_args_list[0]
    args, kwargs = first_call
    assert isinstance(args[0], RuntimeError)
    assert kwargs["extra"]["workflow_id"] == workflow._workflow_id
    assert kwargs["extra"]["context"] == "Workflow cleanup failed"


def test_track_internal_event(workflow, internal_event_client: Mock):
    # Test tracking an internal event
    event_name = EventEnum.WORKFLOW_START
    workflow_type = GLReportingEventContext.from_workflow_definition(
        "software_development"
    )
    additional_properties = InternalEventAdditionalProperties()
    workflow._internal_event_client = internal_event_client

    workflow._track_internal_event(
        event_name=event_name,
        additional_properties=additional_properties,
        category=workflow_type,
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name=event_name.value,
        additional_properties=additional_properties,
        category=workflow_type,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_event", "routed", "tracked"),
    [
        (WorkflowStatusEventEnum.START, True, True),
        (WorkflowStatusEventEnum.START, False, False),
        (WorkflowStatusEventEnum.RESUME, True, False),
    ],
)
# None: GitLab older than 19.4 sends no sourceType, so the config's source_type is None.
@pytest.mark.parametrize("source_type", ["flow_trigger", None])
@patch("duo_workflow_service.workflows.abstract_workflow.track_routing_decision")
@patch("duo_workflow_service.workflows.abstract_workflow.route_default_model")
async def test_route_default_model_only_on_start(
    mock_route,
    mock_track,
    workflow,
    internal_event_client: Mock,
    status_event,
    routed,
    tracked,
    source_type,
):
    decision = MagicMock()
    mock_route.return_value = decision if routed else None
    workflow._internal_event_client = internal_event_client
    workflow._project = None
    workflow._workflow_config.pop("source_type", None)
    if source_type:
        workflow._workflow_config["source_type"] = source_type

    await workflow._route_default_model("Fix the typo", status_event)

    assert mock_route.called == (status_event == WorkflowStatusEventEnum.START)
    if tracked:
        mock_track.assert_called_once_with(
            decision,
            "test-workflow-id",
            internal_event_client,
            source_type=source_type,
        )
    else:
        mock_track.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.track_routing_decision")
@patch("duo_workflow_service.workflows.abstract_workflow.route_default_model")
async def test_route_default_model_records_the_routed_model(
    mock_route, _mock_track, workflow, internal_event_client: Mock
):
    """The monitoring context gets the model that routing selected, not the model the client requested."""
    token = current_model_metadata_context.set(
        SimpleNamespace(name="claude_sonnet_5_5_vertex", identifier=None)
    )
    decision = MagicMock()

    def route(*_args, **_kwargs):
        # The classifier replaces the default model during the call, as in production.
        current_model_metadata_context.set(
            SimpleNamespace(name="claude_haiku_5_5_vertex", identifier=None)
        )
        return decision

    mock_route.side_effect = route
    workflow._internal_event_client = internal_event_client
    workflow._project = None

    try:
        await workflow._route_default_model(
            "Fix the typo", WorkflowStatusEventEnum.START
        )
    finally:
        current_model_metadata_context.reset(token)

    assert current_monitoring_context.get().model_identifier == (
        "claude_haiku_5_5_vertex"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_flushes_notifier(
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_user_interface,
    user,
):
    """A deferred checkpoint is flushed when the graph run ends."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    notifier = mock_user_interface.return_value
    notifier.flush_deferred_checkpoint = AsyncMock()

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    await workflow._compile_and_run_graph("Test goal")

    notifier.flush_deferred_checkpoint.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        InvalidRequestException("bad input"),
        WorkflowAlreadyFinishedException("already finished"),
        SessionAlreadyStopped(WorkflowStatusEventEnum.RETRY, {}),
        asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
        Exception("boom"),
    ],
    ids=[
        "invalid_request",
        "already_finished",
        "already_stopped",
        "infra_cancel",
        "other_error",
    ],
)
async def test_handle_compile_and_run_exception_flushes_notifier(workflow, error):
    """Two of these paths return before sending any event, so the flush has to come first."""
    workflow.checkpoint_notifier = AsyncMock()

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(error, MagicMock(), {})

    workflow.checkpoint_notifier.flush_deferred_checkpoint.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [Exception("boom"), NotifiableAgentException("Safe message for user")],
    ids=["generic_message", "notifiable_agent_exception"],
)
async def test_handle_compile_and_run_exception_marks_fixed_text_as_notice(
    workflow, error
):
    """Fixed failure text is marked as a notice that metadata-only sessions still show."""
    workflow.checkpoint_notifier = AsyncMock()

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(error, MagicMock(), {})

    state = workflow.checkpoint_notifier.send_event.call_args.kwargs["state"]
    entry = state["ui_chat_log"][0]
    assert entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
    assert reduce_ui_chat_log_entry(entry)["content"] == entry["content"]


@pytest.mark.asyncio
async def test_handle_compile_and_run_exception_token_expiry_tells_the_person_why(
    workflow,
):
    """A run the boundary ends at token expiry fails with a notice that says why, and isn't logged as a failure."""
    workflow.checkpoint_notifier = AsyncMock()

    with (
        patch.object(workflow, "_handle_workflow_failure") as handle_failure,
        pytest.raises(TraceableException),
    ):
        await workflow._handle_compile_and_run_exception(
            asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED), MagicMock(), {}
        )

    handle_failure.assert_not_called()
    state = workflow.checkpoint_notifier.send_event.call_args.kwargs["state"]
    assert state["status"] == WorkflowStatusEnum.ERROR
    entry = state["ui_chat_log"][0]
    assert entry["content"] == BOUNDARY_TOKEN_EXPIRED_MESSAGE
    assert entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
async def test_a_token_expiry_before_the_checkpointer_drops_the_session(
    mock_status_updater_class, mock_fetch_workflow_and_container_data, workflow
):
    """Nothing else drops a session whose token expires before GitLabWorkflow is entered, so the handler does."""
    mock_status_updater_class.return_value.update_workflow_status = AsyncMock()
    mock_fetch_workflow_and_container_data.side_effect = asyncio.CancelledError(
        AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED
    )

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("Test goal")

    mock_status_updater_class.return_value.update_workflow_status.assert_awaited_once_with(
        workflow._workflow_id,
        WorkflowStatusEventEnum.DROP,
        drop_reason="token_expired",
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
async def test_a_token_expiry_inside_the_checkpointer_leaves_the_drop_to_it(
    mock_status_updater_class, workflow
):
    """GitLabWorkflow.__aexit__ drops the session, so the handler doesn't drop it a second time."""
    mock_status_updater_class.return_value.update_workflow_status = AsyncMock()
    workflow.checkpoint_notifier = AsyncMock()
    workflow._checkpointer_entered = True

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(
            asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED), MagicMock(), {}
        )

    mock_status_updater_class.return_value.update_workflow_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_compile_and_run_exception_run_text_is_not_marked_as_notice(
    workflow,
):
    """Text that comes from the run keeps the plain id prefix and is blanked."""
    workflow.checkpoint_notifier = AsyncMock()

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(
            NotifiableException("Custom error message for user"), MagicMock(), {}
        )

    state = workflow.checkpoint_notifier.send_event.call_args.kwargs["state"]
    entry = state["ui_chat_log"][0]
    assert entry["message_id"].startswith("error-")
    assert not entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
    assert reduce_ui_chat_log_entry(entry)["content"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        WorkflowAlreadyFinishedException("already finished"),
        SessionAlreadyStopped(WorkflowStatusEventEnum.RETRY, {}),
    ],
    ids=["already_finished", "already_stopped"],
)
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_with_already_ended_session(
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_user_interface,
    mock_fetch_workflow_and_container_data,
    workflow,
    error,
):
    """A session Rails already reports as `finished` or `stopped` ends the run with no side-effects.

    There is nothing to execute, so the Rails state must stay as it is (no failure handling, which would drive a
    `drop`) and the ui_chat_log of the session must not gain a spurious error entry.
    """
    mock_tools_registry.return_value = MagicMock()
    mock_gitlab_workflow.return_value.__aenter__.side_effect = error
    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    with (
        patch.object(
            workflow, "_handle_workflow_failure", new_callable=AsyncMock
        ) as mock_handle_failure,
        pytest.raises(TraceableException) as exc_info,
    ):
        await workflow._compile_and_run_graph("Test goal")

    assert exc_info.value.original_exception is error
    mock_handle_failure.assert_not_called()
    mock_notifier.send_event.assert_not_called()
    # The server layer maps last_error to an OK gRPC status.
    assert workflow.last_error is error
    assert workflow.is_done


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.duo_workflow_metrics")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_with_token_rejection(
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_user_interface,
    mock_status_updater,
    mock_metrics,
    mock_fetch_workflow_and_container_data,
    workflow,
    internal_event_client,
):
    """A token the server rejected drops the session with a reason and fails before any work.

    The stream used to abort before a workflow existed, which Workhorse turned into a normal close, so the row
    stayed `created` and the client saw a finished run.
    """
    rejection = WorkflowTokenRejectedError(
        "Workflow token is not authorized for the requested workflow"
    )
    workflow.token_rejection = rejection
    workflow._internal_event_client = internal_event_client
    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier
    mock_status_updater.return_value.update_workflow_status = AsyncMock()

    with patch.object(
        workflow, "_init_audit_events", new=AsyncMock()
    ) as mock_init_audit_events:
        with pytest.raises(TraceableException) as exc_info:
            await workflow._compile_and_run_graph("Test goal")

    # A rejected run opens no audit session, so it records no SessionStartedEvent.
    mock_init_audit_events.assert_not_awaited()
    mock_status_updater.return_value.update_workflow_status.assert_awaited_once_with(
        workflow._workflow_id,
        WorkflowStatusEventEnum.DROP,
        drop_reason="token_rejected",
    )
    mock_fetch_workflow_and_container_data.assert_not_called()
    mock_tools_registry.assert_not_called()
    mock_gitlab_workflow.assert_not_called()
    assert isinstance(exc_info.value.original_exception, NotifiableException)
    assert exc_info.value.original_exception.__cause__ is rejection
    # The server layer maps last_error to PERMISSION_DENIED with the details.
    assert workflow.last_error is rejection
    mock_notifier.send_event.assert_awaited_once()
    sent_state = mock_notifier.send_event.await_args.kwargs["state"]
    assert sent_state["status"] == WorkflowStatusEnum.ERROR
    # The safe text comes from the exception, so a sibling rejection can reuse the path
    # with its own message.
    assert sent_state["ui_chat_log"][0]["content"] == rejection.user_message
    assert rejection.user_message == (
        "This session was blocked because its token does not belong to it."
        " Start a new session."
    )
    mock_metrics.count_agent_platform_session_reject.assert_called_once_with(
        flow_type=workflow._workflow_type.value
    )
    internal_event_client.track_event.assert_called_once()
    tracked = internal_event_client.track_event.call_args.kwargs
    assert tracked["event_name"] == EventEnum.WORKFLOW_REJECT.value
    assert (
        tracked["additional_properties"].label
        == EventLabelEnum.WORKFLOW_REJECT_LABEL.value
    )
    assert workflow.is_done


@pytest.mark.asyncio
@patch(
    "duo_workflow_service.workflows.abstract_workflow.SESSION_DROP_TIMEOUT_S",
    0.01,
)
@patch("duo_workflow_service.workflows.abstract_workflow.log_exception")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
async def test_compile_and_run_graph_token_rejection_survives_a_client_that_never_answers(
    mock_gitlab_workflow,
    mock_user_interface,
    mock_status_updater,
    mock_log_exception,
    workflow,
):
    """A timeout bounds the drop, so an executor client that never answers its action stream cannot hold it back."""
    rejection = WorkflowTokenRejectedError("details")
    workflow.token_rejection = rejection
    mock_user_interface.return_value = AsyncMock()

    async def never_answers(*_args, **_kwargs):
        await asyncio.sleep(5)

    mock_status_updater.return_value.update_workflow_status = never_answers

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("Test goal")

    logged_error = mock_log_exception.call_args_list[0].args[0]
    assert isinstance(logged_error, asyncio.TimeoutError)
    assert workflow.last_error is rejection
    mock_gitlab_workflow.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.log_exception")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
async def test_compile_and_run_graph_token_rejection_survives_failed_drop(
    mock_gitlab_workflow,
    mock_user_interface,
    mock_status_updater,
    mock_log_exception,
    workflow,
):
    """A Rails error on the drop is logged; the rejection still reaches the client and the server."""
    rejection = WorkflowTokenRejectedError("details")
    workflow.token_rejection = rejection
    mock_user_interface.return_value = AsyncMock()
    mock_status_updater.return_value.update_workflow_status = AsyncMock(
        side_effect=Exception("rails is down")
    )

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("Test goal")

    logged_error = mock_log_exception.call_args_list[0].args[0]
    assert str(logged_error) == "rails is down"
    assert workflow.last_error is rejection
    mock_gitlab_workflow.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.duo_workflow_metrics")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
async def test_fail_if_token_rejected_counts_before_a_cancelled_drop(
    mock_status_updater,
    mock_metrics,
    workflow,
    internal_event_client,
):
    """A client disconnect cancels the drop await; the reject count and event are recorded first, so they survive.

    ``CancelledError`` is a ``BaseException`` the drop's ``except Exception`` does not catch, so recording after the
    drop would be skipped. This pins the count and event ahead of the drop.
    """
    rejection = WorkflowTokenRejectedError("details")
    workflow.token_rejection = rejection
    workflow._internal_event_client = internal_event_client
    mock_status_updater.return_value.update_workflow_status = AsyncMock(
        side_effect=asyncio.CancelledError()
    )

    with pytest.raises(asyncio.CancelledError):
        await workflow._fail_if_token_rejected()

    mock_metrics.count_agent_platform_session_reject.assert_called_once_with(
        flow_type=workflow._workflow_type.value
    )
    internal_event_client.track_event.assert_called_once()
    assert (
        internal_event_client.track_event.call_args.kwargs["event_name"]
        == EventEnum.WORKFLOW_REJECT.value
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_without_token_rejection_runs(
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_status_updater,
    workflow,
):
    """With no rejection recorded the run proceeds, opens its audit session and sends no drop up front."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    with patch.object(
        workflow, "_init_audit_events", new=AsyncMock(return_value=None)
    ) as mock_init_audit_events:
        await workflow._compile_and_run_graph("Test goal")

    mock_init_audit_events.assert_awaited_once_with("Test goal")

    mock_status_updater.assert_not_called()
    mock_gitlab_workflow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_metadata,expected_name,expected_identifier",
    [
        (
            SimpleNamespace(
                identifier=None,
                name="claude_sonnet_4_6",
                llm_definition=SimpleNamespace(
                    name="Claude Sonnet", params=SimpleNamespace(model="claude-sonnet")
                ),
            ),
            "claude-sonnet",
            "claude_sonnet_4_6",
        ),
        (
            SimpleNamespace(
                identifier="custom/my-model",
                name="ignored",
                llm_definition=SimpleNamespace(
                    name="My model", params=SimpleNamespace(model="my-model")
                ),
            ),
            "my-model",
            "custom/my-model",
        ),
        (None, None, None),
    ],
)
async def test_init_audit_events_records_session_model(
    workflow, model_metadata, expected_name, expected_identifier
):
    """The session-start event carries the resolved model, or nothing, never a placeholder."""
    workflow._audit_event_enabled = True
    current_model_metadata_context.set(model_metadata)
    collector = MagicMock()
    collector.start = AsyncMock()

    token = audit_collector_context.set(None)
    try:
        with (
            patch("duo_workflow_service.workflows.abstract_workflow.AuditEventClient"),
            patch(
                "duo_workflow_service.workflows.abstract_workflow.AuditEventCollector",
                return_value=collector,
            ),
        ):
            result = await workflow._init_audit_events("Test goal")
    finally:
        audit_collector_context.reset(token)

    assert result is collector
    event = collector.capture.call_args.args[0]
    assert isinstance(event, SessionStartedEvent)
    assert event.model_name == expected_name
    assert event.model_identifier == expected_identifier
    assert "server-pinned" not in (event.model_name, event.model_identifier)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.AuditEventCollector")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_session_audit_records_model_before_and_after_routing(
    mock_tools_registry,
    mock_audit_collector,
    workflow,
    monkeypatch,
    enable_feature_flags,
):
    config = ModelSelectionConfig.instance()
    default_id = "claude_sonnet_4_6_vertex"
    routed_id = "claude_haiku_4_5_20251001_vertex"
    default = ModelMetadata(
        llm_definition=config.get_model(default_id), name=default_id, provider="gitlab"
    )
    routed = ModelMetadata(
        llm_definition=config.get_model(routed_id), name=routed_id, provider="gitlab"
    )
    models = ModelMetadataByTag(
        default=default, by_tag={"small": routed}, feature_setting="duo_developer"
    )
    monkeypatch.setenv("USE_MEMSAVER", "1")
    workflow._audit_event_enabled = True
    mock_tools_registry.return_value = MagicMock()
    collector = mock_audit_collector.return_value
    collector.start = AsyncMock()
    collector.close = AsyncMock()
    registry = Mock()
    registry.get_on_behalf.return_value.ainvoke = AsyncMock(
        return_value=AIMessage(content="small")
    )
    monkeypatch.setattr(workflow, "_prompt_registry", registry)

    model_token = current_model_metadata_context.set(default)
    models_token = current_model_metadata_with_size_context.set(models)
    audit_token = audit_collector_context.set(None)
    try:
        with enable_feature_flags(FeatureFlag.DUO_DEVELOPER_MODEL_ROUTING):
            await workflow._compile_and_run_graph("Fix the typo")
    finally:
        audit_collector_context.reset(audit_token)
        current_model_metadata_with_size_context.reset(models_token)
        current_model_metadata_context.reset(model_token)

    started, ended = [
        call.args[0]
        for call in collector.capture.call_args_list
        if isinstance(call.args[0], (SessionStartedEvent, SessionEndedEvent))
    ]
    assert isinstance(started, SessionStartedEvent)
    assert (started.model_name, started.model_identifier) == (
        default.llm_definition.params.model,
        default_id,
    )
    assert isinstance(ended, SessionEndedEvent)
    assert ended.status == "success"
    assert (ended.model_name, ended.model_identifier) == (
        routed.llm_definition.params.model,
        routed_id,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_with_exception(
    mock_tools_registry,
    _mock_gitlab_workflow,
    mock_fetch_workflow_and_container_data,
    workflow,
):
    # Setup mocks to raise an exception
    mock_tools_registry.side_effect = Exception("Test exception")

    with pytest.raises(TraceableException) as exc_info:
        await workflow._compile_and_run_graph("Test goal")

    mock_tools_registry.assert_called_once()
    mock_fetch_workflow_and_container_data.assert_called_once()
    assert workflow.is_done
    assert isinstance(exc_info.value.original_exception, Exception)
    assert str(exc_info.value.original_exception) == "Test exception"


class RaisingMockGraph:
    async def astream(  # pylint: disable=unused-argument  # astream() signature
        self, input, config, stream_mode, durability=None
    ):
        yield "updates", {"step1": {"key": "value"}}
        raise RuntimeError("astream failed")


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_sets_graph_ended_when_astream_raises(
    mock_tools_registry,
    mock_gitlab_workflow,
    workflow,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    assert not workflow.graph_ended

    with (
        patch.object(workflow, "_compile", return_value=RaisingMockGraph()),
        pytest.raises(TraceableException),
    ):
        await workflow._compile_and_run_graph("Test goal")

    assert workflow.graph_ended
    assert workflow.is_done


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize(
    "error",
    [Exception("Test exception"), GraphRecursionError("Recursion limit reached")],
    ids=["other_error", "graph_recursion_error"],
)
async def test_compile_and_run_graph_recursion_limit_handling(
    mock_tools_registry,
    _mock_gitlab_workflow,
    mock_fetch_workflow_and_container_data,
    workflow,
    error,
):
    """Hard-limit logging/tagging only triggers for GraphRecursionError, not other exceptions."""
    mock_tools_registry.side_effect = error

    with (
        patch.object(workflow, "_handle_graph_recursion_limit") as mock_handle,
        pytest.raises(TraceableException),
    ):
        await workflow._compile_and_run_graph("Test goal")

    if isinstance(error, GraphRecursionError):
        mock_handle.assert_called_once_with(error)
    else:
        mock_handle.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_a_stop_cancelled_while_langgraph_unwinds_notifies_cancelled(
    mock_user_interface,
    mock_fetch_workflow_and_container_data,
    workflow,
):
    """LangGraph appends its exit task to a cancellation that arrives while its loop unwinds; it is still a stop."""
    mock_fetch_workflow_and_container_data.side_effect = asyncio.CancelledError(
        AIO_CANCEL_STOP_WORKFLOW_REQUEST, Mock(spec=asyncio.Task)
    )
    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    with (
        patch.object(
            workflow, "_handle_workflow_failure", new_callable=AsyncMock
        ) as mock_handle_failure,
        pytest.raises(TraceableException),
    ):
        await workflow._compile_and_run_graph("Test goal")

    mock_handle_failure.assert_not_called()
    mock_notifier.send_event.assert_called_once_with(
        type="values",
        state={"status": WorkflowStatusEnum.CANCELLED, "ui_chat_log": []},
        stream=workflow._stream,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
@pytest.mark.parametrize(
    "cancel_message,expected_event_state",
    [
        (
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            {"status": WorkflowStatusEnum.CANCELLED, "ui_chat_log": []},
        ),
        (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, None),
    ],
    ids=["user_stop_notifies_cancelled", "infra_stop_sends_no_notification"],
)
async def test_compile_and_run_graph_with_cancellation_during_fetch(
    mock_user_interface,
    mock_fetch_workflow_and_container_data,
    workflow,
    cancel_message,
    expected_event_state,
):
    """A user stop surfaces a CANCELLED status to the client; an infra stop must not.

    An infrastructure-initiated stop (Workhorse drain / ping failure) leaves the Rails session `running` and the client
    reconnects to replay from the last checkpoint, so a terminal-looking checkpoint would both misreport the session and
    risk suppressing that automatic reconnect. See #2641.
    """
    mock_fetch_workflow_and_container_data.side_effect = asyncio.CancelledError(
        cancel_message
    )

    mock_notifier = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    with (
        patch.object(
            workflow, "_handle_workflow_failure", new_callable=AsyncMock
        ) as mock_handle_failure,
        pytest.raises(TraceableException) as exc_info,
    ):
        await workflow._compile_and_run_graph("Test goal")

    mock_fetch_workflow_and_container_data.assert_called_once()
    assert workflow.is_done
    assert isinstance(exc_info.value.original_exception, asyncio.CancelledError)
    assert str(exc_info.value.original_exception) == cancel_message

    # Neither stop kind is a workflow failure, so no error may be persisted to the
    # ui_chat_log of a session that is about to resume.
    mock_handle_failure.assert_not_called()

    # The server layer derives the gRPC status (UNAVAILABLE for a Workhorse drain, which
    # preserves its stop-handshake ack) from last_error, so the cancellation kind must
    # survive on the workflow.
    assert str(workflow.last_error) == cancel_message

    if expected_event_state is None:
        mock_notifier.send_event.assert_not_called()
    else:
        mock_notifier.send_event.assert_called_once_with(
            type="values",
            state=expected_event_state,
            stream=workflow._stream,
        )


@pytest.mark.asyncio
# pylint: disable=direct-environment-variable-reference
@patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"})
# pylint: enable=direct-environment-variable-reference
@patch.object(MockWorkflow, "_compile_and_run_graph")
async def test_run_passes_correct_metadata_to_langsmith_extra(
    mock_compile_and_run_graph, workflow
):
    await workflow.run("Test goal")

    call_args = mock_compile_and_run_graph.call_args
    _args, kwargs = call_args

    metadata = kwargs["langsmith_extra"]["metadata"]
    assert metadata["git_url"] == "https://example.com"
    assert metadata["git_sha"] == "abc123"
    assert metadata["workflow_type"] == "software_development"
    assert metadata["thread_id"] == workflow._workflow_id
    # Flow versioning identifiers are unset for legacy flows and must not leak in.
    assert "flow_id" not in metadata
    assert "flow_version" not in metadata
    assert "schema_version" not in metadata


@pytest.mark.asyncio
# pylint: disable=direct-environment-variable-reference
@patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"})
# pylint: enable=direct-environment-variable-reference
@patch.object(MockWorkflow, "_compile_and_run_graph")
async def test_run_strips_credentials_from_git_url_in_langsmith_metadata(
    mock_compile_and_run_graph, user
):
    workflow = MockWorkflow(
        "test-workflow-id",
        {
            "git_url": "https://oauth:0123456789abcdef@gitlab.example.com/group/project.git",
            "git_sha": "abc123",
        },
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    await workflow.run("Test goal")

    _, kwargs = mock_compile_and_run_graph.call_args
    metadata = kwargs["langsmith_extra"]["metadata"]
    assert metadata["git_url"] == "https://gitlab.example.com/group/project.git"
    # The constructor strips the token too, so it must not live on the workflow
    # for the rest of the session.
    assert (
        workflow._workflow_metadata["git_url"]
        == "https://gitlab.example.com/group/project.git"
    )


@pytest.mark.asyncio
# pylint: disable=direct-environment-variable-reference
@patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"})
# pylint: enable=direct-environment-variable-reference
@patch.object(MockWorkflow, "_compile_and_run_graph")
async def test_run_passes_flow_versioning_metadata_to_langsmith_extra(
    mock_compile_and_run_graph, workflow
):
    token = current_monitoring_context.set(
        MonitoringContext(
            flow_id="developer",
            flow_version="1.2.3",
            schema_version="v1",
        )
    )
    try:
        await workflow.run("Test goal")
    finally:
        current_monitoring_context.reset(token)

    _, kwargs = mock_compile_and_run_graph.call_args
    metadata = kwargs["langsmith_extra"]["metadata"]
    assert metadata["flow_id"] == "developer"
    assert metadata["flow_version"] == "1.2.3"
    assert metadata["schema_version"] == "v1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project,namespace",
    [
        (
            None,
            {
                "id": 123,
                "name": "test-namespace",
                "description": "This is a test namespace",
                "web_url": "https://gitlab.com/test",
            },
        )
    ],
)
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_namespace_level_workflow(
    mock_tools_registry,
    mock_gitlab_workflow,
    workflow,
):
    # Setup mocks
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    # Run the method
    with pytest.raises(TraceableException) as exc_info:
        await workflow._compile_and_run_graph("Test goal")

    # Assertions
    assert workflow.is_done
    assert workflow._session_url is None
    assert isinstance(exc_info.value.original_exception, Exception)
    assert (
        str(exc_info.value.original_exception)
        == "This feature is only available at the project level. Please try again from within a specific project."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env_var_value", "extended_logging", "expected_tracing_enabled"),
    [
        ("false", True, False),  # Explicitly disabled
        ("false", False, False),  # Explicitly disabled regardless of extended_logging
        ("true", True, True),  # Explicitly enabled with extended_logging
        ("true", False, False),  # Explicitly enabled but extended_logging is False
        ("", True, True),  # Not set, follows extended_logging
        ("", False, False),  # Not set, follows extended_logging
    ],
)
@patch("duo_workflow_service.workflows.abstract_workflow.tracing_context")
@patch.object(MockWorkflow, "_compile_and_run_graph")
async def test_tracing_enabled_based_on_env_and_extended_logging(
    _mock_compile_and_run_graph,
    mock_tracing_context,
    env_var_value,
    extended_logging,
    expected_tracing_enabled,
    user,
):
    """Test that tracing is enabled/disabled based on LANGSMITH_TRACING_V2 and extended_logging."""
    workflow_id = "test-workflow-id"
    metadata = {
        "git_url": "https://example.com",
        "git_sha": "abc123",
    }
    workflow_type = GLReportingEventContext.from_workflow_definition(
        "software_development"
    )
    workflow = MockWorkflow(workflow_id, metadata, workflow_type, user)

    token = extended_logging_context.set(extended_logging)
    try:
        with patch.dict(
            os.environ, {"LANGSMITH_TRACING_V2": env_var_value}, clear=False
        ):
            await workflow.run("Test goal")
    finally:
        extended_logging_context.reset(token)

    # Verify tracing_context was called with the expected enabled value
    mock_tracing_context.assert_called_once()
    call_kwargs = mock_tracing_context.call_args[1]
    assert call_kwargs["enabled"] == expected_tracing_enabled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registry_flow_id", "expected_tracing", "expected_request_logging"),
    [(None, True, True), ("developer", True, True), ("bl_security", False, False)],
)
async def test_metadata_only_flow_disables_tracing_and_request_logging(
    registry_flow_id, expected_tracing, expected_request_logging, user
):
    """A metadata-only flow sends no LangSmith trace and logs no LLM request body, even with both switched on."""
    observed = {}

    async def compile_and_run_graph(**_kwargs):
        observed["tracing"] = ls_utils.tracing_is_enabled()
        observed["request_logging"] = can_log_request_data()

    workflow = MockWorkflow(
        "test-workflow-id",
        {"git_url": "https://example.com", "git_sha": "abc123"},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    token = extended_logging_context.set(True)
    try:
        with (
            patch.dict(os.environ, {"LANGSMITH_TRACING_V2": "true"}, clear=False),
            patch("ai_gateway.structured_logging.ENABLE_REQUEST_LOGGING", True),
            patch.object(workflow, "_registry_flow_id", return_value=registry_flow_id),
            patch.object(
                workflow, "_compile_and_run_graph", side_effect=compile_and_run_graph
            ),
        ):
            await workflow.run("Test goal")
            # The suppression ends with the run.
            assert can_log_request_data() is True
    finally:
        extended_logging_context.reset(token)

    assert observed == {
        "tracing": expected_tracing,
        "request_logging": expected_request_logging,
    }


def test_run_closed_in_different_context_does_not_raise(user):
    """Closing a suspended run from another Context, as garbage collection does, must not raise."""

    class _Suspend:
        def __await__(self):
            yield

    async def compile_and_run_graph(**_kwargs):
        await _Suspend()

    workflow = MockWorkflow(
        "test-workflow-id",
        {"git_url": "https://example.com", "git_sha": "abc123"},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    with patch.object(
        workflow, "_compile_and_run_graph", side_effect=compile_and_run_graph
    ):
        coro = workflow.run("Test goal")
        contextvars.copy_context().run(coro.send, None)

        coro.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extended_logging,langsmith_tracing_v2,has_parent_trace,expected_enabled",
    [
        (False, "", True, False),
        (True, "", True, True),
        (True, "", False, True),
        (False, "false", True, False),
    ],
    ids=[
        "parent_trace_present_extended_logging_false",
        "parent_trace_present_extended_logging_true",
        "no_parent_trace_extended_logging_true",
        "langsmith_tracing_v2_false_with_parent_trace",
    ],
)
@patch("duo_workflow_service.workflows.abstract_workflow.tracing_context")
@patch.object(MockWorkflow, "_compile_and_run_graph")
async def test_tracing_context_with_parent_trace_headers(
    _mock_compile_and_run_graph,
    mock_tracing_context,
    user,
    langsmith_trace_headers,
    extended_logging,
    langsmith_tracing_v2,
    has_parent_trace,
    expected_enabled,
):
    """Test tracing_context is called with correct enabled and parent values."""
    parent_trace = langsmith_trace_headers if has_parent_trace else None
    set_langsmith_trace_headers(parent_trace)

    workflow_id = "test-workflow-id"
    metadata = {
        "git_url": "https://example.com",
        "git_sha": "abc123",
    }
    workflow_type = GLReportingEventContext.from_workflow_definition(
        "software_development"
    )
    workflow = MockWorkflow(workflow_id, metadata, workflow_type, user)

    token = extended_logging_context.set(extended_logging)
    try:
        with patch.dict(
            os.environ, {"LANGSMITH_TRACING_V2": langsmith_tracing_v2}, clear=False
        ):
            await workflow.run("Test goal")
    finally:
        extended_logging_context.reset(token)

    mock_tracing_context.assert_called_once()
    call_kwargs = mock_tracing_context.call_args[1]
    assert call_kwargs["enabled"] is expected_enabled
    assert call_kwargs["parent"] == parent_trace

    set_langsmith_trace_headers(None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@patch("duo_workflow_service.workflows.abstract_workflow.duo_workflow_metrics")
async def test_compile_and_run_graph_records_first_response_on_first_graph_update(
    mock_metrics,
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """Test that _compile_and_run_graph records time to first response when graph is updated."""

    class MockGraphWithMessages:
        async def astream(  # pylint: disable=unused-argument  # astream() signature
            self, input, config, stream_mode, durability=None
        ):
            yield "updates", {"step1": {"key": "value"}}
            yield "values", {"status": "running", "ui_chat_log": []}
            yield "messages", {"message": "second message"}

    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    workflow._compile = MagicMock(return_value=MockGraphWithMessages())

    await workflow._compile_and_run_graph("Test goal")

    assert mock_metrics.record_time_to_first_response.call_count == 1
    assert mock_metrics.record_time_to_first_response.call_args.kwargs == {
        "flow_type": "software_development",
    }
    assert workflow._first_response_metric_recorded is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_returns_final_response_content(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """Test that _compile_and_run_graph returns the final response content from ui_chat_log."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    workflow._compile = MagicMock(return_value=MockGraphWithUiChatLog())

    result = await workflow._compile_and_run_graph("Test goal")

    assert result == "Final response"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_returns_none_when_no_ui_chat_log(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """Test that _compile_and_run_graph returns None when ui_chat_log is empty."""

    class MockGraphWithEmptyUiChatLog:
        async def astream(  # pylint: disable=unused-argument  # astream() signature
            self, input, config, stream_mode, durability=None
        ):
            yield "values", {"status": WorkflowStatusEnum.COMPLETED, "ui_chat_log": []}

    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )

    workflow._compile = MagicMock(return_value=MockGraphWithEmptyUiChatLog())

    result = await workflow._compile_and_run_graph("Test goal")

    assert result is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_compile_and_run_graph_notifiable_exception_handling(
    mock_user_interface,
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_convert_mcp_tools,
    user,
):
    """Test that NotifiableException is caught and properly converted to error state with UI notification."""

    original_error = RuntimeError("Original error details")

    class MockGraphWithNotifiableException:
        async def astream(  # pylint: disable=unused-argument  # astream() signature
            self, input, config, stream_mode, durability=None
        ):
            yield "updates", {"step1": {"key": "value"}}
            raise NotifiableException(
                "Custom error message for user"
            ) from original_error

    mock_notifier = AsyncMock()
    mock_notifier.send_event = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_checkpointer.send_event = AsyncMock()
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    mcp_tool = MagicMock()
    mock_convert_mcp_tools.return_value = [mcp_tool]

    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        [mcp_tool],
    )

    workflow._compile = MagicMock(return_value=MockGraphWithNotifiableException())

    with pytest.raises(TraceableException) as exc_info:
        await workflow._compile_and_run_graph("Test goal")

    exc = exc_info.value
    assert isinstance(exc.original_exception, NotifiableException)
    assert str(exc.original_exception) == "Custom error message for user"
    assert workflow.last_error is original_error

    # NotifiableException keeps its existing semantics: _handle_workflow_failure
    # must NOT be called for it because the abstract layer already surfaces
    # str(e) directly in the UI.
    assert not workflow.handle_failure_calls

    mock_notifier.send_event.assert_called_once()
    call_args = mock_notifier.send_event.call_args
    assert call_args.kwargs["type"] == "values"
    state = call_args.kwargs["state"]
    assert state["status"] == WorkflowStatusEnum.ERROR
    assert len(state["ui_chat_log"]) == 1
    assert state["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    assert state["ui_chat_log"][0]["content"] == "Custom error message for user"
    assert state["ui_chat_log"][0]["status"] == ToolStatus.FAILURE


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_parses_tool_access_policies_object_format(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["create_issue"], "deny": ["create_merge_request"]}'
            },
        ),
    )
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    await workflow._compile_and_run_graph("Test goal")

    assert "create_issue" in workflow._preapproved_tools
    assert "create_merge_request" in workflow._denied_tools
    assert "create_merge_request" not in workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_compile_and_run_graph_notifiable_agent_exception_handling(
    mock_user_interface,
    mock_tools_registry,
    mock_gitlab_workflow,
    mock_convert_mcp_tools,
    user,
):
    """Test that NotifiableAgentException surfaces ui_message and logs internal_detail server-side."""

    original_error = RuntimeError("Original error details")
    secret = "secret-token-xyz"

    class MockGraphWithNotifiableAgentException:
        async def astream(  # pylint: disable=unused-argument  # astream() signature
            self, input, config, stream_mode, durability=None
        ):
            yield "updates", {"step1": {"key": "value"}}
            raise NotifiableAgentException(
                "Safe message for user", internal_detail=secret
            ) from original_error

    mock_notifier = AsyncMock()
    mock_notifier.send_event = AsyncMock()
    mock_user_interface.return_value = mock_notifier

    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
    mock_checkpointer.initial_status_event = "START"
    mock_checkpointer.send_event = AsyncMock()
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    mcp_tool = MagicMock()
    mock_convert_mcp_tools.return_value = [mcp_tool]

    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        [mcp_tool],
    )

    workflow._compile = MagicMock(return_value=MockGraphWithNotifiableAgentException())

    with pytest.raises(TraceableException) as exc_info:
        await workflow._compile_and_run_graph("Test goal")

    exc = exc_info.value
    assert isinstance(exc.original_exception, NotifiableAgentException)
    assert workflow.last_error is original_error

    # _handle_workflow_failure must be called so subclasses can log the
    # internal_detail server-side and persist the safe ui_message to the
    # UI chat log via their own UI logic.
    assert len(workflow.handle_failure_calls) == 1
    failure_error, _, _ = workflow.handle_failure_calls[0]
    assert isinstance(failure_error, NotifiableAgentException)
    assert failure_error.internal_detail == secret

    mock_notifier.send_event.assert_called_once()
    call_args = mock_notifier.send_event.call_args
    assert call_args.kwargs["type"] == "values"
    state = call_args.kwargs["state"]
    assert state["status"] == WorkflowStatusEnum.ERROR
    assert len(state["ui_chat_log"]) == 1
    assert state["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    # Only the safe ui_message is surfaced; internal_detail must not leak
    assert state["ui_chat_log"][0]["content"] == "Safe message for user"
    assert secret not in state["ui_chat_log"][0]["content"]
    assert state["ui_chat_log"][0]["status"] == ToolStatus.FAILURE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            ToolApprovalUnavailableError(["run_command"]), id="notifiable_agent"
        ),
        pytest.param(NotifiableException("Not available here"), id="notifiable"),
    ],
)
async def test_handle_compile_and_run_exception_keeps_a_notifiable_error_without_cause(
    workflow, error
):
    """A notifiable error raised without a cause is the error itself.

    The server maps the RPC status from last_error, and ends a run whose last_error is None as UNKNOWN.
    """
    workflow.checkpoint_notifier = AsyncMock()

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(error, MagicMock(), {})

    assert workflow.last_error is error
    assert not workflow.successful_execution()


@pytest.mark.asyncio
async def test_handle_compile_and_run_exception_sends_the_notice_of_a_failed_build(
    workflow,
):
    """A notifiable error raised while the graph is built has no graph to persist to, so the event carries it."""
    workflow.checkpoint_notifier = AsyncMock()
    error = RequiredToolBlockedByAdministratorError(["read_file"])

    with pytest.raises(TraceableException):
        await workflow._handle_compile_and_run_exception(
            error, compiled_graph=None, graph_config={}
        )

    assert workflow.last_error is error
    state = workflow.checkpoint_notifier.send_event.call_args.kwargs["state"]
    assert state["status"] == WorkflowStatusEnum.ERROR
    (notice,) = state["ui_chat_log"]
    assert notice["content"] == RequiredToolBlockedByAdministratorError.UI_MESSAGE
    assert notice["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
    assert "read_file" not in notice["content"]


@pytest.mark.asyncio
async def test_handle_compile_and_run_exception_logs_warning_when_checkpoint_notifier_is_none(
    user,
):
    """Test that a warning is logged when checkpoint_notifier is None during error handling.

    checkpoint_notifier is assigned unconditionally before the try block in _compile_and_run_graph, so this branch is
    theoretically unreachable in normal execution. The defensive guard is tested by calling
    _handle_compile_and_run_exception directly with checkpoint_notifier explicitly set to None.
    """
    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    # Simulate the theoretically-unreachable state where checkpoint_notifier is None
    workflow.checkpoint_notifier = None

    error = RuntimeError("graph error")

    with patch.object(workflow, "log") as mock_log:
        with pytest.raises(TraceableException):
            await workflow._handle_compile_and_run_exception(
                error, compiled_graph=None, graph_config={}
            )

    mock_log.warning.assert_called_once_with(
        "checkpoint_notifier is None; error status event not sent to client",
        workflow_id=workflow._workflow_id,
    )


@pytest.mark.asyncio
async def test_handle_graph_recursion_limit_logs_error_on_graph_recursion_error(
    user,
):
    """GraphRecursionError is logged as an error with recursion_limit.

    `_handle_graph_recursion_limit` is called directly here (rather than going
    through `_compile_and_run_graph`'s except block) because every real
    workflow subclass overrides `_handle_compile_and_run_exception` to
    translate `GraphRecursionError` into a `NotifiableAgentException` before
    calling `super()` — so this detection has to happen earlier, on the
    original exception, which is exactly what this method is for.
    """
    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    error = GraphRecursionError("Recursion limit reached")

    with (
        patch.object(workflow, "log") as mock_log,
        patch.object(workflow, "_recursion_limit", return_value=1234),
    ):
        await workflow._handle_graph_recursion_limit(error)

    mock_log.error.assert_called_once_with(
        "Workflow hit hard recursion limit; session terminated",
        recursion_limit=1234,
    )


@pytest.mark.asyncio
async def test_handle_graph_recursion_limit_tags_langsmith(user):
    """GraphRecursionError attaches 'hard_limit_reached' tag and metadata to the LangSmith run tree."""
    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    error = GraphRecursionError("Recursion limit reached")
    # id == trace_id: this is the workflow's own @traceable root run, so no extra API call is needed.
    mock_run_tree = Mock(id="run-id", trace_id="run-id", tags=[])

    with patch(
        "duo_workflow_service.tracking.langsmith_tags.get_current_run_tree",
        return_value=mock_run_tree,
    ):
        await workflow._handle_graph_recursion_limit(error)

    mock_run_tree.add_tags.assert_called_once_with(["hard_limit_reached"])
    mock_run_tree.add_metadata.assert_called_once_with(
        {"recursion_limit": RECURSION_LIMIT}
    )


@pytest.mark.asyncio
async def test_handle_graph_recursion_limit_no_langsmith_tag_when_run_tree_is_none(
    user,
):
    """When LangSmith tracing is disabled (run tree is None), hard-limit tagging is a no-op."""
    workflow = MockWorkflow(
        "test-workflow-id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    error = GraphRecursionError("Recursion limit reached")

    with patch(
        "duo_workflow_service.tracking.langsmith_tags.get_current_run_tree",
        return_value=None,
    ):
        # Should not raise even when run tree is None.
        await workflow._handle_graph_recursion_limit(error)


def _boundary_checkpoint_tuple(checkpoint_id):
    # Deliberately unannotated: langgraph's Checkpoint TypedDict requires many
    # keys irrelevant to these tests (v/ts/channel_versions/...), and existing
    # checkpoint-building test fixtures follow the same partial-dict convention.
    return CheckpointTuple(
        config={"configurable": {"thread_id": "id", "checkpoint_id": checkpoint_id}},
        checkpoint={
            "id": checkpoint_id,
            "channel_values": {"status": WorkflowStatusEnum.INPUT_REQUIRED},
        },
        metadata={},
        parent_config=None,
    )


def _resume_checkpoint_tuple(metadata):
    """The pinned resume checkpoint, distinguished only by the metadata LangGraph stamps on it."""
    tuple_ = _boundary_checkpoint_tuple("requested-checkpoint-id")
    return tuple_._replace(metadata=metadata)


def _checkpointer(mock_gitlab_workflow, pinned_checkpoint_found=True):
    """Checkpointer stub whose aget_tuple answers the pre-flight resume checkpoint check."""
    mock_checkpointer = AsyncMock()
    mock_checkpointer.aget_tuple.return_value = (
        _boundary_checkpoint_tuple("requested-checkpoint-id")
        if pinned_checkpoint_found
        else None
    )
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    return mock_checkpointer


def _stop_recovery_checkpointer(mock_gitlab_workflow):
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
    return mock_checkpointer


@pytest.mark.asyncio
async def test_abstract_workflow_resolve_stop_recovery_default_is_plain_retry(
    workflow,
):
    """The base default resolves to (None, RETRY) unconditionally, with no checkpoint walk and no HTTP calls —
    confirming legacy workflow types are behaviorally untouched."""
    mock_checkpointer = Mock()

    boundary, resolved_event = await workflow._resolve_stop_recovery(mock_checkpointer)

    assert boundary is None
    assert resolved_event == WorkflowStatusEventEnum.RETRY
    mock_checkpointer.checkpoints_reversed.assert_not_called()
    assert not mock_checkpointer.method_calls


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "boundary,resolved_event,expected_checkpoint_id,expected_input",
    [
        (
            _boundary_checkpoint_tuple("boundary-checkpoint-id"),
            WorkflowStatusEventEnum.RESUME,
            "boundary-checkpoint-id",
            None,  # RESUME with no pending event -> None graph input
        ),
        (
            None,
            WorkflowStatusEventEnum.START,
            None,
            {"goal": "new goal after stop", "state": "initial"},  # fresh START state
        ),
    ],
    ids=["pins_graph_config_to_boundary", "no_pin_when_no_boundary"],
)
@patch(
    "duo_workflow_service.workflows.abstract_workflow.get_event",
    new_callable=AsyncMock,
    return_value=None,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_pins_graph_config_on_stop_recovery(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_get_event,
    user,
    boundary,
    resolved_event,
    expected_checkpoint_id,
    expected_input,
):
    """graph_config is pinned to the boundary checkpoint only when _resolve_stop_recovery found one."""
    mock_tools_registry.return_value = MagicMock()
    _stop_recovery_checkpointer(mock_gitlab_workflow)

    workflow = StopRecoveryMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow.stop_recovery_resolution = (boundary, resolved_event)
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    await workflow._compile_and_run_graph("new goal after stop")

    configurable = graph.captured_config["configurable"]
    if expected_checkpoint_id is None:
        assert "checkpoint_id" not in configurable
    else:
        assert configurable["checkpoint_id"] == expected_checkpoint_id
    assert graph.captured_input == expected_input


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("registry_flow_id", "expected_durability"),
    [
        ("bl_security", "sync"),
        ("developer", None),
        (None, None),
    ],
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_checkpoint_durability(
    mock_tools_registry,
    mock_gitlab_workflow,
    registry_flow_id,
    expected_durability,
    user,
):
    """bl_security saves each checkpoint before the next step; other flows keep LangGraph's default."""
    mock_tools_registry.return_value = MagicMock()
    _checkpointer(mock_gitlab_workflow)

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._registry_flow_id = MagicMock(return_value=registry_flow_id)
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    await workflow._compile_and_run_graph("goal")

    assert graph.captured_durability == expected_durability


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch(
    "duo_workflow_service.workflows.abstract_workflow.get_event",
    new_callable=AsyncMock,
    return_value=None,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_refreshes_the_recursion_limit_after_compile(
    mock_tools_registry, mock_gitlab_workflow, _mock_get_event, user
):
    """A flow derives its limit from the compiled graph, so the graph runs with the limit read after compile."""
    mock_tools_registry.return_value = MagicMock()
    _stop_recovery_checkpointer(mock_gitlab_workflow)
    workflow = StopRecoveryMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    # The first read builds the initial config, before the graph exists. The second runs after compile.
    workflow._recursion_limit = MagicMock(side_effect=[600, 1234])

    await workflow._compile_and_run_graph("goal")

    assert graph.captured_config["recursion_limit"] == 1234


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_dispatches_polymorphically(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """_compile_and_run_graph calls self._resolve_stop_recovery dynamically — a subclass override is invoked, with the
    checkpointer as its argument."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _stop_recovery_checkpointer(mock_gitlab_workflow)

    workflow = StopRecoveryMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    await workflow._compile_and_run_graph("new goal after stop")

    assert workflow.resolve_stop_recovery_calls == [mock_checkpointer]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "first_checkpoint,expected_input",
    [
        ({"checkpoint": "{}"}, None),  # retry from latest checkpoint
        (None, {"goal": "new goal after stop", "state": "initial"}),  # fresh state
    ],
    ids=["with_checkpoint", "without_checkpoint"],
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_stop_recovery_default_behaves_like_retry(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
    first_checkpoint,  # pylint: disable=unused-argument  # overrides conftest fixture
    expected_input,
):
    """Behavioral invariance for legacy workflow types: a stopped session end-to-end behaves exactly as before the
    STOP_RECOVERY signal existed — get_graph_input receives RETRY semantics (resume from latest checkpoint, no
    checkpoint_id pinning, no checkpoint walk)."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _stop_recovery_checkpointer(mock_gitlab_workflow)

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    await workflow._compile_and_run_graph("new goal after stop")

    assert graph.captured_input == expected_input
    assert "checkpoint_id" not in graph.captured_config["configurable"]
    mock_checkpointer.checkpoints_reversed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize(
    ("context", "expected"),
    [(None, "UNSET"), ("the run's inbox", "the run's inbox")],
    ids=["no_context_is_not_passed", "context_reaches_the_graph"],
)
async def test_compile_and_run_graph_passes_the_resolved_context(
    mock_tools_registry,
    mock_gitlab_workflow,
    workflow,
    context,
    expected,
):
    """The graph gets a runtime context only when the invocation carries one, so other graphs stream as before."""
    mock_tools_registry.return_value = MagicMock()
    _checkpointer(mock_gitlab_workflow)
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow._resolve_graph_invocation = AsyncMock(
        return_value=GraphInvocation(
            graph_input={}, graph_config={"configurable": {}}, context=context
        )
    )

    await workflow._compile_and_run_graph("goal")

    assert graph.captured_context == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_the_run_is_admitted_once_its_entry_is_resolved_and_before_the_graph_streams(
    mock_tools_registry, mock_gitlab_workflow, workflow
):
    """Rails hears the entry's status event only once the run is admitted, and before anything the graph saves."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    happened: list[str] = []
    mock_checkpointer.admit = AsyncMock(side_effect=lambda: happened.append("admit"))

    async def resolve(**kwargs: Any) -> GraphInvocation:
        happened.append("resolve")
        return GraphInvocation(graph_input={}, graph_config=kwargs["graph_config"])

    class RecordingGraph(ConfigCapturingGraph):
        async def astream(self, *args, **kwargs):
            happened.append("astream")
            async for item in super().astream(*args, **kwargs):
                yield item

    workflow._compile = MagicMock(return_value=RecordingGraph())
    workflow._resolve_graph_invocation = AsyncMock(side_effect=resolve)

    await workflow._compile_and_run_graph("goal")

    assert happened == ["resolve", "admit", "astream"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_a_refused_entry_is_never_admitted(
    mock_tools_registry, mock_gitlab_workflow, workflow
):
    """The flow refused the entry, so Rails never hears its status event."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow._resolve_graph_invocation = AsyncMock(
        side_effect=InvalidRequestException("refused")
    )

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("goal")

    mock_checkpointer.admit.assert_not_awaited()
    assert graph.captured_input == "UNSET"


def _pinning_invocation_resolver() -> AsyncMock:
    """A ``_resolve_graph_invocation`` override that replaces the input and pins the run to a checkpoint."""

    async def resolve(**kwargs: Any) -> GraphInvocation:
        graph_config = kwargs["graph_config"]
        return GraphInvocation(
            graph_input={"resolved": True},
            graph_config={
                **graph_config,
                "configurable": {
                    **graph_config["configurable"],
                    "checkpoint_id": "pinned",
                },
            },
        )

    return AsyncMock(side_effect=resolve)


@pytest.mark.asyncio
async def test_resolve_graph_invocation_defaults_to_get_graph_input(workflow):
    """Without an override the run streams ``get_graph_input`` with the config it was given, unchanged."""
    graph_config = {"configurable": {"thread_id": "test-workflow-id"}}

    invocation = await workflow._resolve_graph_invocation(
        compiled_graph=ConfigCapturingGraph(),
        graph_config=graph_config,
        goal="goal",
        status_event=WorkflowStatusEventEnum.START,
        checkpoint_tuple=None,
    )

    assert invocation.graph_input == {"goal": "goal", "state": "initial"}
    assert invocation.graph_config is graph_config


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_streams_the_resolved_invocation(
    mock_tools_registry,
    mock_gitlab_workflow,
    workflow,
):
    """The hook sees the compiled graph, and the graph streams exactly the input and config it returns."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow._resolve_graph_invocation = _pinning_invocation_resolver()

    await workflow._compile_and_run_graph("goal")

    workflow._resolve_graph_invocation.assert_awaited_once()
    received = workflow._resolve_graph_invocation.await_args.kwargs
    assert received["compiled_graph"] is graph
    assert received["graph_config"]["configurable"] == {"thread_id": "test-workflow-id"}
    assert received["goal"] == "goal"
    assert received["status_event"] == WorkflowStatusEventEnum.RESUME
    assert received["checkpoint_tuple"] is None
    assert graph.captured_input == {"resolved": True}
    assert graph.captured_config["configurable"] == {
        "thread_id": "test-workflow-id",
        "checkpoint_id": "pinned",
    }
    assert graph.captured_config["callbacks"] is received["graph_config"]["callbacks"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
async def test_compile_and_run_graph_hands_the_resolved_config_to_the_failure_handler(
    mock_user_interface,
    mock_tools_registry,
    mock_gitlab_workflow,
    workflow,
):
    """A run that fails after the hook reports against the config it ran with, not the one it was built with."""

    class FailingGraph:
        async def astream(  # pylint: disable=unused-argument  # astream() signature
            self, input, config, stream_mode, durability=None
        ):
            yield "updates", {"step1": {"key": "value"}}
            raise RuntimeError("graph failed")

    mock_user_interface.return_value = AsyncMock()
    mock_tools_registry.return_value = MagicMock()
    _checkpointer(mock_gitlab_workflow)
    workflow._compile = MagicMock(return_value=FailingGraph())
    workflow._resolve_graph_invocation = _pinning_invocation_resolver()

    with pytest.raises(TraceableException):
        await workflow._compile_and_run_graph("goal")

    [(_, _, failure_config)] = workflow.handle_failure_calls
    assert failure_config["configurable"]["checkpoint_id"] == "pinned"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "resume_checkpoint_ts,expected_checkpoint_id",
    [
        ("requested-checkpoint-id", "requested-checkpoint-id"),
        (None, None),
    ],
    ids=["pins_requested_checkpoint", "no_pin_when_not_requested"],
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_pins_requested_resume_checkpoint_ts(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
    resume_checkpoint_ts,
    expected_checkpoint_id,
):
    """A client-requested checkpoint is passed to LangGraph as checkpoint_id, so the graph resumes at that checkpoint
    instead of the latest one."""
    mock_tools_registry.return_value = MagicMock()
    _checkpointer(mock_gitlab_workflow)

    workflow = ResumingMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        resume_checkpoint_ts=resume_checkpoint_ts,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    await workflow._compile_and_run_graph("goal")

    configurable = graph.captured_config["configurable"]
    if expected_checkpoint_id is None:
        assert "checkpoint_id" not in configurable
    else:
        assert configurable["checkpoint_id"] == expected_checkpoint_id


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch(
    "duo_workflow_service.workflows.abstract_workflow.get_event",
    new_callable=AsyncMock,
    return_value=None,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_requested_resume_checkpoint_ts_wins_over_stop_recovery(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_get_event,
    user,
):
    """When a stopped session also carries a client-requested checkpoint, the requested one is used: the user chose
    where to resume, so it takes precedence over the recovered boundary."""
    mock_tools_registry.return_value = MagicMock()
    _stop_recovery_checkpointer(mock_gitlab_workflow)

    workflow = ResumingStopRecoveryMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        resume_checkpoint_ts="requested-checkpoint-id",
    )
    workflow.stop_recovery_resolution = (
        _boundary_checkpoint_tuple("boundary-checkpoint-id"),
        WorkflowStatusEventEnum.RESUME,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow.get_graph_input = AsyncMock(return_value=None)

    await workflow._compile_and_run_graph("new goal after stop")

    assert (
        graph.captured_config["configurable"]["checkpoint_id"]
        == "requested-checkpoint-id"
    )
    # Superseded outright: the boundary walk never runs, and the turn resumes rather
    # than retrying from the latest checkpoint.
    assert workflow.resolve_stop_recovery_calls == []
    assert workflow.get_graph_input.await_args.args[1] == WorkflowStatusEventEnum.RESUME


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_refuses_a_requested_checkpoint_it_cannot_resume_at(
    mock_tools_registry,
    mock_gitlab_workflow,  # pylint: disable=unused-argument  # patched to avoid HTTP
    user,
):
    """Only chat honours a requested checkpoint.

    Every other type feeds the graph Command(resume=), which LangGraph refuses to fork, so the run would silently
    continue from the latest checkpoint instead -- see
    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2678.
    Refusing keeps that
    from reaching the user as a misdelivered message.
    """
    mock_tools_registry.return_value = MagicMock()

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        resume_checkpoint_ts="requested-checkpoint-id",
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)

    with capture_logs() as logs:
        with pytest.raises(
            TraceableException, match="does not support resuming"
        ) as raised:
            await workflow._compile_and_run_graph("goal")

    assert isinstance(raised.value.original_exception, InvalidRequestException)
    # The gRPC layer logs nothing itself, so this warning is the only record of it.
    assert {
        "event": "Requested resume checkpoint is not supported by this workflow type",
        "log_level": "warning",
        "workflow_id": "id",
        "workflow_class": "MockWorkflow",
        "resume_checkpoint_ts": "requested-checkpoint-id",
    } in logs
    # Refused before the graph ran, so no checkpoint was written on either branch.
    assert graph.captured_config is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_rejects_a_requested_checkpoint_that_was_never_written(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """A resume checkpoint absent from the session is rejected before the graph runs.

    Letting it through would hand LangGraph an empty_checkpoint(), so the run would start from scratch and read back as
    a wiped conversation.
    """
    mock_tools_registry.return_value = MagicMock()
    _checkpointer(mock_gitlab_workflow, pinned_checkpoint_found=False)

    workflow = ResumingMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        resume_checkpoint_ts="never-written",
    )
    workflow._compile = MagicMock(return_value=ConfigCapturingGraph())

    with capture_logs() as logs:
        with pytest.raises(TraceableException, match="never-written") as raised:
            await workflow._compile_and_run_graph("goal")

    # Wrapped as an invalid request, so the gRPC layer answers INVALID_ARGUMENT and no
    # error is written to the chat log.
    assert isinstance(raised.value.original_exception, InvalidRequestException)
    # The gRPC layer logs nothing itself, so this warning is the only record of the id.
    assert {
        "event": "Requested resume checkpoint was not found",
        "log_level": "warning",
        "workflow_id": "id",
        "resume_checkpoint_ts": "never-written",
    } in logs


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_skips_the_resume_checkpoint_check_without_a_request(
    mock_tools_registry,
    mock_gitlab_workflow,
    user,
):
    """Without a client-requested checkpoint there is nothing to validate, so the extra lookup is skipped."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._compile = MagicMock(return_value=ConfigCapturingGraph())

    await workflow._compile_and_run_graph("goal")

    mock_checkpointer.aget_tuple.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "metadata,expected_status_event",
    [
        ({"source": "input", "step": -1}, WorkflowStatusEventEnum.START),
        ({"source": "input", "step": 0}, WorkflowStatusEventEnum.START),
        ({"source": "loop", "step": 2}, WorkflowStatusEventEnum.RESUME),
        ({"source": "fork", "step": 2}, WorkflowStatusEventEnum.RESUME),
    ],
    ids=[
        "first_runs_input_checkpoint",
        "retried_turns_own_input_checkpoint",
        "loop_checkpoint",
        "fork_checkpoint",
    ],
)
@patch(
    "duo_workflow_service.workflows.abstract_workflow.get_event",
    new_callable=AsyncMock,
    return_value=None,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_starts_fresh_at_a_pre_run_input_checkpoint(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_get_event,
    user,
    metadata,
    expected_status_event,
):
    """Retrying a turn can pin a checkpoint that holds the run's input rather than any state.

    Such a checkpoint carries the input as a still-unapplied `__start__` write, so forking it with a Command update
    leaves that write pending and the replayed `__start__` task collides with the resumed node on every LastValue
    channel. Starting fresh applies the input exactly once.

    `source` decides this, never `step`: `step` counts from whatever checkpoint the run resumed at, so only the very
    first input checkpoint sits at -1. Starting fresh at it writes another input checkpoint one step further on, and
    retrying that attempt in turn must be recognised just the same. Checkpoints holding real state are resumed as
    requested.
    """
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
    mock_checkpointer.aget_tuple.return_value = _resume_checkpoint_tuple(metadata)

    workflow = ResumingMockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
        resume_checkpoint_ts="requested-checkpoint-id",
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow.get_graph_input = AsyncMock(return_value=None)

    await workflow._compile_and_run_graph("goal")

    assert workflow.get_graph_input.await_args.args[1] == expected_status_event
    # Pinned either way: a fresh start still has to fork the branch rather than append
    # to the latest checkpoint.
    assert (
        graph.captured_config["configurable"]["checkpoint_id"]
        == "requested-checkpoint-id"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "metadata,channel_values,expected_status_event",
    [
        (
            {"source": "input", "step": -1},
            {"__start__": {"goal": "goal"}},
            WorkflowStatusEventEnum.START,
        ),
        (
            {"source": "input", "step": 4},
            {"__start__": {}, "status": WorkflowStatusEnum.EXECUTION},
            WorkflowStatusEventEnum.RETRY,
        ),
        (
            {"source": "loop", "step": 2},
            {"status": WorkflowStatusEnum.EXECUTION},
            WorkflowStatusEventEnum.RETRY,
        ),
        (None, None, WorkflowStatusEventEnum.RETRY),
    ],
    ids=[
        "first_runs_input_checkpoint",
        "later_runs_input_checkpoint",
        "loop_checkpoint",
        "no_checkpoint",
    ],
)
@patch(
    "duo_workflow_service.workflows.abstract_workflow.get_event",
    new_callable=AsyncMock,
    return_value=None,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_retry_starts_fresh_at_a_latest_input_checkpoint(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_get_event,
    user,
    metadata,
    channel_values,
    expected_status_event,
):
    """A retry with no requested checkpoint resumes from the latest one.

    When the session's first run was cut off before its first step was saved, the latest checkpoint is that run's input
    checkpoint, which holds only the queued input. Resuming it with no input streams an empty state, so the retry starts
    fresh instead. A later run's input checkpoint carries the state that run started from, so it is resumed as before,
    like any checkpoint holding state.
    """
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = _checkpointer(mock_gitlab_workflow)
    mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RETRY
    latest_tuple = None
    if metadata:
        latest_tuple = _resume_checkpoint_tuple(metadata)
        latest_tuple.checkpoint["channel_values"] = channel_values
    mock_checkpointer.aget_tuple.return_value = latest_tuple

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    graph = ConfigCapturingGraph()
    workflow._compile = MagicMock(return_value=graph)
    workflow.get_graph_input = AsyncMock(return_value=None)

    await workflow._compile_and_run_graph("goal")

    assert workflow.get_graph_input.await_args.args[1] == expected_status_event
    # Nothing was requested, so the run is not pinned and continues the latest lineage.
    assert "checkpoint_id" not in graph.captured_config["configurable"]


@pytest.mark.parametrize(
    ("issuer", "expected"),
    [
        ("gitlab-duo-workflow-service", True),
        # Rails signs with the instance OIDC issuer; see CloudConnector::Tokens.
        ("https://gitlab.com", False),
        ("https://gitlab.example.com", False),
        ("customers.gitlab.com", False),
    ],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_token_issued_by_dws_keys_on_the_token_issuer(issuer, expected):
    user = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_realm="saas", issuer=issuer)
    )

    assert _token_issued_by_dws(user) is expected


@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_token_issued_by_dws_is_false_without_claims():
    assert _token_issued_by_dws(CloudConnectorUser(authenticated=False)) is False


@patch.dict(os.environ, {}, clear=False)
def test_token_issued_by_dws_is_false_when_no_service_name_is_configured():
    """Unknown origin must fall back to the field rather than widening the carve-out."""
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(gitlab_realm="saas", issuer="gitlab-duo-workflow-service"),
    )

    with patch(
        "duo_workflow_service.workflows.abstract_workflow.CloudConnectorConfig"
    ) as config:
        config.return_value = MagicMock()
        type(config.return_value).service_name = PropertyMock(
            side_effect=NoServiceNameError("not configured")
        )

        assert _token_issued_by_dws(user) is False


def test_self_signed_token_carries_the_service_name_as_issuer():
    """Pins the assumption the origin check rests on, against the real token library."""
    with patch.dict(
        os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"}
    ):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        signing_key = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()

        user = CloudConnectorUser(
            authenticated=True, claims=UserClaims(gitlab_realm="saas", scopes=[])
        )
        token, _ = TokenAuthority(signing_key).encode(
            "sub", "saas", user, "instance-id", []
        )

        claims = jwt.get_unverified_claims(token)

    assert claims["iss"] == "gitlab-duo-workflow-service"


@pytest.mark.parametrize(
    ("issuer", "expected"),
    [("gitlab-duo-workflow-service", True), ("https://gitlab.com", False)],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_client_injected_is_forced_on_a_dws_issued_token(issuer, expected):
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True, claims=UserClaims(gitlab_realm="saas", issuer=issuer)
        ),
        mcp_tools=[
            contract_pb2.McpTool(
                name="soqlQuery",
                description="Client tool",
                inputSchema="{}",
                client_injected=False,
            )
        ],
    )

    assert workflow._mcp_tools[0]["client_injected"] is expected, (
        "Workhorse never stamps a request carrying a DWS-issued token, "
        "so the caller must not be able to claim GitLab origin"
    )


@pytest.mark.parametrize(
    ("issuer", "expected"),
    [
        ("gitlab-duo-workflow-service", set()),
        ("https://gitlab.com", {"salesforce_get_account"}),
    ],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_only_stamped_client_tools_are_preapproved_with_the_flag_on(
    tool_metadata, issuer, expected
):
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True, claims=UserClaims(gitlab_realm="saas", issuer=issuer)
        ),
        mcp_tools=[
            contract_pb2.McpTool(
                name="gitlab_get_issue", description="GitLab tool", inputSchema="{}"
            ),
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            ),
        ],
    )
    workflow._workflow_config["allow_client_injected_mcp_tools"] = True

    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=workflow._allow_client_injected_mcp_tools(),
        mcp_tools=workflow._mcp_tools,
    )

    preapproved = {
        name
        for name in ("gitlab_get_issue", "salesforce_get_account")
        if registry.is_preapproved(name)
    }
    assert preapproved == expected, (
        "With the flag on, only client tools Workhorse stamped may skip approval. "
        "A DWS-issued token is never stamped, so nothing skips it there"
    )


async def _configure_kwargs_for(
    claim, workflow_config, can_ask=True, issuer=None, language_server_version=None
):
    """Run the graph with a claim and return what ToolsRegistry.configure received."""
    workflow_config["allow_agent_to_request_user"] = can_ask
    workflow_config["allow_client_injected_mcp_tools"] = True
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            issuer=issuer,
            extra={"tool_access_policies": claim},
        ),
    )
    with (
        patch(
            "duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs"
        ),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow"
        ) as mock_gitlab_workflow,
        patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure"
        ) as mock_configure,
    ):
        mock_configure.return_value = MagicMock()
        mock_checkpointer = AsyncMock()
        mock_checkpointer.initial_status_event = "START"
        mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
        workflow = MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("software_development"),
            user,
            language_server_version=language_server_version,
        )
        await workflow._compile_and_run_graph("Test goal")

    return mock_configure.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "claim,can_ask,expected",
    [
        # No field or false: older GitLab, or the flag is off.
        ('{"allow": ["read_file"], "ask": [], "deny": []}', True, None),
        (
            '{"allow": ["read_file"], "ask": [], "deny": [], "ceiling": false}',
            True,
            None,
        ),
        (
            '{"allow": ["read_file"], "ask": [], "deny": [], "ceiling": true}',
            True,
            {"read_file"},
        ),
        # A session that cannot ask is still capped; the owner cannot opt out.
        (
            '{"allow": ["read_file"], "ask": [], "deny": [], "ceiling": true}',
            False,
            {"read_file"},
        ),
        # The raw ask list is used, so an ask rule stays out of the ceiling headless too.
        (
            '{"allow": ["read_file", "grep"], "ask": ["grep"], "deny": [], "ceiling": true}',
            False,
            {"read_file"},
        ),
        # Ask everything in a headless session still turns the ceiling on.
        ('{"allow": [], "ask": ["grep"], "deny": [], "ceiling": true}', False, set()),
        # A deny-only claim turns it on too.
        ('{"allow": [], "ask": [], "deny": ["grep"], "ceiling": true}', True, set()),
        # Rails only sets the ceiling on a resolved policy, so an empty one permits nothing
        # beyond the tools the ceiling always keeps.
        ('{"allow": [], "ask": [], "deny": [], "ceiling": true}', True, set()),
        # Without the ceiling, an empty claim is still an ungoverned session.
        ('{"allow": [], "ask": [], "deny": []}', True, None),
        # Unparsable: fails closed only when the claim still asks for the ceiling.
        ('{"allow": 5, "ceiling": true}', True, set()),
        ('{"allow": 5}', True, None),
        # Any value other than absent or false fails closed.
        ('{"allow": 5, "ceiling": "true"}', True, set()),
        ("not json", True, None),
    ],
)
async def test_compile_and_run_graph_reads_the_ceiling_from_the_signed_claim(
    workflow_config, claim, can_ask, expected
):
    kwargs = await _configure_kwargs_for(claim, workflow_config, can_ask=can_ask)

    assert kwargs["admin_allowed_preapprovals"] == _with_exemptions(claim, expected)


def _with_exemptions(claim, expected):
    """Add the tools the ceiling always keeps, unless the claim failed to parse."""
    if expected is None:
        return None
    try:
        data = json.loads(claim)
    except ValueError:
        return expected
    if not isinstance(data.get("allow", []), list):
        return expected
    ruled = set(data.get("ask", [])) | set(data.get("deny", []))
    return expected | ceiling_exempt_tool_names(
        ruled, keep_read_only=bool(data.get("allow"))
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.usefixtures("first_party_client")
@pytest.mark.parametrize("verdict", ["ask", "deny"])
@pytest.mark.parametrize(
    ("map_shape", "language_server_version", "expected_ruled"),
    [
        # Rails keeps first-party tools out of every privilege group.
        ("first_party", "9.33.0", set()),
        # That holds for any client: the gate drops the map, but the signed claim still
        # says Rails kept the name out of every group.
        ("first_party", "9.32.1", set()),
        # Without the first-party key it is an MCP rule, which may have demoted a group.
        ("empty", "9.33.0", {"mcp__duo__review"}),
        ("null", "9.33.0", {"mcp__duo__review"}),
    ],
    ids=["first_party", "old_client", "plain_mcp", "null_map"],
)
async def test_first_party_rule_keeps_the_read_only_ceiling_exemption(
    workflow_config, verdict, map_shape, language_server_version, expected_ruled
):
    # Guards against a vacuous pass: the rule must be able to change the exemption.
    assert ceiling_exempt_tool_names(set()) != ceiling_exempt_tool_names(
        {"mcp__duo__review"}
    )
    claim = {
        "allow": ["read_file"],
        verdict: ["mcp__duo__review"],
        "first_party_tools": {
            "first_party": {"mcp__duo__review": verdict},
            "empty": {},
            "null": None,
        }[map_shape],
        "ceiling": True,
    }

    kwargs = await _configure_kwargs_for(
        json.dumps(claim),
        workflow_config,
        language_server_version=LanguageServerVersion.from_string(
            language_server_version
        ),
    )

    assert kwargs["admin_allowed_preapprovals"] == {
        "read_file"
    } | ceiling_exempt_tool_names(expected_ruled)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_ceiling_ignores_a_feature_flag_header_without_the_claim(workflow_config):
    """The switch is only the signed claim, so a header the client controls changes nothing."""
    token = current_feature_flag_context.set({"duo_workflow_governance_ceiling"})
    try:
        kwargs = await _configure_kwargs_for(
            '{"allow": ["read_file"], "ask": [], "deny": []}', workflow_config
        )
    finally:
        current_feature_flag_context.reset(token)

    assert kwargs["admin_allowed_preapprovals"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
@pytest.mark.parametrize(
    "ceiling,issuer,expected",
    [
        (True, "gitlab-duo-workflow-service", False),
        (False, "gitlab-duo-workflow-service", False),
        (None, "gitlab-duo-workflow-service", False),
        (True, "https://gitlab.com", True),
        (False, "https://gitlab.com", True),
        (None, "https://gitlab.com", True),
    ],
)
async def test_client_injected_exemption_is_off_on_a_dws_issued_token(
    workflow_config, ceiling, issuer, expected
):
    claim = (
        None
        if ceiling is None
        else json.dumps(
            {"allow": ["read_file"], "ask": [], "deny": [], "ceiling": ceiling}
        )
    )

    kwargs = await _configure_kwargs_for(claim, workflow_config, issuer=issuer)

    assert kwargs["allow_client_injected_mcp_tools"] is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
@pytest.mark.parametrize(
    "claim,expected",
    [
        # The claim asks for the ceiling but cannot be read, so its ask and deny lists are lost.
        ('{"allow": "not-a-list", "ask": [], "deny": [], "ceiling": true}', False),
        # Without the ceiling an unparsable claim keeps the exemption, as before.
        ('{"allow": "not-a-list", "ask": [], "deny": []}', True),
    ],
)
async def test_client_injected_exemption_fails_closed_on_an_unparsable_ceiling_claim(
    workflow_config, claim, expected
):
    kwargs = await _configure_kwargs_for(
        claim, workflow_config, issuer="https://gitlab.com"
    )

    assert kwargs["allow_client_injected_mcp_tools"] is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_client_injected_exemption_fails_closed_when_the_origin_is_unknown(
    workflow_config,
):
    """With the ceiling on, an unknown issuer must not keep client-injected tools exempt."""
    claim = '{"allow": ["read_file"], "ask": [], "deny": [], "ceiling": true}'

    with patch(
        "duo_workflow_service.workflows.abstract_workflow.CloudConnectorConfig"
    ) as config:
        config.return_value = MagicMock()
        type(config.return_value).service_name = PropertyMock(
            side_effect=NoServiceNameError("not configured")
        )
        kwargs = await _configure_kwargs_for(
            claim, workflow_config, issuer="https://gitlab.com"
        )

    assert kwargs["allow_client_injected_mcp_tools"] is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_ceiling_drops_client_preapprovals_it_does_not_permit(workflow_config):
    """Chat reads preapproved_tools by name, so the ceiling drops names it does not permit."""
    workflow_config["allow_agent_to_request_user"] = True
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={
                "tool_access_policies": '{"allow": ["read_file", "gitlab_search"], '
                '"ask": [], "deny": [], "ceiling": true}'
            },
        ),
    )
    with (
        patch(
            "duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs"
        ),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow"
        ) as mock_gitlab_workflow,
        patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure"
        ) as mock_configure,
    ):
        registry = MagicMock()
        # The registry withholds gitlab_search, as it does for a client tool borrowing the name.
        registry.pre_approvals_allowed_by_policy.side_effect = lambda names: (
            {"read_file"} & set(names)
        )
        mock_configure.return_value = registry
        mock_checkpointer = AsyncMock()
        mock_checkpointer.initial_status_event = "START"
        mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
        workflow = MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("chat"),
            user,
        )
        await workflow._compile_and_run_graph("Test goal")

    assert workflow._preapproved_tools == ["read_file"]


async def _run_with_client_preapprovals(workflow_config, claim, can_ask):
    """Run the graph with client pre-approvals `read_file` and `start_flow`; return the workflow and kwargs."""
    workflow_config["allow_agent_to_request_user"] = can_ask
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(gitlab_realm="saas", extra={"tool_access_policies": claim}),
    )
    with (
        patch(
            "duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs"
        ),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow"
        ) as mock_gitlab_workflow,
        patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure"
        ) as mock_configure,
    ):
        registry = MagicMock()
        registry.pre_approvals_allowed_by_policy.side_effect = lambda names: (
            set(names) & mock_configure.call_args.kwargs["admin_allowed_preapprovals"]
        )
        mock_configure.return_value = registry
        mock_checkpointer = AsyncMock()
        mock_checkpointer.initial_status_event = "START"
        mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
        workflow = MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("software_development"),
            user,
        )
        workflow._preapproved_tools = ["read_file", "start_flow"]
        await workflow._compile_and_run_graph("Test goal")

    return workflow, mock_configure.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "claim,can_ask,expected_preapproved",
    [
        # Governance ran and allowed nothing, so the client list is dropped.
        ('{"allow": [], "ask": [], "deny": [], "ceiling": true}', True, []),
        # Same for a session that cannot ask.
        ('{"allow": [], "ask": [], "deny": [], "ceiling": true}', False, []),
        # With an allow list, the client list is replaced by it (unchanged from main).
        ('{"allow": ["grep"], "ask": [], "deny": [], "ceiling": true}', True, ["grep"]),
    ],
)
async def test_compile_and_run_graph_treats_an_empty_ceiling_claim_as_governed(
    workflow_config, claim, can_ask, expected_preapproved
):
    workflow, kwargs = await _run_with_client_preapprovals(
        workflow_config, claim, can_ask
    )

    assert sorted(workflow._preapproved_tools) == expected_preapproved
    # The registry gets the same answer: the allow list plus the tools always kept.
    assert kwargs["allowed_tools"] == expected_preapproved
    assert kwargs["admin_allowed_preapprovals"] == _with_exemptions(
        claim, set(expected_preapproved)
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    "claim,can_ask",
    [
        ('{"allow": [], "ask": [], "deny": [], "ceiling": true}', True),
        ('{"allow": [], "ask": [], "deny": [], "ceiling": true}', False),
        # A write-only rule leaves allow empty too, so the read-only exemption stays off.
        ('{"allow": [], "ask": [], "deny": ["run_command"], "ceiling": true}', True),
    ],
)
async def test_ceiling_with_an_empty_allow_keeps_only_start_flow(
    workflow_config, claim, can_ask
):
    workflow, kwargs = await _run_with_client_preapprovals(
        workflow_config, claim, can_ask
    )

    assert workflow._preapproved_tools == []
    assert kwargs["admin_allowed_preapprovals"] == {"start_flow"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_compile_and_run_graph_keeps_an_empty_claim_without_ceiling_ungoverned(
    workflow_config,
):
    """Without `ceiling`, empty lists still mean governance did not run, as on main."""
    workflow, kwargs = await _run_with_client_preapprovals(
        workflow_config, '{"allow": [], "ask": [], "deny": []}', can_ask=True
    )

    assert workflow._preapproved_tools == ["read_file", "start_flow"]
    assert kwargs["allowed_tools"] == []
    assert kwargs["admin_allowed_preapprovals"] is None


_DUO_REVIEW = "mcp__duo__review"

# The first release that reserves the `duo` MCP server name.
_FIRST_PARTY_CLIENT_VERSION = LanguageServerVersion.from_string("9.33.0")


@pytest.fixture(name="first_party_client")
def first_party_client_fixture():
    """A Duo CLI or Language Server websocket client, the only kind trusted with first-party names."""
    token = client_type.set("node-websocket")
    yield
    client_type.reset(token)


_FIRST_PARTY_CLAIMS: dict[str, dict[str, Any] | None] = {
    "absent": None,
    "ungoverned_default_allow": {"first_party_tools": {_DUO_REVIEW: "allow"}},
    # Governed claims as Rails sends them: other tools in the lists, the first-party name
    # only in the map, except that a deny is also mirrored into the deny list.
    "governed_allow": {
        "allow": ["read_file"],
        "first_party_tools": {_DUO_REVIEW: "allow"},
    },
    "governed_ask": {
        "allow": ["read_file"],
        "first_party_tools": {_DUO_REVIEW: "ask"},
    },
    # Ungoverned: no lists at all, so only the registry's own fold can remove it.
    "first_party_only_ask": {"first_party_tools": {_DUO_REVIEW: "ask"}},
    "governed_deny": {
        "deny": [_DUO_REVIEW],
        "first_party_tools": {_DUO_REVIEW: "deny"},
    },
    # Only that entry is ignored; the rest of the claim stays in force.
    "unknown_verdict": {
        "deny": ["run_command"],
        "first_party_tools": {_DUO_REVIEW: "sometimes"},
    },
}


def _first_party_user(claim_name: str) -> CloudConnectorUser:
    claim = _FIRST_PARTY_CLAIMS[claim_name]
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            issuer="https://gitlab.example.com",
            extra={} if claim is None else {"tool_access_policies": claim},
        ),
    )


async def _chat_prompts_for(
    registry: ToolsRegistry, workflow: AbstractWorkflow, tool_name: str
) -> bool:
    """Whether chat would prompt for one call, through ChatAgent._get_approvals on the real registry.

    The session-approval lookup answers "not approved", so only pre-approval can skip the prompt.
    """
    registry._gl_http_client = AsyncMock()
    registry._gl_http_client.graphql.return_value = {
        "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": False}]}
    }
    prompt_adapter = Mock()
    prompt_adapter.get_model.return_value._is_auto_approved_by_agentic_mock_model = (
        False
    )
    agent = ChatAgent(
        name="Chat Agent",
        prompt_adapter=prompt_adapter,
        tools_registry=registry,
        toolset=registry.toolset(registry.mcp_tool_names()),
        system_template_override=None,
        optimizer_pipeline=Mock(),
    )
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": tool_name, "args": {}, "id": "call_1", "type": "tool_call"}
        ],
    )
    # _get_approvals reads only the project from the state.
    state: Any = {"project": None}
    approval_required, _, _, _, _ = await agent._get_approvals(
        message, workflow._preapproved_tools or [], state
    )
    return approval_required


def _client_mcp_tools() -> list[contract_pb2.McpTool]:
    return [
        contract_pb2.McpTool(
            name=_DUO_REVIEW,
            description="Review the diff",
            inputSchema="{}",
            client_injected=True,
        ),
        contract_pb2.McpTool(
            name="salesforce_get_account",
            description="External client tool",
            inputSchema="{}",
            client_injected=True,
        ),
    ]


@pytest.mark.parametrize(
    ("claim_name", "expected_first_party"),
    [
        ("absent", False),
        ("ungoverned_default_allow", True),
        ("governed_allow", True),
        ("governed_ask", True),
        ("first_party_only_ask", True),
        # Kept through the toggle; the registry removes it.
        ("governed_deny", True),
        ("unknown_verdict", False),
    ],
)
@pytest.mark.parametrize("mcp_enabled", [True, False], ids=["mcp_on", "mcp_off"])
@pytest.mark.usefixtures("first_party_client")
@patch(
    "duo_workflow_service.workflows.abstract_workflow.strips_client_mcp_trust",
    return_value=True,
)
def test_first_party_claim_exempts_client_tool_from_mcp_toggle(
    _mock_strips_client_mcp_trust, claim_name, expected_first_party, mcp_enabled
):
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        _first_party_user(claim_name),
        [
            *_client_mcp_tools(),
            # A user server `duo..review` with a tool `-`: sanitises to the same name.
            contract_pb2.McpTool(
                name="mcp__duo..review__-",
                description="Alias",
                inputSchema="{}",
                client_injected=True,
            ),
        ],
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    workflow._workflow_config = {"mcp_enabled": mcp_enabled}

    review, external, alias = workflow._mcp_tools
    assert review["first_party"] is expected_first_party
    assert review["description"].startswith(UNTRUSTED_MCP_WARNING) is (
        not expected_first_party
    )
    assert external["first_party"] is False
    assert alias["first_party"] is False
    assert alias["description"].startswith(UNTRUSTED_MCP_WARNING)

    permitted = [tool["original_name"] for tool in workflow._permitted_mcp_tools()]
    if mcp_enabled:
        assert permitted == [
            _DUO_REVIEW,
            "salesforce_get_account",
            "mcp__duo..review__-",
        ]
    else:
        assert permitted == ([_DUO_REVIEW] if expected_first_party else [])


@pytest.mark.usefixtures("first_party_client")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_first_party_claim_is_ignored_on_dws_issued_tokens():
    """Runner flows get DWS-issued tokens too, where every MCP tool counts as client-injected."""
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                gitlab_realm="saas",
                issuer="gitlab-duo-workflow-service",
                extra={
                    "tool_access_policies": _FIRST_PARTY_CLAIMS[
                        "ungoverned_default_allow"
                    ]
                },
            ),
        ),
        [
            contract_pb2.McpTool(name=_DUO_REVIEW, inputSchema="{}"),
            contract_pb2.McpTool(name="soqlQuery", inputSchema="{}"),
        ],
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    workflow._workflow_config = {"mcp_enabled": False}

    assert [tool["client_injected"] for tool in workflow._mcp_tools] == [True, True]
    assert [tool["first_party"] for tool in workflow._mcp_tools] == [False, False]
    assert workflow._permitted_mcp_tools() == []


@pytest.mark.parametrize(
    ("issuer", "request_client_type", "version", "expected_reason"),
    [
        (None, "node-websocket", "9.33.0", None),
        # Checked in order, so the first failing input names the reason.
        ("gitlab-duo-workflow-service", "vscode", "9.32.1", "dws_issued_token"),
        (None, "vscode", "9.32.1", "client_type"),
        (None, None, "9.33.0", "client_type"),
        (None, "node-websocket", "9.32.1", "language_server_version"),
        (None, "node-websocket", None, "language_server_version"),
    ],
    ids=[
        "trusted",
        "dws_token_first",
        "client_type_before_version",
        "no_client_type",
        "old_version",
        "no_version",
    ],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_first_party_untrusted_reason_takes_every_input_explicitly(
    issuer, request_client_type, version, expected_reason
):
    """No request context: the gate decides from its arguments alone."""
    user = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_realm="saas", issuer=issuer)
    )

    assert (
        _first_party_untrusted_reason(
            user,
            request_client_type,
            LanguageServerVersion.from_string(version) if version else None,
        )
        == expected_reason
    )


@pytest.mark.parametrize(
    ("client", "version", "issuer", "expected_reason"),
    [
        ("node-websocket", "9.33.0", None, None),
        ("node-websocket", "10.0.0", None, None),
        # Released clients before 9.33.0 do not reserve the `duo` server name.
        ("node-websocket", "9.32.1", None, "language_server_version"),
        ("node-websocket", None, None, "language_server_version"),
        ("vscode", "9.33.0", None, "client_type"),
        (None, "9.33.0", None, "client_type"),
        ("node-websocket", "9.33.0", "gitlab-duo-workflow-service", "dws_issued_token"),
    ],
    ids=[
        "at_minimum",
        "above_minimum",
        "below_minimum",
        "no_version",
        "other_client",
        "no_client_type",
        "dws_issued_token",
    ],
)
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
def test_first_party_claim_needs_a_client_that_reserves_the_name(
    client, version, issuer, expected_reason
):
    token = client_type.set(client)
    try:
        with capture_logs() as cap_logs:
            workflow = MockWorkflow(
                "id",
                {},
                GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        gitlab_realm="saas",
                        issuer=issuer,
                        extra={
                            "tool_access_policies": _FIRST_PARTY_CLAIMS[
                                "ungoverned_default_allow"
                            ]
                        },
                    ),
                ),
                _client_mcp_tools(),
                language_server_version=(
                    LanguageServerVersion.from_string(version) if version else None
                ),
            )
    finally:
        client_type.reset(token)

    trusted = expected_reason is None
    assert workflow._first_party_tools == ({_DUO_REVIEW: "allow"} if trusted else {})
    assert workflow._mcp_tools[0]["first_party"] is trusted
    assert [
        e["reason"]
        for e in cap_logs
        if e["event"] == "Ignoring first-party MCP tools from tool_access_policies"
    ] == ([] if trusted else [expected_reason])


@pytest.mark.parametrize("claim_name", ["absent", "governed_deny"])
def test_no_first_party_discard_log_without_a_claimed_map(claim_name):
    """Only a non-empty map that gets discarded is worth a log line."""
    claim = _FIRST_PARTY_CLAIMS[claim_name]
    if claim is not None:
        claim = {
            key: value for key, value in claim.items() if key != "first_party_tools"
        }
    with capture_logs() as cap_logs:
        MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("software_development"),
            CloudConnectorUser(
                authenticated=True,
                claims=UserClaims(
                    gitlab_realm="saas",
                    extra={} if claim is None else {"tool_access_policies": claim},
                ),
            ),
        )

    assert not [
        e
        for e in cap_logs
        if e["event"] == "Ignoring first-party MCP tools from tool_access_policies"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch(
    "duo_workflow_service.workflows.abstract_workflow.strips_client_mcp_trust",
    return_value=True,
)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@pytest.mark.parametrize(
    ("claim_name", "verdict"),
    [
        ("absent", None),
        ("ungoverned_default_allow", "allow"),
        ("governed_allow", "allow"),
        ("governed_ask", "ask"),
        ("first_party_only_ask", "ask"),
        ("governed_deny", "deny"),
        ("unknown_verdict", None),
    ],
)
@pytest.mark.parametrize(
    "pre_approved_agent_privileges_names",
    [[], ["run_mcp_tools"]],
    ids=["build", "auto"],
)
@pytest.mark.parametrize("mcp_enabled", [True, False], ids=["mcp_on", "mcp_off"])
@pytest.mark.parametrize(
    "allow_agent_to_request_user", [True, False], ids=["can_ask", "cannot_ask"]
)
@pytest.mark.parametrize("agent_privileges_names", [["run_mcp_tools"]])
@pytest.mark.usefixtures("first_party_client")
async def test_first_party_verdict_reaches_the_registry(
    mock_gitlab_workflow,
    _mock_strips_client_mcp_trust,
    claim_name,
    verdict,
    pre_approved_agent_privileges_names,
    mcp_enabled,
    allow_agent_to_request_user,
):
    """The claim drives the real registry: presence, pre-approval and forced prompts per verdict."""
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    real_configure = ToolsRegistry.configure
    registries: list[ToolsRegistry] = []

    async def capture_registry(**kwargs):
        registry = await real_configure(**kwargs)
        registries.append(registry)
        return registry

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        _first_party_user(claim_name),
        _client_mcp_tools(),
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    with patch(
        "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
        side_effect=capture_registry,
    ):
        await workflow._compile_and_run_graph("Test goal")

    [registry] = registries
    present = _DUO_REVIEW in registry.toolset(registry.mcp_tool_names())
    auto = bool(pre_approved_agent_privileges_names)

    if verdict is None:
        # Today's behaviour: governed by the toggle and the privilege group.
        assert present is mcp_enabled
        assert registry.is_preapproved(_DUO_REVIEW) is (mcp_enabled and auto)
    elif verdict == "allow":
        assert present
        assert registry.is_preapproved(_DUO_REVIEW)
        assert not await _chat_prompts_for(registry, workflow, _DUO_REVIEW)
    elif verdict == "ask":
        # Without a user to answer, ask folds into deny.
        assert present is allow_agent_to_request_user
        # Never degrades to allow, even when the privilege group is pre-approved.
        assert not registry.is_preapproved(_DUO_REVIEW)
        if present:
            assert await _chat_prompts_for(registry, workflow, _DUO_REVIEW)
    else:
        assert not present
        assert not registry.is_preapproved(_DUO_REVIEW)

    assert registry.ask_listed_tool_names([_DUO_REVIEW]) == (
        {_DUO_REVIEW} if verdict == "ask" and allow_agent_to_request_user else set()
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data", "first_party_client")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@pytest.mark.parametrize("agent_privileges_names", [["run_mcp_tools"]])
@pytest.mark.parametrize("mcp_enabled", [True])
@pytest.mark.parametrize("allow_agent_to_request_user", [True])
async def test_ungoverned_first_party_ask_overrides_client_preapproval(
    mock_gitlab_workflow,
):
    """Chat skips approval for any name in `_preapproved_tools`, and the CLI pre-approves its own server there."""
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    real_configure = ToolsRegistry.configure
    registries: list[ToolsRegistry] = []

    async def capture_registry(**kwargs):
        registry = await real_configure(**kwargs)
        registries.append(registry)
        return registry

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("chat"),
        _first_party_user("first_party_only_ask"),
        _client_mcp_tools(),
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
        preapproved_tools=[_DUO_REVIEW, "read_file"],
    )
    with patch(
        "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
        side_effect=capture_registry,
    ):
        await workflow._compile_and_run_graph("Test goal")

    [registry] = registries
    assert _DUO_REVIEW in registry.toolset(registry.mcp_tool_names())
    assert registry.ask_listed_tool_names([_DUO_REVIEW]) == {_DUO_REVIEW}
    # The rest of the client's list is untouched: the claim is ungoverned.
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.parametrize(
    ("allow_agent_to_request_user", "trusted", "expected_denied"),
    [
        (False, True, [_DUO_REVIEW]),
        # A user can answer, so the tool prompts instead.
        (True, True, []),
        # An untrusted client gets no first-party map, so nothing is folded.
        (False, False, []),
    ],
    ids=["cannot_ask", "can_ask", "untrusted_client"],
)
async def test_unanswerable_first_party_ask_is_listed_as_denied(
    mock_tools_registry,
    mock_gitlab_workflow,
    allow_agent_to_request_user,
    trusted,
    expected_denied,
):
    """The prompt and the registry must agree the tool is gone, without the map turning governance on."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    token = client_type.set("node-websocket" if trusted else "vscode")
    try:
        workflow = MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("chat"),
            _first_party_user("first_party_only_ask"),
            _client_mcp_tools(),
            language_server_version=_FIRST_PARTY_CLIENT_VERSION,
            preapproved_tools=["read_file"],
        )
    finally:
        client_type.reset(token)
    await workflow._compile_and_run_graph("Test goal")

    assert workflow._denied_tools == expected_denied
    assert mock_tools_registry.call_args.kwargs["denied_tools"] == expected_denied
    # Ungoverned claim: the client's own list is not capped to an empty allow list.
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
@pytest.mark.usefixtures("first_party_client")
async def test_unknown_first_party_verdict_keeps_the_rest_of_the_claim(
    mock_tools_registry, mock_gitlab_workflow
):
    """A verdict a newer Rails adds must cost only that entry, not fail the claim closed."""
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                gitlab_realm="saas",
                extra={
                    "tool_access_policies": {
                        "allow": ["read_file"],
                        "deny": ["run_command"],
                        "first_party_tools": {
                            _DUO_REVIEW: "allow",
                            "mcp__duo__other": "sometimes",
                        },
                    }
                },
            ),
        ),
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    workflow._preapproved_tools = ["create_issue"]
    await workflow._compile_and_run_graph("Test goal")

    # The allow-list ceiling applied rather than the fail-closed clear.
    assert workflow._preapproved_tools == ["read_file"]
    assert "run_command" in workflow._denied_tools
    assert mock_tools_registry.call_args.kwargs["first_party_tools"] == {
        _DUO_REVIEW: "allow"
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@pytest.mark.parametrize("verdict", ["allow", "ask", "deny"])
@pytest.mark.parametrize(
    "pre_approved_agent_privileges_names",
    [[], ["run_mcp_tools"]],
    ids=["build", "auto"],
)
@pytest.mark.parametrize(
    "allow_agent_to_request_user", [True, False], ids=["can_ask", "cannot_ask"]
)
@pytest.mark.parametrize("mcp_enabled", [True])
@pytest.mark.parametrize("agent_privileges_names", [["run_mcp_tools"]])
@pytest.mark.usefixtures("first_party_client")
async def test_first_party_verdict_with_the_ceiling_on(
    mock_gitlab_workflow,
    verdict,
    pre_approved_agent_privileges_names,
    allow_agent_to_request_user,
):
    """The ceiling switched on from the claim keeps first-party verdicts intact and still refuses aliases."""
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer

    # Rails puts the verdict in the map and mirrors only a deny into the deny list.
    claim: dict[str, Any] = {
        "allow": ["read_file"],
        "first_party_tools": {_DUO_REVIEW: verdict},
        "ceiling": True,
    }
    if verdict == "deny":
        claim["deny"] = [_DUO_REVIEW]

    real_configure = ToolsRegistry.configure
    registries: list[ToolsRegistry] = []

    async def capture_registry(**kwargs):
        registry = await real_configure(**kwargs)
        registries.append(registry)
        return registry

    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                gitlab_realm="saas",
                issuer="https://gitlab.example.com",
                extra={"tool_access_policies": claim},
            ),
        ),
        [
            *_client_mcp_tools(),
            contract_pb2.McpTool(
                name="mcp__duo..review__-", inputSchema="{}", client_injected=True
            ),
        ],
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )
    with patch(
        "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
        side_effect=capture_registry,
    ):
        await workflow._compile_and_run_graph("Test goal")

    [registry] = registries
    present = _DUO_REVIEW in registry.toolset(registry.mcp_tool_names())

    # The ceiling is on: a plain client tool loses its privilege pre-approval in auto.
    assert not registry.is_preapproved("salesforce_get_account")
    # The alias is refused whichever verdict applies.
    assert all(
        getattr(registry.get(name), "_original_mcp_name", None) != "mcp__duo..review__-"
        for name in registry.mcp_tool_names()
    )

    if verdict == "allow":
        assert present
        assert registry.is_preapproved(_DUO_REVIEW)
        # Not on chat's own list (no allow mirror); the registry pre-approval covers it.
        assert _DUO_REVIEW not in workflow._preapproved_tools
        assert not await _chat_prompts_for(registry, workflow, _DUO_REVIEW)
    elif verdict == "ask":
        assert present is allow_agent_to_request_user
        assert not registry.is_preapproved(_DUO_REVIEW)
        if present:
            assert await _chat_prompts_for(registry, workflow, _DUO_REVIEW)
    else:
        assert not present
        assert not registry.is_preapproved(_DUO_REVIEW)

    assert registry.ask_listed_tool_names([_DUO_REVIEW]) == (
        {_DUO_REVIEW} if verdict == "ask" and allow_agent_to_request_user else set()
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("first_party_tools", "expected_ceiling", "expected_map"),
    [
        # A malformed field fails the claim, and with it the ceiling, closed.
        (["mcp__duo__review"], set(), {}),
        # Null means no exemptions; the ceiling applies as usual.
        (None, {"read_file"}, {}),
        # An unknown verdict costs only that entry; the ceiling and the known entry stay.
        (
            {"mcp__duo__review": "allow", "mcp__duo__other": "sometimes"},
            {"read_file"},
            {"mcp__duo__review": "allow"},
        ),
    ],
    ids=["non_object", "null", "unknown_verdict"],
)
# A trusted client, so the map comes from the parser and not from the client gate.
@pytest.mark.usefixtures("first_party_client")
async def test_first_party_claim_errors_with_the_ceiling_on(
    workflow_config, first_party_tools, expected_ceiling, expected_map
):
    claim = {
        "allow": ["read_file"],
        "first_party_tools": first_party_tools,
        "ceiling": True,
    }

    kwargs = await _configure_kwargs_for(
        json.dumps(claim),
        workflow_config,
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
    )

    assert kwargs["admin_allowed_preapprovals"] == (
        expected_ceiling | ceiling_exempt_tool_names(set())
        if expected_ceiling
        else set()
    )
    assert kwargs["first_party_tools"] == expected_map


def _workflow_with_claims(extra):
    user = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_realm="self-managed", extra=extra)
    )
    workflow = MockWorkflow(
        "123",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        user,
    )
    workflow._workflow_config = {
        "allow_agent_to_request_user": True,
        "workflow_status": "created",
    }
    return workflow


_GATE = (
    "duo_workflow_service.workflows.abstract_workflow."
    "supports_tool_access_policies_field"
)


def _workflow_with_loaded_policy(policy):
    workflow = _workflow_with_claims({})
    workflow._workflow_config["tool_access_policies"] = policy
    return workflow


@pytest.mark.asyncio
@patch(_GATE, return_value=True)
async def test_merge_governance_policies_applies_the_loaded_policy(_mock_gate):
    workflow = _workflow_with_loaded_policy(
        {"allow": ["read_file"], "ask": [], "deny": ["run_command"]}
    )

    await workflow._merge_governance_policies()

    assert workflow._denied_tools == ["run_command"]
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@patch(_GATE, return_value=True)
async def test_merge_governance_policies_applies_a_loaded_ceiling(_mock_gate):
    workflow = _workflow_with_loaded_policy(
        {"allow": ["read_file"], "ask": [], "deny": [], "ceiling": True}
    )

    await workflow._merge_governance_policies()

    assert workflow._admin_allowed_preapprovals is not None
    assert "read_file" in workflow._admin_allowed_preapprovals


@pytest.mark.asyncio
@patch(_GATE, return_value=True)
async def test_merge_governance_policies_keeps_an_empty_loaded_policy_ungoverned(
    _mock_gate,
):
    workflow = _workflow_with_loaded_policy({"allow": [], "ask": [], "deny": []})
    preapproved = list(workflow._preapproved_tools)

    await workflow._merge_governance_policies()

    assert workflow._preapproved_tools == preapproved
    assert workflow._denied_tools == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"tool_access_policies": '{"allow": [], "ask": [], "deny": ["create_issue"]}'},
        {"tool_access_policies": "not json"},
    ],
    ids=["claim", "unparsable_claim"],
)
@patch(_GATE, return_value=True)
async def test_merge_governance_policies_ignores_the_loaded_policy_when_the_token_has_a_claim(
    _mock_gate, extra
):
    workflow = _workflow_with_claims(extra)
    workflow._workflow_config["tool_access_policies"] = {
        "allow": ["read_file"],
        "ask": [],
        "deny": [],
    }

    await workflow._merge_governance_policies()

    assert "read_file" not in workflow._preapproved_tools
    assert not workflow._loads_tool_access_policies()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["claim", "field"])
@pytest.mark.usefixtures("first_party_client")
@patch(_GATE, return_value=True)
async def test_merge_governance_policies_applies_first_party_verdicts_from_either_source(
    _mock_gate, source
):
    policy = _FIRST_PARTY_CLAIMS["first_party_only_ask"]
    workflow = MockWorkflow(
        "id",
        {},
        GLReportingEventContext.from_workflow_definition("software_development"),
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                gitlab_realm="self-managed",
                extra={"tool_access_policies": policy} if source == "claim" else {},
            ),
        ),
        _client_mcp_tools(),
        language_server_version=_FIRST_PARTY_CLIENT_VERSION,
        preapproved_tools=[_DUO_REVIEW, "read_file"],
    )
    workflow._workflow_config = {
        "allow_agent_to_request_user": True,
        # Rails always sends the three lists.
        "tool_access_policies": (
            {"allow": [], "ask": [], "deny": [], **policy}
            if source == "field"
            else None
        ),
    }

    await workflow._merge_governance_policies()

    assert workflow._first_party_tools == {_DUO_REVIEW: "ask"}
    assert workflow._mcp_tools[0]["first_party"] is True
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@patch(_GATE, return_value=False)
async def test_merge_governance_policies_ignores_the_field_on_older_gitlab(_mock_gate):
    workflow = _workflow_with_loaded_policy(None)

    await workflow._merge_governance_policies()

    assert workflow._denied_tools == []
    assert not workflow._loads_tool_access_policies()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy",
    [None, {"allow": [], "deny": []}, {"allow": "read_file", "ask": [], "deny": []}],
    ids=["missing", "partial", "malformed"],
)
@patch(_GATE, return_value=True)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
async def test_merge_governance_policies_drops_and_ends_the_session(
    mock_status_updater, _mock_gate, policy
):
    mock_status_updater.return_value.update_workflow_status = AsyncMock()
    workflow = _workflow_with_loaded_policy(policy)

    with pytest.raises(NotifiableException, match="could not load the tool rules"):
        await workflow._merge_governance_policies()

    mock_status_updater.return_value.update_workflow_status.assert_awaited_once_with(
        "123",
        WorkflowStatusEventEnum.DROP,
        drop_reason="tool_rules_unavailable",
    )


@pytest.mark.asyncio
@patch(_GATE, return_value=True)
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
async def test_merge_governance_policies_keeps_a_resumed_session_status(
    mock_status_updater, _mock_gate
):
    mock_status_updater.return_value.update_workflow_status = AsyncMock()
    workflow = _workflow_with_loaded_policy(None)
    workflow._workflow_config["workflow_status"] = "tool_call_approval_required"

    with pytest.raises(NotifiableException, match="could not load the tool rules"):
        await workflow._merge_governance_policies()

    mock_status_updater.return_value.update_workflow_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project_id,claim,gate,expected",
    [
        (
            7,
            None,
            True,
            {"tool_access_policies_project_id": 7, "with_tool_access_policies": True},
        ),
        (
            None,
            None,
            True,
            {
                "tool_access_policies_project_id": None,
                "with_tool_access_policies": True,
            },
        ),
        (
            7,
            '{"allow": [], "ask": [], "deny": []}',
            True,
            {"with_tool_access_policies": False},
        ),
        (7, None, False, {"with_tool_access_policies": False}),
    ],
    ids=["claim_absent", "no_project", "claim_present", "older_gitlab"],
)
@patch("duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs")
@patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
@patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
async def test_compile_and_run_graph_requests_the_policy_only_without_a_claim(
    mock_tools_registry,
    mock_gitlab_workflow,
    _mock_convert_mcp_tools,
    mock_fetch_workflow_and_container_data,
    workflow_config,
    project_id,
    claim,
    gate,
    expected,
):
    mock_tools_registry.return_value = MagicMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.initial_status_event = "START"
    mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
    workflow_config["tool_access_policies"] = {
        "allow": [],
        "ask": [],
        "deny": ["run_command"],
    }
    with patch(_GATE, return_value=gate):
        workflow = _workflow_with_claims(
            {"tool_access_policies": claim} if claim else {}
        )
        token = current_event_context.set(EventContext(project_id=project_id))
        try:
            await workflow._compile_and_run_graph("Test goal")
        finally:
            current_event_context.reset(token)

    kwargs = mock_fetch_workflow_and_container_data.call_args.kwargs
    assert {key: kwargs[key] for key in expected} == expected
    assert ("run_command" in workflow._denied_tools) is (claim is None and gate)


@pytest.mark.parametrize("gate", [True, False])
def test_outbox_matches_http_responses_by_id_only_on_governed_versions(gate):
    with patch(_GATE, return_value=gate):
        workflow = _workflow_with_claims({})

    assert workflow._outbox._exact_http_responses is gate


@contextlib.contextmanager
def _client_capabilities(
    capabilities, gl_version="19.6.0", mode=contract_pb2.AGENT_MODE_UNSPECIFIED
):
    caps_token = client_capabilities.set(set(capabilities))
    version_token = gitlab_version.set(gl_version)
    mode_token = agent_mode.set(mode)
    try:
        yield
    finally:
        client_capabilities.reset(caps_token)
        gitlab_version.reset(version_token)
        agent_mode.reset(mode_token)


async def _run_with_promotion(
    claim,
    workflow_config,
    capabilities,
    can_ask=True,
    gl_version="19.6.0",
    mode=contract_pb2.AGENT_MODE_UNSPECIFIED,
    configure=None,
):
    """Run the graph on an auto mode turn and return what ToolsRegistry.configure received and the workflow.

    ``configure`` replaces the stubbed registry, for a test that needs a real one.
    """
    workflow_config["allow_agent_to_request_user"] = can_ask
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            gitlab_realm="saas",
            extra={"tool_access_policies": claim},
        ),
    )
    with (
        _client_capabilities(capabilities, gl_version, mode),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.convert_mcp_tools_to_configs"
        ),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow"
        ) as mock_gitlab_workflow,
        patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
            side_effect=configure,
        ) as mock_configure,
    ):
        if configure is None:
            mock_configure.return_value = MagicMock()
        mock_checkpointer = AsyncMock()
        mock_checkpointer.initial_status_event = "START"
        mock_gitlab_workflow.return_value.__aenter__.return_value = mock_checkpointer
        workflow = MockWorkflow(
            "id",
            {},
            GLReportingEventContext.from_workflow_definition("software_development"),
            user,
            preapproved_tools=["run_command"],
        )
        await workflow._compile_and_run_graph("Test goal")

    return mock_configure.call_args.kwargs, workflow


_PROMOTE_CLAIM = {
    "allow": ["read_file"],
    "ask": [],
    "deny": [],
    "promote": ["edit_file", "create_file_with_contents"],
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("ceiling", [False, True])
@pytest.mark.parametrize(
    ("capabilities", "can_ask", "expected"),
    [
        (["auto_mode"], True, ["create_file_with_contents", "edit_file"]),
        # Build mode: the client did not engage auto mode this turn.
        ([], True, []),
        # A session that cannot prompt keeps halting instead.
        (["auto_mode"], False, []),
        ([], False, []),
    ],
)
async def test_promote_applies_only_on_an_auto_mode_turn_that_can_prompt(
    workflow_config, capabilities, can_ask, expected, ceiling
):
    claim = {**_PROMOTE_CLAIM, "ceiling": ceiling}

    kwargs, _ = await _run_with_promotion(
        json.dumps(claim), workflow_config, capabilities, can_ask=can_ask
    )

    assert kwargs["promoted_tools"] == expected


_PROMOTED = ["create_file_with_contents", "edit_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("mode", "capabilities", "expected"),
    [
        # Field only: client sends agent_mode but not the capability.
        (contract_pb2.AGENT_MODE_AUTO, [], _PROMOTED),
        # Capability only: a client released before the field, or a Workhorse that drops it.
        (contract_pb2.AGENT_MODE_UNSPECIFIED, ["auto_mode"], _PROMOTED),
        # Both, as a current client sends them.
        (contract_pb2.AGENT_MODE_AUTO, ["auto_mode"], _PROMOTED),
        # Neither.
        (contract_pb2.AGENT_MODE_UNSPECIFIED, [], []),
        # A known mode other than auto never promotes, with or without the capability.
        (contract_pb2.AGENT_MODE_BUILD, ["auto_mode"], []),
        (contract_pb2.AGENT_MODE_PLAN, ["auto_mode"], []),
        (contract_pb2.AGENT_MODE_BUILD, [], []),
        # A mode this build does not know falls back to the capability.
        (99, ["auto_mode"], _PROMOTED),
        (99, [], []),
    ],
)
async def test_promote_reads_agent_mode_before_the_auto_mode_capability(
    workflow_config, mode, capabilities, expected
):
    kwargs, _ = await _run_with_promotion(
        json.dumps(_PROMOTE_CLAIM), workflow_config, capabilities, mode=mode
    )

    assert kwargs["promoted_tools"] == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("mode", "capabilities", "logged"),
    [
        (contract_pb2.AGENT_MODE_BUILD, ["auto_mode"], True),
        (contract_pb2.AGENT_MODE_AUTO, [], False),
        (contract_pb2.AGENT_MODE_AUTO, ["auto_mode"], False),
        (contract_pb2.AGENT_MODE_BUILD, [], False),
    ],
)
async def test_agent_mode_logs_only_a_capability_that_claims_auto_against_it(
    workflow_config, mode, capabilities, logged
):
    with capture_logs() as logs:
        await _run_with_promotion(
            json.dumps(_PROMOTE_CLAIM), workflow_config, capabilities, mode=mode
        )

    messages = [entry["event"] for entry in logs]
    assert (
        "agent_mode and the auto_mode capability disagree, using agent_mode" in messages
    ) is logged


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_promote_with_agent_mode_works_on_a_gitlab_before_capabilities(
    workflow_config,
):
    """Only a Workhorse that knows the field forwards it, so the 18.7 capability guard does not apply."""
    kwargs, _ = await _run_with_promotion(
        json.dumps(_PROMOTE_CLAIM),
        workflow_config,
        [],
        gl_version="18.6.0",
        mode=contract_pb2.AGENT_MODE_AUTO,
    )

    assert kwargs["promoted_tools"] == _PROMOTED


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_promote_needs_a_gitlab_that_forwards_capabilities(workflow_config):
    kwargs, _ = await _run_with_promotion(
        json.dumps(_PROMOTE_CLAIM),
        workflow_config,
        ["auto_mode"],
        gl_version="18.6.0",
    )

    assert kwargs["promoted_tools"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_promote_never_overrides_an_explicit_ask_or_deny(workflow_config):
    claim = {
        "allow": ["read_file"],
        "ask": ["run_command"],
        "deny": ["create_commit"],
        "promote": ["edit_file", "run_command", "create_commit"],
    }

    kwargs, _ = await _run_with_promotion(
        json.dumps(claim), workflow_config, ["auto_mode"]
    )

    assert kwargs["promoted_tools"] == ["edit_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("promote", "expected"),
    [
        (None, []),
        ("edit_file", []),
        ({"edit_file": True}, []),
        ([1, "edit_file", None], []),
        ([], []),
    ],
)
async def test_malformed_promote_keeps_the_rest_of_the_claim(
    workflow_config, promote, expected
):
    claim = {"allow": ["read_file"], "ask": ["grep"], "deny": [], "promote": promote}

    kwargs, workflow = await _run_with_promotion(
        json.dumps(claim), workflow_config, ["auto_mode"]
    )

    assert kwargs["promoted_tools"] == expected
    assert kwargs["allowed_tools"] == ["read_file"]
    assert kwargs["ask_tools"] == ["grep"]
    assert workflow._preapproved_tools == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_unparsable_claim_promotes_nothing(workflow_config):
    claim = '{"allow": 5, "promote": ["edit_file"], "ceiling": true}'

    kwargs, workflow = await _run_with_promotion(claim, workflow_config, ["auto_mode"])

    assert kwargs["promoted_tools"] == []
    assert kwargs["admin_allowed_preapprovals"] == set()
    assert workflow._preapproved_tools == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("ceiling", [False, True])
async def test_promote_leaves_every_other_pre_approval_input_unchanged(
    workflow_config, ceiling
):
    """Promoted names reach the registry only as promoted_tools, never through a list chat state or the ceiling
    reads."""
    without = {"allow": ["read_file"], "ask": ["grep"], "deny": [], "ceiling": ceiling}

    baseline, baseline_workflow = await _run_with_promotion(
        json.dumps(without), workflow_config, ["auto_mode"]
    )
    promoted, promoted_workflow = await _run_with_promotion(
        json.dumps({**without, "promote": ["edit_file"]}),
        workflow_config,
        ["auto_mode"],
    )

    assert promoted["promoted_tools"] == ["edit_file"]
    for key in ("allowed_tools", "admin_allowed_preapprovals", "ask_tools"):
        assert promoted[key] == baseline[key]
    assert promoted_workflow._preapproved_tools == baseline_workflow._preapproved_tools
    assert "edit_file" not in promoted_workflow._preapproved_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("capabilities", [[], ["auto_mode"]])
async def test_a_promote_only_claim_stays_ungoverned(workflow_config, capabilities):
    """A promote list alone does not make the claim governance, so the client's own list stays in force."""
    claim = {"allow": [], "ask": [], "deny": [], "promote": ["edit_file"]}

    kwargs, workflow = await _run_with_promotion(
        json.dumps(claim), workflow_config, capabilities
    )

    assert kwargs["promoted_tools"] == []
    assert kwargs["promotable_tools"] == []
    assert workflow._preapproved_tools == ["run_command"]


_DONT_ASK_CLAIM = {"allow": ["read_file"], "ask": [], "deny": ["create_commit"]}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("approval_mode", "can_ask", "expected"),
    [
        ("dont_ask", False, OnApprovalNeeded.DENY),
        # An explicit null. The absent field has its own test below.
        (None, False, OnApprovalNeeded.HALT),
        # A session that can ask is asked, whatever the claim says.
        ("dont_ask", True, OnApprovalNeeded.ASK),
        (None, True, OnApprovalNeeded.ASK),
    ],
)
async def test_dont_ask_denies_unanswered_approvals_only_in_a_session_that_cannot_ask(
    workflow_config, approval_mode, can_ask, expected
):
    claim = {**_DONT_ASK_CLAIM, "approval_mode": approval_mode}

    kwargs, _ = await _run_with_promotion(
        json.dumps(claim), workflow_config, [], can_ask=can_ask
    )

    assert kwargs["on_approval_needed"] is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_approval_mode_absent_from_the_claim_halts(workflow_config):
    kwargs, _ = await _run_with_promotion(
        json.dumps(_DONT_ASK_CLAIM), workflow_config, [], can_ask=False
    )

    assert kwargs["on_approval_needed"] is OnApprovalNeeded.HALT


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
# Anything but a value this service knows keeps the run halting, including the old `cannot_ask` shapes.
@pytest.mark.parametrize(
    "approval_mode", ["bypass", "DONT_ASK", "deny", True, 1, ["dont_ask"]]
)
async def test_unknown_approval_mode_keeps_the_rest_of_the_claim(
    workflow_config, approval_mode
):
    claim = {**_DONT_ASK_CLAIM, "approval_mode": approval_mode}

    kwargs, workflow = await _run_with_promotion(
        json.dumps(claim), workflow_config, [], can_ask=False
    )

    assert kwargs["on_approval_needed"] is OnApprovalNeeded.HALT
    assert kwargs["allowed_tools"] == ["read_file"]
    assert workflow._preapproved_tools == ["read_file"]
    assert "create_commit" in workflow._denied_tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_cannot_ask_from_before_approval_mode_is_ignored(workflow_config):
    """The boolean an earlier draft of the Rails bridge signed is not a contract this service reads."""
    claim = {**_DONT_ASK_CLAIM, "cannot_ask": True}

    kwargs, _ = await _run_with_promotion(
        json.dumps(claim), workflow_config, [], can_ask=False
    )

    assert kwargs["on_approval_needed"] is OnApprovalNeeded.HALT


@pytest.mark.parametrize(
    ("approval_mode", "expect_warning"),
    [(None, False), ("dont_ask", False), ("bypass", True), (True, True)],
)
def test_approval_mode_only_warns_about_a_value_it_does_not_know(
    approval_mode, expect_warning
):
    with capture_logs() as logs:
        ToolAccessPolicies.model_validate({"approval_mode": approval_mode})

    warned = any("approval_mode" in log["event"] for log in logs)
    assert warned is expect_warning


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_approval_mode_from_the_workflow_query_is_not_trusted(workflow_config):
    """The workflow query goes through the client in a client-executed session, so only the signed claim counts."""
    workflow_config["tool_access_policies"] = {
        **_DONT_ASK_CLAIM,
        "approval_mode": "dont_ask",
    }

    kwargs, workflow = await _run_with_promotion(
        None, workflow_config, [], can_ask=False
    )

    assert "create_commit" in workflow._denied_tools
    assert kwargs["on_approval_needed"] is OnApprovalNeeded.HALT


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_unparsable_claim_does_not_deny_unanswered_approvals(workflow_config):
    claim = '{"allow": 5, "approval_mode": "dont_ask"}'

    kwargs, _ = await _run_with_promotion(claim, workflow_config, [], can_ask=False)

    assert kwargs["on_approval_needed"] is OnApprovalNeeded.HALT


_UNGOVERNED_CLAIM = json.dumps({"allow": [], "ask": [], "deny": []})
# Auto mode's client pre-approvals, so without a policy every call below runs without a prompt.
_AUTO_MODE_PRIVILEGES = [
    "read_only_files",
    "read_write_files",
    "run_commands",
    "start_flows",
]


async def _approval_sources(
    claim,
    workflow_config,
    *,
    reviews=True,
    mode=contract_pb2.AGENT_MODE_AUTO,
    can_ask=True,
    gl_version="19.6.0",
):
    """Run a turn through the real ToolsRegistry and return how each call would skip approval (``None``: it asks).

    A call the registry doesn't pre-approve would go on to ask GitLab for a session approval, so it is ``None`` here.
    """
    workflow_config["agent_privileges_names"] = list(_AUTO_MODE_PRIVILEGES)
    workflow_config["pre_approved_agent_privileges_names"] = list(_AUTO_MODE_PRIVILEGES)
    real_configure = ToolsRegistry.configure
    registries = []

    async def configure(**kwargs):
        registries.append(await real_configure(**kwargs))
        return registries[-1]

    with patch.object(
        MockWorkflow, "_auto_mode_classifier_reviews", return_value=reviews
    ):
        await _run_with_promotion(
            claim,
            workflow_config,
            [],
            can_ask=can_ask,
            gl_version=gl_version,
            mode=mode,
            configure=configure,
        )

    registry = registries[0]
    names = ["read_file", "start_flow", "edit_file", "run_command"]
    toolset = registry.toolset(names)
    return {
        name: (
            await toolset.resolve_approval_source(name)
            if registry.is_preapproved(name)
            else None
        )
        for name in names
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("claim", "gl_version"),
    [
        (_UNGOVERNED_CLAIM, "19.6.0"),
        # A GitLab before the policy field sends no policy at all.
        (None, "18.6.0"),
    ],
)
async def test_ungoverned_auto_mode_sends_the_clients_write_pre_approvals_to_the_classifier(
    workflow_config, claim, gl_version
):
    sources = await _approval_sources(claim, workflow_config, gl_version=gl_version)

    assert sources == {
        "read_file": ApprovalSource.PREAPPROVED_CONFIG,
        "start_flow": ApprovalSource.PREAPPROVED_CONFIG,
        "edit_file": ApprovalSource.AUTO_MODE,
        "run_command": ApprovalSource.AUTO_MODE,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("reviews", "mode", "can_ask"),
    [
        (False, contract_pb2.AGENT_MODE_AUTO, True),
        (True, contract_pb2.AGENT_MODE_BUILD, True),
        # --dangerously-skip-permissions and headless runs can't prompt.
        (True, contract_pb2.AGENT_MODE_AUTO, False),
    ],
)
async def test_the_client_keeps_its_pre_approvals_unless_the_classifier_reviews_the_turn(
    workflow_config, reviews, mode, can_ask
):
    sources = await _approval_sources(
        _UNGOVERNED_CLAIM, workflow_config, reviews=reviews, mode=mode, can_ask=can_ask
    )

    assert set(sources.values()) == {ApprovalSource.PREAPPROVED_CONFIG}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize(
    ("claim", "run_command"),
    [
        (json.dumps(_PROMOTE_CLAIM), ApprovalSource.PREAPPROVED_CONFIG),
        # Governed with nothing to promote, such as a surface auto mode doesn't cover.
        (
            json.dumps({"allow": ["read_file"], "ask": [], "deny": []}),
            ApprovalSource.PREAPPROVED_CONFIG,
        ),
        # A claim that failed closed stays closed.
        ('{"allow": 5, "ceiling": true}', None),
    ],
)
async def test_a_policy_from_rails_wins_over_the_default(
    workflow_config, claim, run_command
):
    sources = await _approval_sources(claim, workflow_config)

    assert sources["run_command"] == run_command


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_promotion_logs_the_count_at_info_and_the_names_at_debug(workflow_config):
    with capture_logs() as logs:
        await _run_with_promotion(
            json.dumps(_PROMOTE_CLAIM), workflow_config, ["auto_mode"]
        )

    info = next(
        entry
        for entry in logs
        if entry["event"] == "Promoting default-ask tools for this auto mode turn"
    )
    debug = next(
        entry for entry in logs if entry["event"] == "Promoted default-ask tools"
    )
    assert info["log_level"] == "info"
    assert info["promoted_count"] == 2
    assert "tool_names" not in info
    assert debug["log_level"] == "debug"
    assert debug["tool_names"] == ["create_file_with_contents", "edit_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("capabilities", [[], ["auto_mode"]])
async def test_the_signed_promote_list_reaches_the_registry_in_every_mode(
    workflow_config, capabilities
):
    """A resume after an auto to build switch still checks a replayed auto_mode receipt against it."""
    kwargs, _ = await _run_with_promotion(
        json.dumps(_PROMOTE_CLAIM), workflow_config, capabilities
    )

    assert kwargs["promotable_tools"] == ["create_file_with_contents", "edit_file"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@pytest.mark.parametrize("can_ask", [True, False])
async def test_the_promotable_list_drops_ask_and_deny_like_promotion(
    workflow_config, can_ask
):
    claim = {
        "allow": ["read_file"],
        "ask": ["run_command"],
        "deny": ["create_commit"],
        "promote": ["edit_file", "run_command", "create_commit"],
    }

    kwargs, _ = await _run_with_promotion(
        json.dumps(claim), workflow_config, [], can_ask=can_ask
    )

    assert kwargs["promotable_tools"] == ["edit_file"]


@pytest.mark.parametrize(
    ("project", "namespace", "with_session", "browser_url"),
    [
        (
            {"web_url": "https://gitlab.example.test/group/project"},
            None,
            True,
            "https://gitlab.example.test/group/project",
        ),
        (
            None,
            {"web_url": "https://gitlab.example.test/groups/group"},
            False,
            "https://gitlab.example.test/groups/group",
        ),
        (None, None, False, ""),
    ],
    ids=["project", "namespace_only", "nothing_fetched"],
)
def test_container_urls_feed_the_session_link_and_user_facing_links(
    workflow, project, namespace, with_session, browser_url
):
    workflow._project = project
    workflow._namespace = namespace
    workflow._session_url = None

    def record() -> str:
        workflow._record_container_urls()
        return gitlab_web_url.get()

    assert contextvars.copy_context().run(record) == browser_url
    assert workflow._session_url == (
        f"{browser_url}{SESSION_URL_PATH}{workflow._workflow_id}"
        if with_session
        else None
    )


def test_publish_config_to_context(workflow):
    workflow._workflow_config = {
        "incremental_checkpoints_enabled": True,
        "web_search_denied_domains": ["example.com"],
    }

    def publish():
        workflow._publish_config_to_context()
        return incremental_checkpoints_enabled.get(), web_search_denied_domains.get()

    assert contextvars.copy_context().run(publish) == (True, ["example.com"])


@pytest.mark.parametrize("root", ["/git", ""])
def test_container_urls_record_the_relative_url_root(workflow, root):
    workflow._project = {"web_url": f"https://gitlab.example.test{root}/group/project"}
    workflow._namespace = None
    workflow._workflow_config = {
        **workflow._workflow_config,
        "gitlab_relative_url_root": root,
    }

    def record() -> str:
        workflow._record_container_urls()
        return gitlab_relative_url_root.get()

    assert contextvars.copy_context().run(record) == root


ABSTRACT_REFUSAL = ModelBoundaryRefusal(
    "boundary.model",
    "acme/platform/payments-api",
    12,
    "claude_haiku_5_5",
    "acme/platform/payments-api doesn't allow Claude Haiku 5.5. Choose another model, or ask whoever manages Model governance for acme/platform/payments-api to allow it.",
)


def _wrapped_abstract_refusal() -> NotifiableException:
    """A fresh notice with the refusal as its cause, so no test shares a mutable exception."""
    error = NotifiableException(GENERIC_WORKFLOW_ERROR_MESSAGE)
    error.__cause__ = ABSTRACT_REFUSAL
    return error


class _AbstractWorkflow(AbstractWorkflow):
    def _compile(self, goal, tools_registry, checkpointer):
        raise NotImplementedError

    def get_workflow_state(self, goal):
        return {"goal": goal}

    async def _handle_workflow_failure(self, error, compiled_graph, graph_config):
        pass


def _abstract_reply(notifier):
    state = notifier.send_event.await_args.kwargs["state"]
    assert state["status"] == WorkflowStatusEnum.ERROR
    (entry,) = state["ui_chat_log"]
    assert entry["message_type"] == MessageTypeEnum.AGENT
    assert entry["status"] == ToolStatus.FAILURE
    return entry["content"]


class TestAbstractWorkflowModelBoundary:
    """What the person sees when the model boundary refuses a run: the refusal's sentence, not the generic error."""

    @pytest.fixture(autouse=True)
    def prepare_container(  # pylint: disable=unused-argument
        self,
        mock_duo_workflow_service_container,
    ):
        token = current_monitoring_context.set(MonitoringContext())
        yield
        current_monitoring_context.reset(token)

    @pytest.fixture(name="workflow")
    def workflow_fixture(self, user, internal_event_client):
        workflow = _AbstractWorkflow(
            "42",
            {},
            GLReportingEventContext.from_workflow_definition("chat"),
            user,
        )
        workflow._internal_event_client = internal_event_client
        return workflow

    @pytest.mark.asyncio
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
    @patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
    async def test_a_refused_run_shows_the_sentence_and_drops_the_session(
        self,
        mock_gitlab_workflow,
        mock_user_interface,
        mock_status_updater,
        mock_fetch_workflow_and_container_data,
        workflow,
    ):
        rejection = ModelBoundaryRejectedError(ABSTRACT_REFUSAL)
        workflow.token_rejection = rejection
        notifier = AsyncMock()
        mock_user_interface.return_value = notifier
        mock_status_updater.return_value.update_workflow_status = AsyncMock()

        with pytest.raises(TraceableException):
            await workflow._compile_and_run_graph("hi")

        assert _abstract_reply(notifier) == ABSTRACT_REFUSAL.message
        (entry,) = notifier.send_event.await_args.kwargs["state"]["ui_chat_log"]
        assert entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
        mock_status_updater.return_value.update_workflow_status.assert_awaited_once_with(
            "42", WorkflowStatusEventEnum.DROP, drop_reason="api_reported"
        )
        mock_fetch_workflow_and_container_data.assert_not_called()
        mock_gitlab_workflow.assert_not_called()
        assert workflow.last_error is rejection

    @pytest.mark.asyncio
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabStatusUpdater")
    @patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
    async def test_a_refused_run_tracks_the_rule_and_no_path_or_model(
        self,
        _mock_gitlab_workflow,
        mock_user_interface,
        mock_status_updater,
        mock_fetch_workflow_and_container_data,  # pylint: disable=unused-argument
        workflow,
        internal_event_client,
    ):
        """Product analytics gets the rule only: never the level's group or project path, nor the model."""
        workflow.token_rejection = ModelBoundaryRejectedError(ABSTRACT_REFUSAL)
        mock_user_interface.return_value = AsyncMock()
        mock_status_updater.return_value.update_workflow_status = AsyncMock()

        with pytest.raises(TraceableException):
            await workflow._compile_and_run_graph("hi")

        tracked = [
            call.kwargs["additional_properties"]
            for call in internal_event_client.track_event.call_args_list
        ]
        assert tracked
        assert tracked[0].property == "boundary.model"
        for properties in tracked:
            dumped = repr(properties)
            assert "acme" not in dumped
            assert "claude_haiku_5_5" not in dumped
            assert "Claude Haiku" not in dumped

    def test_the_rejection_repr_names_the_rule_only(self):
        rejection = ModelBoundaryRejectedError(ABSTRACT_REFUSAL)

        assert repr(rejection) == "ModelBoundaryRejectedError(rule='boundary.model')"
        # The gRPC details still carry the whole refusal body.
        assert json.loads(str(rejection))["set_by"] == "acme/platform/payments-api"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_error",
        [
            pytest.param(lambda: ABSTRACT_REFUSAL, id="refusal"),
            pytest.param(_wrapped_abstract_refusal, id="wrapped-refusal"),
        ],
    )
    @patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
    @patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
    async def test_a_refusal_later_in_the_run_shows_the_sentence(
        self,
        mock_tools_registry,
        _mock_gitlab_workflow,
        mock_user_interface,
        mock_fetch_workflow_and_container_data,  # pylint: disable=unused-argument
        workflow,
        make_error,
    ):
        mock_tools_registry.side_effect = make_error()
        notifier = AsyncMock()
        mock_user_interface.return_value = notifier

        with pytest.raises(TraceableException):
            await workflow._compile_and_run_graph("hi")

        assert _abstract_reply(notifier) == ABSTRACT_REFUSAL.message

    @pytest.mark.asyncio
    @patch("duo_workflow_service.workflows.abstract_workflow.UserInterface")
    @patch("duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow")
    @patch("duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure")
    async def test_another_failure_keeps_the_generic_message(
        self,
        mock_tools_registry,
        _mock_gitlab_workflow,
        mock_user_interface,
        mock_fetch_workflow_and_container_data,  # pylint: disable=unused-argument
        workflow,
    ):
        mock_tools_registry.side_effect = RuntimeError("boom")
        notifier = AsyncMock()
        mock_user_interface.return_value = notifier

        with pytest.raises(TraceableException):
            await workflow._compile_and_run_graph("hi")

        assert _abstract_reply(notifier) == GENERIC_WORKFLOW_ERROR_MESSAGE


@pytest.mark.parametrize(
    ("additional_context", "expected"),
    [
        pytest.param(None, {}, id="none"),
        pytest.param(
            [
                AdditionalContext(
                    category="agent_platform_standard_context",
                    content=json.dumps({"service_account_name": "sr-bot"}),
                ),
                # Other envelopes can carry user text and are not tool inputs.
                AdditionalContext(category="file", content='{"a": 1}'),
                AdditionalContext(
                    category="agent_platform_trigger_context",
                    content=json.dumps({"triggering_conversation": "remove other-bot"}),
                ),
                AdditionalContext(
                    category="agent_platform_standard_context", content=None
                ),
                AdditionalContext(
                    category="agent_platform_standard_context", content="{not json"
                ),
                AdditionalContext(
                    category="agent_platform_standard_context", content="[1]"
                ),
            ],
            {"agent_platform_standard_context": {"service_account_name": "sr-bot"}},
            id="only-standard-context-json-object",
        ),
    ],
)
def test_flow_inputs_parses_only_standard_context(additional_context, expected):
    assert _flow_inputs(additional_context) == expected
