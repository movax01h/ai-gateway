# pylint: disable=file-naming-for-tests,import-outside-toplevel,no-else-raise,no-value-for-parameter,too-many-lines,unexpected-keyword-arg
import base64
import json
import re
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch
from uuid import UUID

import pytest
from dependency_injector import containers
from gitlab_cloud_connector import CloudConnectorUser, UserClaims, WrongUnitPrimitives
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command, Overwrite
from structlog.testing import capture_logs

from ai_gateway.model_metadata import TypeModelMetadata
from ai_gateway.prompts import feature_roots
from ai_gateway.prompts.config.base import PromptConfig
from ai_gateway.prompts.typing import TypeModelFactory
from contract import contract_pb2
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.catalog import (
    CatalogItems,
    WorkspaceAgent,
)
from duo_workflow_service.agents.chat_agent import ChatAgent
from duo_workflow_service.agents.prompt_adapter import BasePromptAdapter
from duo_workflow_service.agents.tools_executor import SKIPPED_TOOL_CALL_TEMPLATE
from duo_workflow_service.checkpointer.gitlab_workflow import WorkflowStatusEventEnum
from duo_workflow_service.checkpointer.gitlab_workflow_utils import compress_checkpoint
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.components.tools_registry import (
    ToolSelector,
    ToolsRegistry,
)
from duo_workflow_service.entities import (
    MessageTypeEnum,
    ToolStatus,
    WorkflowStatusEnum,
)
from duo_workflow_service.entities.attachments import AttachmentsNotAllowedError
from duo_workflow_service.entities.state import (
    ApprovalStateRejection,
    ChatWorkflowState,
    UiChatLog,
    tool_calls_to_run,
)
from duo_workflow_service.errors.typing import (
    NotifiableException,
    ToolApprovalUnavailableError,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.model_routing import RoutingOutcome
from duo_workflow_service.policies.tool_call_policy import ALLOW, ToolCallVerdict
from duo_workflow_service.tools.toolset import Toolset
from duo_workflow_service.workflows.abstract_workflow import (
    ToolAccessPolicies,
    TraceableException,
)
from duo_workflow_service.workflows.chat.commands import (
    CHAT_COMMAND_CATEGORY,
    ForcedToolCall,
    forced_tool_call_message_id,
)
from duo_workflow_service.workflows.chat.workflow import (
    CHAT_FLOW_TOOLS,
    CHAT_GITLAB_MUTATION_TOOLS,
    CHAT_MUTATION_TOOLS,
    CHAT_READ_ONLY_TOOLS,
    CHAT_SESSION_CONTEXT_TOOLS,
    CHAT_UTILITY_TOOLS,
    MODEL_BOUNDARY_NOTE_SUB_TYPE,
    NATIVE_TOOLS_REPLACED_BY_MCP_SERVER_TOOLS,
    RUN_COMMAND_TOOLS,
    TOOL_CALL_LIMIT_REACHED_REPLY,
    TOOL_CALL_WRAP_UP_NOTICE,
    Routes,
    Workflow,
    _resolve_additional_context_vars,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.context import client_capabilities, gitlab_version
from lib.context.approval_sources import (
    approval_sources,
    get_approval_policy_ref,
    get_approval_source,
    init_approval_sources,
    record_approval_source,
)
from lib.context.model import model_boundary_note_ctx
from lib.events import GLReportingEventContext
from lib.feature_flags import (
    FeatureFlag,
    current_feature_flag_context,
    is_feature_enabled,
)
from lib.internal_events import InternalEventAdditionalProperties
from lib.mcp_server_tools.context import set_enabled_mcp_server_tools

# Stands in for "this session already has state to continue from".
# Without a checkpoint the graph is started fresh instead of being handed a Command.
EXISTING_CHECKPOINT = {"threadTs": "1970-01-01T00:00:00.000000+00:00"}


@pytest.fixture(name="flow_type")
def flow_type_fixture() -> GLReportingEventContext:
    return GLReportingEventContext.from_workflow_definition("chat")


@pytest.fixture(name="prompt")
def prompt_fixture(
    model_factory: TypeModelFactory,
    prompt_config: PromptConfig,
    model_metadata: TypeModelMetadata | None,
    workflow_id: str,
    flow_type: GLReportingEventContext,
):
    return ChatAgent(
        model_factory=model_factory,
        config=prompt_config,
        model_metadata=model_metadata,
        workflow_id=workflow_id,
        workflow_type=flow_type,
        system_template_override=None,
    )  # type: ignore[call-arg] # the args are modified in `Prompt.__init__`


@pytest.fixture(name="mock_prompt_adapter")
def mock_prompt_adapter_fixture():
    adapter = Mock(spec=BasePromptAdapter)

    async def mock_get_response(_input, **_kwargs):
        return AIMessage(content="Hello there!", id="mock-ai-msg-id")

    adapter.get_response = mock_get_response

    mock_model = Mock()
    mock_model._is_auto_approved_by_agentic_mock_model = (
        True  # This prevents approval checks
    )
    adapter.get_model.return_value = mock_model

    return adapter


@pytest.fixture(name="mock_chat_agent")
def mock_chat_agent_fixture(mock_prompt_adapter, mock_tools_registry):
    from duo_workflow_service.conversation.history_optimizer.pipeline import (
        HistoryOptimizerPipeline,
    )

    mock_toolset = Mock(spec=Toolset)
    mock_toolset.validate_tool_call.return_value = None
    mock_toolset.tool_call_policy_verdict = AsyncMock(return_value=ALLOW)
    agent = ChatAgent(
        name="test_prompt",
        prompt_adapter=mock_prompt_adapter,
        tools_registry=mock_tools_registry,
        system_template_override=None,
        toolset=mock_toolset,
        optimizer_pipeline=HistoryOptimizerPipeline([]),
    )
    return agent


@pytest.fixture(name="config_values")
def config_values_fixture():
    yield {"mock_model_responses": True}


@pytest.fixture(name="user")
def user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_chat", "duo_agent_platform"],
            issuer="gitlab-duo-workflow-service",
        ),
    )


@pytest.fixture(name="workflow_with_project")
def workflow_with_project_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container: containers.Container,
    mock_chat_agent: ChatAgent,
    user: CloudConnectorUser,
    mock_tools_registry: Mock,
    workflow_id: str,
    flow_type: GLReportingEventContext,
    system_template_override: str,
):
    workflow = Workflow(
        workflow_id=workflow_id,
        workflow_metadata={},
        workflow_type=flow_type,
        mcp_tools=[contract_pb2.McpTool(name="extra_tool", description="Extra tool")],
        user=user,
        system_template_override=system_template_override,
    )
    additional_context = [
        AdditionalContext(
            category="file",
            id="test-file-id",
            content="test content",
            metadata={"path": "/test/file.py"},
        )
    ]
    workflow._project = {
        "id": 123,
        "name": "test-project",
        "http_url_to_repo": "https://example.com",
        "web_url": "https://example.com/test-project",
        "description": "A test project",
        "languages": [{"name": "Python", "share": 1.0}],
        "default_branch": "main",
        "exclusion_rules": None,
    }
    workflow._namespace = None
    workflow._additional_context = additional_context
    workflow._http_client = MagicMock()
    mock_chat_agent.tools_registry = mock_tools_registry
    workflow._agent = mock_chat_agent
    return workflow


@pytest.fixture(name="workflow_with_approval")
def workflow_with_approval_fixture(workflow_with_project):
    workflow = workflow_with_project
    workflow._approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved()
    )

    return workflow


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.uuid4")
async def test_workflow_initialization(mock_uuid, workflow_with_project):
    mock_uuid.return_value = UUID("12345678-1234-5678-1234-567812345678")

    initial_state = workflow_with_project.get_workflow_state("Test chat goal")

    assert initial_state["status"] == WorkflowStatusEnum.NOT_STARTED
    assert initial_state["plan"] == {"steps": [], "reset": True}
    assert len(initial_state["ui_chat_log"]) == 1
    assert initial_state["ui_chat_log"][0]["message_type"] == MessageTypeEnum.USER
    assert "Test chat goal" in initial_state["ui_chat_log"][0]["content"]
    assert initial_state["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
    assert (
        initial_state["ui_chat_log"][0]["message_id"]
        == "user-12345678-1234-5678-1234-567812345678"
    )
    assert len(initial_state["ui_chat_log"][0]["additional_context"]) == 1
    assert initial_state["ui_chat_log"][0]["additional_context"][0].category == "file"
    assert initial_state["project"]["name"] == "test-project"
    assert initial_state["denied_tools"] == []


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.uuid4")
async def test_workflow_initialization_with_additional_context(
    mock_uuid, workflow_with_project
):
    mock_uuid.return_value = UUID("12345678-1234-5678-1234-567812345678")

    additional_context = [
        AdditionalContext(
            category="file",
            id="file1",
            content="file content 1",
            metadata={"path": "/path/to/file1"},
        ),
        AdditionalContext(
            category="issue",
            id="issue123",
            content="issue description",
            metadata={"title": "Bug report", "state": "open"},
        ),
        AdditionalContext(
            category="terminal",
            content="command output",
            metadata={"command": "ls -la"},
        ),
    ]
    workflow_with_project._additional_context = additional_context

    initial_state = workflow_with_project.get_workflow_state("Test chat goal")

    assert initial_state["status"] == WorkflowStatusEnum.NOT_STARTED
    assert (
        initial_state["ui_chat_log"][0]["message_id"]
        == "user-12345678-1234-5678-1234-567812345678"
    )
    assert initial_state["ui_chat_log"][0]["additional_context"] == additional_context
    assert len(initial_state["ui_chat_log"][0]["additional_context"]) == 3
    assert initial_state["ui_chat_log"][0]["additional_context"][0].category == "file"
    assert initial_state["ui_chat_log"][0]["additional_context"][1].category == "issue"
    assert (
        initial_state["ui_chat_log"][0]["additional_context"][2].category == "terminal"
    )
    assert (
        initial_state["conversation_history"]["test_prompt"][0].additional_kwargs[
            "additional_context"
        ]
        == additional_context
    )


@pytest.mark.asyncio
async def test_execute_agent(workflow_with_project):
    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": []},
        ui_chat_log=[],
        last_human_input=None,
    )

    result = await workflow_with_project._agent.run(state)

    assert result["status"] == WorkflowStatusEnum.INPUT_REQUIRED
    assert len(result["ui_chat_log"]) == 1
    assert result["ui_chat_log"][0]["content"] == "Hello there!"
    assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
    assert result["ui_chat_log"][0]["message_id"] == "mock-ai-msg-id"


class TestExecuteAgentWithTools:
    @pytest.fixture(name="model_response")
    def model_response_fixture(self):
        return [ToolMessage(content="tool calling", tool_call_id="random_id")]

    @pytest.fixture(name="model_disable_streaming")
    def model_disable_streaming_fixture(self):
        return "tool_calling"

    @pytest.fixture(name="mock_prompt_adapter")
    def mock_prompt_adapter_fixture(self):
        adapter = Mock(spec=BasePromptAdapter)

        async def mock_get_response(_input, **_kwargs):
            return AIMessage(content="tool calling", id="mock-tool-calling-id")

        adapter.get_response = mock_get_response

        mock_model = Mock()
        mock_model._is_auto_approved_by_agentic_mock_model = True
        adapter.get_model.return_value = mock_model

        return adapter

    @pytest.mark.asyncio
    async def test_execute_agent_with_tools(self, workflow_with_project):
        state = ChatWorkflowState(
            plan={"steps": []},
            status=WorkflowStatusEnum.EXECUTION,
            conversation_history={"test_prompt": [HumanMessage(content="hi")]},
            ui_chat_log=[],
            last_human_input=None,
        )

        result = await workflow_with_project._agent.run(state)

        assert result["status"] == WorkflowStatusEnum.INPUT_REQUIRED
        assert len(result["ui_chat_log"]) == 1
        assert result["ui_chat_log"][0]["content"] == "tool calling"
        assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
        assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
        assert result["ui_chat_log"][0]["message_id"] == "mock-tool-calling-id"


@pytest.mark.parametrize(
    "message_content, expected_result",
    [
        (
            "Just text without tool calls",
            Routes.STOP,
        ),
        (
            [{"type": "text", "text": "Just text without tool calls"}],
            Routes.STOP,
        ),
    ],
    ids=[
        "Test with simple string content",
        "Test with list content but no tool_use",
    ],
)
def test_are_tools_called_with_various_content(
    workflow_with_project, message_content, expected_result
):
    workflow = workflow_with_project

    state: ChatWorkflowState = {
        "conversation_history": {"test_prompt": [AIMessage(content=message_content)]},
        "plan": {"steps": []},
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "last_human_input": None,
        "goal": "test goal",
        "project": None,
        "namespace": None,
        "approval": None,
        "preapproved_tools": None,
        "denied_tools": None,
    }
    assert workflow._are_tools_called(state) == expected_result

    # Test cancelled state
    state["status"] = WorkflowStatusEnum.CANCELLED
    assert workflow._are_tools_called(state) == Routes.STOP

    # Test error state
    state["status"] = WorkflowStatusEnum.ERROR
    assert workflow._are_tools_called(state) == Routes.STOP


def test_are_tools_called_with_tool_use(workflow_with_project):
    workflow = workflow_with_project

    tool_message = AIMessage(content="Using tools")
    tool_message.tool_calls = [
        {
            "id": "toolu_random_id",
            "args": {"project_id": 3, "sort": "desc", "order_by": "created_at"},
            "name": "list_issues",
        }
    ]

    state: ChatWorkflowState = {
        "conversation_history": {"test_prompt": [tool_message]},
        "plan": {"steps": []},
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "last_human_input": None,
        "goal": "test goal",
        "project": None,
        "namespace": None,
        "approval": None,
        "preapproved_tools": None,
        "denied_tools": None,
    }
    assert workflow._are_tools_called(state) == Routes.TOOL_USE


@pytest.mark.asyncio
@pytest.mark.usefixtures(
    "mock_tools_registry_cls",
    "mock_git_lab_workflow_instance",
    "mock_fetch_workflow_and_container_data",
)
async def test_workflow_run(
    mock_checkpoint_notifier,
    mock_tools_registry,
    workflow_with_project,
):
    mock_user_interface_instance = mock_checkpoint_notifier.return_value
    state = {"status": "Not Started", "ui_chat_log": []}

    class AsyncIterator:
        def __init__(self):
            self.call_count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.call_count += 1
            if self.call_count > 1:
                raise StopAsyncIteration
            else:
                return ("values", state)

    with patch(
        "duo_workflow_service.workflows.chat.workflow.StateGraph"
    ) as mock_graph_cls:
        compiled_graph = MagicMock()
        compiled_graph.astream.return_value = AsyncIterator()
        mock_graph = mock_graph_cls.return_value
        mock_graph.compile.return_value = compiled_graph

        workflow = workflow_with_project

        # Mock create_agent to avoid loading actual prompts
        mock_agent = MagicMock()
        with patch(
            "duo_workflow_service.workflows.chat.workflow.create_agent",
            return_value=mock_agent,
        ) as mock_create_agent:
            await workflow.run("Test chat goal")

            assert workflow.is_done

            mock_create_agent.assert_called_once_with(
                user=workflow._user,
                tools_registry=mock_tools_registry,
                internal_event_category="duo_workflow_service.workflows.chat.workflow",
                tools=ANY,  # Tool handling tested below
                prompt_registry=workflow._prompt_registry,
                workflow_id=workflow._workflow_id,
                workflow_type=workflow._workflow_type,
                system_template_override=workflow.system_template_override,
                memory_block=None,
                agent_name_override=None,  # Default workflow has no override
                compaction=ANY,
                web_search_enabled=False,
                web_search_allowed_for_group=False,
                tracker=workflow._tracker,
                # The conftest allow_agent_to_request_user fixture pins the
                # fetched config to False, so the literal proves the config
                # value reaches create_agent rather than a hardcoded default.
                allow_agent_to_request_user=False,
            )

            # The workflow's own tracker must be bound to this workflow's identity
            assert workflow._tracker._flow_id == workflow._workflow_id
            assert workflow._tracker._flow_type == workflow._workflow_type
            assert (
                workflow._tracker._internal_event_client
                is workflow._internal_event_client
            )

            mock_user_interface_instance.send_event.assert_called_with(
                type="values", state=state, stream=True, allow_defer=True
            )
            assert mock_user_interface_instance.send_event.call_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures(
    "mock_duo_workflow_service_container",
    "mock_tools_registry_cls",
    "mock_git_lab_workflow_instance",
    "mock_fetch_workflow_and_container_data",
)
async def test_workflow_run_with_agent_name_override(
    mock_checkpoint_notifier,  # pylint: disable=unused-argument  # patch-injected dependency
    mock_tools_registry,  # pylint: disable=unused-argument  # patch-injected dependency
    user,
    workflow_id,
    workflow_type,  # pylint: disable=unused-argument  # parametrize value
    flow_type,
):
    """Test that agent_name_override is passed to create_agent for chat-partial flows."""
    state = {"status": "Not Started", "ui_chat_log": []}

    class AsyncIterator:
        def __init__(self):
            self.call_count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.call_count += 1
            if self.call_count > 1:
                raise StopAsyncIteration
            else:
                return ("values", state)

    # Create workflow with agent_name_override (simulating chat-partial flow)
    workflow = Workflow(
        workflow_id=workflow_id,
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        agent_name_override="348/0",  # Duo Planner agent name
    )
    workflow._project = {"id": 123, "name": "test-project"}
    workflow._namespace = None

    with patch(
        "duo_workflow_service.workflows.chat.workflow.StateGraph"
    ) as mock_graph_cls:
        compiled_graph = MagicMock()
        compiled_graph.astream.return_value = AsyncIterator()
        mock_graph = mock_graph_cls.return_value
        mock_graph.compile.return_value = compiled_graph

        mock_agent = MagicMock()
        with patch(
            "duo_workflow_service.workflows.chat.workflow.create_agent",
            return_value=mock_agent,
        ) as mock_create_agent:
            await workflow.run("Test chat goal")

            assert workflow.is_done

            # Verify agent_name_override is passed through
            mock_create_agent.assert_called_once_with(
                user=workflow._user,
                tools_registry=ANY,
                internal_event_category="duo_workflow_service.workflows.chat.workflow",
                tools=ANY,
                prompt_registry=workflow._prompt_registry,
                workflow_id=workflow._workflow_id,
                workflow_type=workflow._workflow_type,
                system_template_override=None,
                memory_block=None,
                agent_name_override="348/0",  # Should pass the override
                compaction=ANY,
                web_search_enabled=False,
                web_search_allowed_for_group=False,
                tracker=workflow._tracker,
                # False comes from the conftest allow_agent_to_request_user fixture.
                allow_agent_to_request_user=False,
            )


class TestUnauthorizedChatExecution:
    @pytest.fixture(name="user")
    def user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["unknown_scope"],
                issuer="gitlab-duo-workflow-service",
            ),
        )

    def test_workflow_run(
        self,
        workflow_with_project,
    ):
        with pytest.raises(WrongUnitPrimitives):
            workflow_with_project._compile("Test goal", MagicMock(), MagicMock())


@pytest.mark.parametrize(
    ("feature_flags", "workflow_config", "expected_tools"),
    [
        (
            [],
            {},
            CHAT_READ_ONLY_TOOLS
            + CHAT_MUTATION_TOOLS
            + RUN_COMMAND_TOOLS
            + CHAT_GITLAB_MUTATION_TOOLS
            + CHAT_FLOW_TOOLS
            + CHAT_SESSION_CONTEXT_TOOLS,
        ),
        (
            ["duo_chat_clarification_question_tool"],
            {},
            CHAT_READ_ONLY_TOOLS
            + CHAT_MUTATION_TOOLS
            + RUN_COMMAND_TOOLS
            + CHAT_GITLAB_MUTATION_TOOLS
            + CHAT_FLOW_TOOLS
            + CHAT_UTILITY_TOOLS
            + CHAT_SESSION_CONTEXT_TOOLS,
        ),
    ],
    ids=[
        "without_clarification_question_tool_feature_flag",
        "with_clarification_question_tool_feature_flag",
    ],
)
@patch("duo_workflow_service.components.tools_registry.ToolsRegistry.toolset")
def test_tools_registry_interaction(
    mock_toolset,
    feature_flags,
    workflow_config,
    expected_tools,
    workflow_with_project,
    mock_checkpointer,
):
    current_feature_flag_context.set(set(feature_flags))

    mock_toolset.return_value = [Mock(name=f"mock_{tool}") for tool in expected_tools]

    workflow = workflow_with_project
    workflow._workflow_config = workflow_config
    tools_registry = MagicMock(spec=ToolsRegistry)
    tools_registry.mcp_tool_names.return_value = []

    workflow._compile("Test goal", tools_registry, mock_checkpointer)

    assert tools_registry.toolset.called

    args, _ = tools_registry.toolset.call_args
    tools_passed_to_get_batch = args[0]

    for tool in expected_tools:
        assert tool in tools_passed_to_get_batch


@pytest.mark.parametrize(
    "config_overrides",
    [
        {},
        {"features": {"foundational_flows": {"enabled": True, "enabled_flows": None}}},
        {"features": {"foundational_flows": {"enabled": False, "enabled_flows": None}}},
        {
            "features": {
                "foundational_flows": {
                    "enabled": True,
                    "enabled_flows": ["code_review/v1"],
                }
            }
        },
        {"features": {"foundational_flows": {"enabled": True, "enabled_flows": []}}},
        {
            "features": {
                "foundational_flows": {
                    "enabled": True,
                    "enabled_flows": ["unsupported/v1"],
                }
            }
        },
    ],
    ids=[
        "defaults_to_available",
        "foundational_flows_enabled",
        "foundational_flows_disabled",
        "some_flows_enabled",
        "no_flows_enabled",
        "only_unsupported_flows_enabled",
    ],
)
def test_start_flow_tool_offered_whatever_the_foundational_flow_config(
    config_overrides, workflow_with_project
):
    """Custom AI Catalog flows are enabled per project, not by these settings.

    The tool's own schema narrows to the enabled members, so offering it here costs nothing when no foundational flow is
    available.
    """
    workflow = workflow_with_project
    workflow._workflow_config = {**workflow._workflow_config, **config_overrides}

    assert "start_flow" in workflow._get_tools()


@pytest.mark.parametrize(
    "generic_gitlab_tools_enabled", [True, False], ids=["generic_tools", "simple_tools"]
)
def test_web_search_requested_under_either_tool_set(
    generic_gitlab_tools_enabled, workflow_with_project
):
    """Chat always asks for web_search; the registry offers it only when the session may search."""
    if generic_gitlab_tools_enabled:
        current_feature_flag_context.set({"use_generic_gitlab_api_tools"})

    assert "web_search" in workflow_with_project._get_tools()


def _gitlab_checkpoint_with_history(
    conversation_history: dict,
    requested_ids: list | None = None,
    skip_sources: dict | None = None,
    policy_denials: dict | None = None,
) -> dict:
    """Build a GitLabCheckpoint dict in the real production shape.

    Mirrors what the GraphQL API caches in ``WorkflowConfig["latest_checkpoint"]``:
    the checkpoint payload is compressed/encoded (19.0+ ``compressedCheckpoint``),
    not a plain ``channel_values`` dict reachable by attribute. Using the real
    serializer means the test exercises the actual decode path in
    ``_record_approved_tool_sources`` and would catch a dict-vs-attribute or
    decode regression.

    ``requested_ids`` populates the persisted ``tool_call_approval_requested``
    channel so the mixed-batch scoping can be exercised; omit it to mimic an
    older checkpoint that predates the field. ``skip_sources`` populates
    ``tool_call_skip_sources`` the same way.
    """
    channel_values: dict = {"conversation_history": conversation_history}
    if requested_ids is not None:
        channel_values["tool_call_approval_requested"] = requested_ids
    if skip_sources is not None:
        channel_values["tool_call_skip_sources"] = skip_sources
    if policy_denials is not None:
        channel_values["tool_call_policy_denials"] = policy_denials
    inner = {"channel_values": channel_values}
    return {"compressedCheckpoint": compress_checkpoint(inner)}  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_ids", [["c2"], None], ids=["mixed_batch", "old_checkpoint"]
)
async def test_record_approved_tool_sources_refuses_the_calls_a_policy_denied(
    workflow_with_project, requested_ids
):
    workflow = workflow_with_project
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"
    workflow._approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.APPROVAL_SOURCE_USER_EXPLICIT,
        )
    )
    pending = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_command", "args": {"command": "npm publish"}},
            {"id": "c2", "name": "read_file", "args": {"path": "/a"}},
        ],
    )
    checkpoint_tuple = _gitlab_checkpoint_with_history(
        {"test_prompt": [pending]},
        requested_ids=requested_ids,
        policy_denials={"c1": "Publishing is blocked"},
    )

    init_approval_sources()
    try:
        with patch(
            "duo_workflow_service.workflows.chat.workflow.record_tool_call_policy_verdict"
        ) as record_verdict:
            workflow._record_approved_tool_sources(checkpoint_tuple)

        assert get_approval_source("c1") is None
        assert get_approval_source("c2") == "user_explicit"
    finally:
        approval_sources.set(None)

    record_verdict.assert_called_once_with(
        "c1", "run_command", ToolCallVerdict("deny", "Publishing is blocked")
    )


@pytest.mark.asyncio
# A requested list naming no call on the message is forged or corrupt, so it is
# treated like a checkpoint predating the field and nothing is replayed.
@pytest.mark.parametrize("requested_ids", [None, [], ["not-on-the-message"]])
async def test_record_approved_tool_sources_defaults_to_user_explicit(
    workflow_with_approval, requested_ids
):
    """On approval resume, the pending tool calls are attributed user_explicit (no client-sent source) so their
    ToolInvokedEvent stays attributed."""
    workflow = workflow_with_approval
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"

    pending = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_command", "args": {"command": "ls"}},
            {"id": "c2", "name": "read_file", "args": {"path": "/a"}},
        ],
    )
    checkpoint_tuple = _gitlab_checkpoint_with_history(
        {"test_prompt": [pending]},
        requested_ids=requested_ids,
        skip_sources={"c1": "auto_mode"},
    )

    init_approval_sources()
    try:
        workflow._record_approved_tool_sources(checkpoint_tuple)
        assert get_approval_source("c1") == "user_explicit"
        assert get_approval_source("c2") == "user_explicit"
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
async def test_record_approved_tool_sources_uses_client_source(workflow_with_project):
    """A client-sent approval source (e.g. pretooluse_hook) overrides the default."""
    workflow = workflow_with_project
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"
    workflow._approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.APPROVAL_SOURCE_PRETOOLUSE_HOOK,
            policy_ref=contract_pb2.Approval.PolicyRef(origin="policy"),
        )
    )

    pending = AIMessage(
        content="",
        tool_calls=[{"id": "c1", "name": "run_command", "args": {"command": "ls"}}],
    )
    checkpoint_tuple = _gitlab_checkpoint_with_history({"test_prompt": [pending]})

    init_approval_sources()
    try:
        workflow._record_approved_tool_sources(checkpoint_tuple)
        assert get_approval_source("c1") == "pretooluse_hook"
        assert get_approval_policy_ref("c1") == {"origin": "policy"}
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
async def test_record_approved_tool_sources_scopes_to_requested_calls(
    workflow_with_project,
):
    """In a mixed batch, only the calls that required a fresh decision get the client's approval source.

    A pre-approved / session-reused call in the same AIMessage must keep its source, not be relabeled, *given* its
    prior attribution is still present in the registry when this runs. In production it usually isn't (see
    test_record_approved_tool_sources_loses_preapproved_attribution_across_real_resume): this test only exercises
    the scoping mechanism's intent, using the same registry instance to stand in for the pre-interrupt one.
    """
    workflow = workflow_with_project
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"
    workflow._approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.APPROVAL_SOURCE_USER_EXPLICIT,
        )
    )

    pending = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_command", "args": {"command": "ls"}},
            {"id": "c2", "name": "read_file", "args": {"path": "/a"}},
        ],
    )
    # Only c2 required a fresh decision; c1 was pre-approved.
    checkpoint_tuple = _gitlab_checkpoint_with_history(
        {"test_prompt": [pending]}, requested_ids=["c2"]
    )

    init_approval_sources()
    try:
        # Simulate the agent's prior attribution of the pre-approved skip.
        record_approval_source("c1", "preapproved_config")

        workflow._record_approved_tool_sources(checkpoint_tuple)

        assert get_approval_source("c1") == "preapproved_config"
        assert get_approval_source("c2") == "user_explicit"
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skip_sources", "expected_c1", "expected_c3", "promotable", "preapproved_tools"),
    [
        # A promoted call keeps auto_mode, and a reused session approval keeps
        # session_approval, whatever mode the resume request is in (a person's
        # "approve and enter auto mode" must not relabel the latter auto_mode).
        (
            {"c1": "auto_mode", "c3": "session_approval"},
            "auto_mode",
            "session_approval",
            ["run_command"],
            [],
        ),
        # The checkpoint is writable by the session owner, so a replayed source must
        # be one this request backs.
        ({"c1": "auto_mode"}, None, None, [], ["run_command"]),
        # Backed by chat's own pre-approved list.
        (
            {"c1": "preapproved_config"},
            "preapproved_config",
            None,
            [],
            ["run_command"],
        ),
        # Only server-produced skip sources are replayed.
        (
            {"c1": "user_explicit", "c3": 5},
            None,
            None,
            ["run_command"],
            ["run_command"],
        ),
        # A checkpoint predating the field: nothing replayed, nothing guessed.
        (None, None, None, ["run_command"], ["run_command"]),
    ],
    ids=[
        "auto_and_session",
        "auto_not_promotable",
        "preapproved",
        "invalid",
        "old_checkpoint",
    ],
)
async def test_record_approved_tool_sources_replays_persisted_skip_sources_across_real_resume(
    workflow_with_project,
    skip_sources,
    expected_c1,
    expected_c3,
    promotable,
    preapproved_tools,
):
    """A call that skipped approval before the interrupt keeps the source recorded when the skip was decided, replayed
    from the checkpoint rather than re-derived from the resume request (whose mode can differ)."""
    workflow = workflow_with_project
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"
    workflow._agent.toolset = Toolset(
        pre_approved=set(), all_tools={}, promotable=set(promotable)
    )
    workflow._preapproved_tools = preapproved_tools
    workflow._approval = contract_pb2.Approval(
        approval=contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.APPROVAL_SOURCE_USER_EXPLICIT,
        )
    )

    pending = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_command", "args": {"command": "ls"}},
            {"id": "c2", "name": "read_file", "args": {"path": "/a"}},
            {"id": "c3", "name": "edit_file", "args": {"path": "/a"}},
        ],
    )
    # Only c2 required a fresh decision.
    checkpoint_tuple = _gitlab_checkpoint_with_history(
        {"test_prompt": [pending]}, requested_ids=["c2"], skip_sources=skip_sources
    )

    init_approval_sources()
    try:
        workflow._record_approved_tool_sources(checkpoint_tuple)

        assert get_approval_source("c1") == expected_c1
        assert get_approval_source("c2") == "user_explicit"
        assert get_approval_source("c3") == expected_c3
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
async def test_record_approved_tool_sources_noops_without_checkpoint_or_approval(
    workflow_with_approval, workflow_with_project
):
    """The attribution is a no-op (records nothing) when there is no checkpoint to read the pending calls from, or no
    approval to attribute them to."""
    workflow_with_approval._agent = Mock()
    workflow_with_approval._agent.name = "test_prompt"

    init_approval_sources()
    try:
        # No checkpoint tuple: nothing to read.
        workflow_with_approval._record_approved_tool_sources(None)
        # A non-mapping checkpoint (not the expected GitLabCheckpoint dict) is
        # also a safe no-op rather than an error.
        workflow_with_approval._record_approved_tool_sources("not-a-dict")
        # No approval on the workflow: nothing to attribute (returns before any
        # checkpoint decode).
        workflow_with_project._approval = None
        workflow_with_project._record_approved_tool_sources({"checkpoint": "{}"})
        assert get_approval_source("c1") is None
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
async def test_record_approved_tool_sources_noops_when_last_message_not_ai(
    workflow_with_approval,
):
    """When the last checkpointed message is not an AIMessage (so it holds no pending tool calls), attribution records
    nothing."""
    workflow = workflow_with_approval
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"

    checkpoint_tuple = _gitlab_checkpoint_with_history(
        {"test_prompt": [HumanMessage(content="not an AI message")]}
    )

    init_approval_sources()
    try:
        workflow._record_approved_tool_sources(checkpoint_tuple)
        assert get_approval_source("c1") is None
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
async def test_record_approved_tool_sources_swallows_corrupt_payload(
    workflow_with_approval,
):
    """A corrupt compressedCheckpoint (zlib.error on decompress) must not escape:

    attribution is best-effort and cannot disturb the already-decided approval flow, so the broad guard swallows it and
    records nothing.
    """
    workflow = workflow_with_approval
    workflow._agent = Mock()
    workflow._agent.name = "test_prompt"

    # Not valid zlib-compressed data, so uncompress_checkpoint -> zlib.decompress
    # raises zlib.error, which is neither KeyError/ValueError/TypeError.
    checkpoint_tuple = {"compressedCheckpoint": "not-valid-zlib-data"}

    init_approval_sources()
    try:
        # Must not raise despite the zlib.error inside decode.
        workflow._record_approved_tool_sources(checkpoint_tuple)
        assert get_approval_source("c1") is None
    finally:
        approval_sources.set(None)


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.uuid4")
async def test_get_graph_input_start(mock_uuid, workflow_with_project):
    mock_uuid.return_value = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")

    result = await workflow_with_project.get_graph_input(
        "Test goal", WorkflowStatusEventEnum.START, None
    )

    assert result["status"] == WorkflowStatusEnum.NOT_STARTED
    assert result["goal"] == "Test goal"
    assert result["conversation_history"]["test_prompt"][0].content == "Test goal"
    assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.USER
    assert "Test goal" in result["ui_chat_log"][0]["content"]
    assert (
        result["ui_chat_log"][0]["message_id"]
        == "user-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    )
    assert len(result["ui_chat_log"][0]["additional_context"]) == 1
    assert result["ui_chat_log"][0]["additional_context"][0].category == "file"
    assert result["denied_tools"] == []


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.uuid4")
async def test_get_graph_input_resume_with_goal(mock_uuid, workflow_with_project):
    """Test RESUME adds HumanMessage and ui_chat_log when goal is provided."""
    mock_uuid.return_value = UUID("11111111-2222-3333-4444-555555555555")

    result = await workflow_with_project.get_graph_input(
        "New input", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert (
        result.update["conversation_history"]["test_prompt"][0].content == "New input"
    )
    assert (
        result.update["conversation_history"]["test_prompt"][0].additional_kwargs[
            "additional_context"
        ]
        == workflow_with_project._additional_context
    )
    assert result.update["ui_chat_log"][-1]["message_type"] == MessageTypeEnum.USER
    assert result.update["ui_chat_log"][-1]["content"] == "New input"
    assert (
        result.update["ui_chat_log"][-1]["message_id"]
        == "user-11111111-2222-3333-4444-555555555555"
    )
    assert len(result.update["ui_chat_log"][-1]["additional_context"]) == 1
    assert result.update["ui_chat_log"][-1]["additional_context"][0].category == "file"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resume_checkpoint_ts", "checkpoint_tuple", "expected_parent_ts"),
    [
        (None, EXISTING_CHECKPOINT, EXISTING_CHECKPOINT["threadTs"]),
        ("pinned-checkpoint-ts", EXISTING_CHECKPOINT, "pinned-checkpoint-ts"),
        (None, {"metadata": "{}"}, None),
    ],
    ids=[
        "Forks from the tip of the session",
        "Retry forks from the pinned checkpoint, not the tip",
        "Unset when the instance returned no threadTs",
    ],
)
async def test_get_graph_input_stamps_parent_ts(
    workflow_with_project, resume_checkpoint_ts, checkpoint_tuple, expected_parent_ts
):
    workflow_with_project._resume_checkpoint_ts = resume_checkpoint_ts

    result = await workflow_with_project.get_graph_input(
        "New input", WorkflowStatusEventEnum.RESUME, checkpoint_tuple
    )

    assert result.update["ui_chat_log"][-1]["parent_ts"] == expected_parent_ts


@pytest.mark.asyncio
async def test_get_graph_input_start_has_no_parent_ts(workflow_with_project):
    """A session's first message forks from nothing, so there is no checkpoint to retry from."""
    result = await workflow_with_project.get_graph_input(
        "Test goal", WorkflowStatusEventEnum.START, None
    )

    assert result["ui_chat_log"][0].get("parent_ts") is None


@pytest.mark.asyncio
async def test_get_graph_input_retry_with_empty_goal(workflow_with_project):
    """Test RETRY with empty goal (connection retry) does not add HumanMessage."""
    result = await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RETRY, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert "conversation_history" not in result.update
    assert "ui_chat_log" not in result.update


@pytest.mark.asyncio
async def test_get_graph_input_retry_with_goal_adds_human_message(
    workflow_with_project,
):
    """Test RETRY with non-empty goal (user message after cancel) adds HumanMessage."""
    result = await workflow_with_project.get_graph_input(
        "New input", WorkflowStatusEventEnum.RETRY, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert "conversation_history" in result.update
    assert "ui_chat_log" in result.update


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_event",
    [
        WorkflowStatusEventEnum.RETRY,
        WorkflowStatusEventEnum.RESUME,
    ],
)
async def test_get_graph_input_without_checkpoint_starts_fresh(
    workflow_with_project, status_event
):
    """A session with no checkpoint has no state for LangGraph to apply a Command to.

    This is what Rails reports as `stalled`, and it covers a reconnect that lands before the first checkpoint was
    written. Start the graph fresh rather than returning a Command that cannot be serialised.
    """
    result = await workflow_with_project.get_graph_input(
        "New input", status_event, None
    )

    assert result["status"] == WorkflowStatusEnum.NOT_STARTED
    assert result["goal"] == "New input"


@pytest.mark.asyncio
async def test_get_graph_input_retry_always_goes_to_agent(workflow_with_project):
    """Test RETRY always routes to agent regardless of checkpoint content.

    The agent handles pending tool_calls by inserting synthetic ToolMessages.
    """
    checkpoint_with_tool_calls = {
        "checkpoint": json.dumps(
            {
                "channel_values": {
                    "conversation_history": {
                        "test_prompt": [
                            {
                                "type": "AIMessage",
                                "content": "",
                                "tool_calls": [
                                    {"id": "call_1", "name": "some_tool", "args": {}}
                                ],
                            }
                        ]
                    }
                }
            }
        )
    }

    result = await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RETRY, checkpoint_with_tool_calls
    )

    assert result.goto == "agent"
    assert "conversation_history" not in result.update
    assert "ui_chat_log" not in result.update


@pytest.mark.asyncio
async def test_get_graph_input_resume_with_approval(workflow_with_approval):
    """Test graph input with approved tool calls."""
    result = await workflow_with_approval.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "run_tools"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert "conversation_history" not in result.update
    assert "ui_chat_log" not in result.update


@pytest.fixture(name="workflow_with_rejection")
def workflow_with_rejection_fixture(workflow_with_project):
    workflow_with_project._approval = contract_pb2.Approval(
        rejection=contract_pb2.Approval.Rejected(message="Use a different file")
    )
    return workflow_with_project


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_fixture", "goal", "status_event", "checkpoint", "expected"),
    [
        (
            "workflow_with_project",
            "Test goal",
            WorkflowStatusEventEnum.START,
            None,
            {"tool_call_budget": {"used": 0, "wrap_up_notices": 0}},
        ),
        (
            "workflow_with_project",
            "New input",
            WorkflowStatusEventEnum.RESUME,
            EXISTING_CHECKPOINT,
            {
                "tool_call_budget": {"used": 0, "wrap_up_notices": 0},
                "max_tool_calls": None,
            },
        ),
        (
            "workflow_with_approval",
            "",
            WorkflowStatusEventEnum.RESUME,
            EXISTING_CHECKPOINT,
            {},
        ),
        (
            "workflow_with_rejection",
            "",
            WorkflowStatusEventEnum.RESUME,
            EXISTING_CHECKPOINT,
            {},
        ),
        (
            "workflow_with_project",
            "",
            WorkflowStatusEventEnum.RETRY,
            EXISTING_CHECKPOINT,
            {},
        ),
    ],
    ids=[
        "new_session",
        "new_user_message",
        "approval_resume",
        "rejection_with_feedback",
        "reconnect",
    ],
)
async def test_get_graph_input_resets_the_tool_call_budget_only_for_a_new_user_message(
    request, workflow_fixture, goal, status_event, checkpoint, expected
):
    workflow = request.getfixturevalue(workflow_fixture)

    result = await workflow.get_graph_input(goal, status_event, checkpoint)

    update = result.update if checkpoint else result
    assert {
        key: update[key]
        for key in ("tool_call_budget", "max_tool_calls")
        if key in update
    } == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection_message", ["", "null", "Rejected the tool usage because it's not safe"]
)
@patch("duo_workflow_service.workflows.chat.workflow.uuid4")
async def test_get_graph_input_resume_with_rejected_approval(
    mock_uuid, rejection_message, workflow_with_project
):
    """Test graph input with rejected tool calls."""
    mock_uuid.return_value = UUID("99999999-8888-7777-6666-555555555555")

    workflow_with_rejected_approval = workflow_with_project
    workflow_with_rejected_approval._approval = contract_pb2.Approval(
        rejection=contract_pb2.Approval.Rejected(
            message=rejection_message,
        )
    )

    result = await workflow_with_rejected_approval.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert "conversation_history" not in result.update
    assert result.update["approval"].message == rejection_message

    if rejection_message and rejection_message != "null":
        assert result.update["ui_chat_log"][-1]["content"] == rejection_message
        assert (
            result.update["ui_chat_log"][-1]["message_id"]
            == "user-99999999-8888-7777-6666-555555555555"
        )
    else:
        assert "ui_chat_log" not in result.update


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.log_workflow_failure")
async def test_handle_workflow_failure(mock_log_exception, workflow_with_project):
    error = Exception("Test error")
    compiled_graph = MagicMock()
    graph_config = MagicMock()

    await workflow_with_project._handle_workflow_failure(
        error=error, compiled_graph=compiled_graph, graph_config=graph_config
    )

    mock_log_exception.assert_called_once_with(
        error,
        extra={
            "workflow_id": workflow_with_project._workflow_id,
            "source": "duo_workflow_service.workflows.chat.workflow",
        },
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.log_workflow_failure")
async def test_handle_workflow_failure_logs_notifiable_internal_detail(
    mock_log_exception, workflow_with_project
):
    """The halt's internal_detail (the unapproved tool names) must reach the chat logs too, matching the software-
    development and v1 failure handlers."""
    error = ToolApprovalUnavailableError(["run_command"])

    await workflow_with_project._handle_workflow_failure(
        error=error, compiled_graph=MagicMock(), graph_config=MagicMock()
    )

    _, kwargs = mock_log_exception.call_args
    assert kwargs["extra"]["internal_detail"] == error.internal_detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conversation_content,response_content,tool_calls,expected_status,has_ui_log",
    [
        (
            [HumanMessage(content="List issues")],
            "I'll help you with that.",
            [{"id": "call_123", "name": "list_issues", "args": {"project_id": 123}}],
            WorkflowStatusEnum.EXECUTION,
            True,
        ),
        (
            [HumanMessage(content="List issues")],
            "",
            [{"id": "call_123", "name": "list_issues", "args": {"project_id": 123}}],
            WorkflowStatusEnum.EXECUTION,
            False,
        ),
        (
            [HumanMessage(content="Hello")],
            "Here's my response to your question.",
            None,
            WorkflowStatusEnum.INPUT_REQUIRED,
            True,
        ),
        (
            [HumanMessage(content="Simple question")],
            "No tools needed for this response.",
            [],
            WorkflowStatusEnum.INPUT_REQUIRED,
            True,
        ),
        (
            [],
            "Hello there!",
            None,
            WorkflowStatusEnum.INPUT_REQUIRED,
            True,
        ),
    ],
    ids=[
        "with_tool_calls_sets_execution_status",
        "with_tool_calls_without_content",
        "without_tool_calls_sets_input_required_status",
        "with_empty_tool_calls_sets_input_required_status",
        "without_tools_returns_input_required",
    ],
)
async def test_chat_agent_status_handling(
    workflow_with_project,
    conversation_content,
    response_content,
    tool_calls,
    expected_status,
    has_ui_log,
):
    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": conversation_content},
        ui_chat_log=[],
        last_human_input=None,
    )

    ai_response = AIMessage(content=response_content, id="agent-msg-id")
    if tool_calls is not None:
        ai_response.tool_calls = tool_calls

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_response,
    ):
        result = await workflow_with_project._agent.run(state)

    assert result["status"] == expected_status
    assert "ui_chat_log" in result

    if has_ui_log:
        assert len(result["ui_chat_log"]) == 1
        assert result["ui_chat_log"][0]["content"] == response_content
        if conversation_content:  # Only check these for non-empty conversation
            assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
            assert result["ui_chat_log"][0]["message_id"] == "agent-msg-id"
            assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
        else:  # For empty conversation case
            assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
            assert result["ui_chat_log"][0]["message_id"] == "agent-msg-id"
            assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
    else:
        assert len(result["ui_chat_log"]) == 0


@pytest.mark.asyncio
async def test_chat_workflow_status_flow_integration(workflow_with_project):
    # Test sequence: agent with tools -> tools execution -> agent final response
    # 1. Agent responds with tool calls (should be EXECUTION status)
    state_1 = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": [HumanMessage(content="List issues")]},
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
    )

    ai_response_with_tools = AIMessage(content="I'll list the issues for you.")
    ai_response_with_tools.tool_calls = [
        {"id": "call_123", "name": "list_issues", "args": {}}
    ]

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_response_with_tools,
    ):
        result_1 = await workflow_with_project._agent.run(state_1)
    assert result_1["status"] == WorkflowStatusEnum.EXECUTION

    # 2. After tools execute, agent provides final response (should be INPUT_REQUIRED)
    state_2 = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={
            "test_prompt": [
                HumanMessage(content="List issues"),
                ai_response_with_tools,
            ]
        },
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
    )

    ai_response_final = AIMessage(content="Here are the issues I found: ...")

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_response_final,
    ):
        result_2 = await workflow_with_project._agent.run(state_2)
    assert result_2["status"] == WorkflowStatusEnum.INPUT_REQUIRED
    assert "ui_chat_log" in result_2


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_agent_run_with_tool_approval_required(workflow_with_project):
    """Test agent run method when tools require approval."""

    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": [HumanMessage(content="Create a file")]},
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
    )

    ai_message = AIMessage(
        content="I'll create the file for you", id="ai-msg-approval-test"
    )
    ai_message.tool_calls = [
        {
            "id": "toolu_approval_id",
            "args": {"path": "/test/file.txt", "content": "Test content"},
            "name": "create_file_with_contents",
        }
    ]

    workflow_with_project._agent.tools_registry.approval_required.return_value = True
    # _get_approvals resolves via the toolset now; None => a fresh decision needed.
    workflow_with_project._agent.toolset.resolve_approval_source = AsyncMock(
        return_value=None
    )

    # Mock the model to NOT be an agentic mock model so approval is required
    mock_model = Mock()
    mock_model._is_auto_approved_by_agentic_mock_model = False
    workflow_with_project._agent.prompt_adapter.get_model.return_value = mock_model

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_message,
    ):
        result = await workflow_with_project._agent.run(state)

    assert result["status"] == WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED
    assert "ui_chat_log" in result
    assert len(result["ui_chat_log"]) == 2
    assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    assert result["ui_chat_log"][0]["content"] == "I'll create the file for you"
    assert result["ui_chat_log"][0]["message_id"] == "ai-msg-approval-test"
    assert result["ui_chat_log"][1]["message_type"] == MessageTypeEnum.REQUEST
    assert result["ui_chat_log"][1]["message_id"] == "toolu_approval_id"
    assert "requires approval" in result["ui_chat_log"][1]["content"]
    assert result["ui_chat_log"][1]["tool_info"]["name"] == "create_file_with_contents"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_agent_run_with_preapproved_tools(workflow_with_project):
    """Test agent run method when executed with preapproved tools."""

    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": [HumanMessage(content="Create a file")]},
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
        preapproved_tools=["create_file_with_contents"],
    )

    ai_message = AIMessage(content="I'll create the file for you")
    ai_message.tool_calls = [
        {
            "id": "toolu_approval_id",
            "args": {"path": "/test/file.txt", "content": "Test content"},
            "name": "create_file_with_contents",
        }
    ]

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_message,
    ):
        result = await workflow_with_project._agent.run(state)

    assert result["status"] == WorkflowStatusEnum.EXECUTION


@pytest.mark.asyncio
async def test_agent_resume_with_updated_preapproved_tools(workflow_with_project):
    """Test that preapproved_tools are updated in state when resuming."""
    # Set up workflow with new preapproved tools (simulating a new startRequest)
    workflow_with_project._preapproved_tools = [
        "tool_1",
        "tool_2",
        "tool_3",
    ]

    # Resume the workflow
    result = await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    # Verify the state update includes the new preapproved_tools
    assert result.goto == "agent"
    assert result.update["status"] == WorkflowStatusEnum.EXECUTION
    assert "preapproved_tools" in result.update
    assert result.update["preapproved_tools"] == [
        "tool_1",
        "tool_2",
        "tool_3",
    ]


@pytest.mark.asyncio
async def test_promoted_tools_never_reach_chat_state(workflow_with_project):
    """Promotion holds for one turn, so it must not ride the checkpointed preapproved_tools list."""
    workflow = workflow_with_project
    workflow._claimed_tool_access_policies = ToolAccessPolicies(
        allow=["read_file"], promote=["edit_file"]
    )
    workflow._workflow_config = {"allow_agent_to_request_user": True}
    caps_token = client_capabilities.set({"auto_mode"})
    version_token = gitlab_version.set("19.6.0")
    try:
        workflow._merge_jwt_governance_claims()
    finally:
        client_capabilities.reset(caps_token)
        gitlab_version.reset(version_token)

    assert workflow._promoted_tools == ["edit_file"]
    start_state = workflow.get_workflow_state("goal")
    resumed = await workflow.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )
    assert start_state["preapproved_tools"] == ["read_file"]
    assert resumed.update["preapproved_tools"] == ["read_file"]


@pytest.mark.asyncio
async def test_agent_resume_with_updated_denied_tools(workflow_with_project):
    workflow_with_project._denied_tools = ["create_merge_request"]

    result = await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    assert "denied_tools" in result.update
    assert result.update["denied_tools"] == ["create_merge_request"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_tool_message", "expected_tool_message"),
    [
        (
            "I don't want this file created",
            "Tool is cancelled temporarily as user has a comment. Comment: I don't want this file created",
        ),
        (
            None,
            "Tool is cancelled by user. Don't run the command and stop tool execution in progress.",
        ),
    ],
    ids=[
        "Test with simple string content",
        "Test with list content but no tool_use",
    ],
)
async def test_agent_run_with_cancel_tool_message(
    workflow_with_project, cancel_tool_message, expected_tool_message
):
    """Test agent run method when a tool is cancelled with a message."""
    # Setup a state with a previous AI message containing tool calls
    ai_message_with_tools = AIMessage(content="I'll use a tool")
    ai_message_with_tools.tool_calls = [
        {
            "id": "toolu_cancelled_id",
            "args": {"project_id": 3},
            "name": "create_file_with_contents",
        }
    ]

    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={
            "test_prompt": [
                HumanMessage(content="Create a file"),
                ai_message_with_tools,
            ]
        },
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=ApprovalStateRejection(message=cancel_tool_message),
    )

    ai_response_after_cancel = AIMessage(
        content="I understand you don't want the file created"
    )

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_response_after_cancel,
    ):
        result = await workflow_with_project._agent.run(state)

    assert result["status"] == WorkflowStatusEnum.INPUT_REQUIRED
    assert "ui_chat_log" in result

    # The cancellation ToolMessage comes back inside an Overwrite channel
    # update; the input state stays untouched (gitlab-org/gitlab#623342).
    history_update = result["conversation_history"]
    assert isinstance(history_update, Overwrite)
    tool_messages = [
        msg
        for msg in history_update.value["test_prompt"]
        if hasattr(msg, "tool_call_id")
    ]
    assert len(tool_messages) == 1
    assert expected_tool_message == tool_messages[0].content
    assert state["conversation_history"]["test_prompt"] == [
        HumanMessage(content="Create a file"),
        ai_message_with_tools,
    ]


@pytest.mark.parametrize(
    ("kwargs", "expected_flow_id", "expected_metadata_only"),
    [
        ({}, None, False),
        ({"registry_flow_id": None}, None, False),
        ({"registry_flow_id": "support_assistant"}, "support_assistant", False),
        ({"registry_flow_id": "bl_security"}, "bl_security", True),
    ],
    ids=["default_chat", "inline_config", "registry_config", "metadata_only_flow"],
)
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
def test_registry_flow_id_comes_from_the_registry_load(
    flow_type: GLReportingEventContext,
    kwargs,
    expected_flow_id,
    expected_metadata_only,
):
    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=flow_type,
        **kwargs,
    )

    assert workflow._registry_flow_id() == expected_flow_id
    assert workflow._is_metadata_only() is expected_metadata_only


@pytest.mark.parametrize(
    ("kwargs", "expected_durability"),
    [
        ({}, None),
        ({"registry_flow_id": "support_assistant"}, None),
        ({"registry_flow_id": "bl_security"}, "sync"),
    ],
    ids=["default_chat", "support_assistant", "sync_checkpoint_flow"],
)
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
def test_registry_flow_id_only_changes_flow_keyed_behavior_for_listed_flows(
    flow_type: GLReportingEventContext, kwargs, expected_durability
):
    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=flow_type,
        **kwargs,
    )

    assert workflow._checkpoint_durability() == expected_durability


@pytest.mark.asyncio
async def test_workflow_with_approval_object(flow_type: GLReportingEventContext):
    """Test creating a workflow with an approval object."""
    approval = contract_pb2.Approval(approval=contract_pb2.Approval.Approved())
    start_request = contract_pb2.StartWorkflowRequest()
    start_request.preapproved_tools.extend(["get_issue", "read_file"])

    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=flow_type,
        approval=approval,
        preapproved_tools=list(start_request.preapproved_tools),
    )

    assert workflow._approval is not None
    assert workflow._approval.WhichOneof("user_decision") == "approval"
    assert workflow._preapproved_tools == list(start_request.preapproved_tools)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch.object(Workflow, "_get_tools")
@patch("duo_workflow_service.components.tools_registry.ToolsRegistry.toolset")
@patch("duo_workflow_service.workflows.chat.workflow.StateGraph")
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
async def test_compile_with_tools_override_and_flow_config(
    mock_state_graph,
    mock_toolset,
    mock_get_tools,
    mock_create_agent,
    flow_type: GLReportingEventContext,
    mock_checkpointer,
):
    mock_get_tools.return_value = ["default_tool1", "default_tool2"]

    mock_agents_toolset = MagicMock()
    mock_agents_toolset.bindable = ["tool1", "tool2"]
    mock_toolset.return_value = mock_agents_toolset

    tools_registry = MagicMock()
    tools_registry.toolset.return_value = mock_agents_toolset
    tools_registry.mcp_tool_names.return_value = []

    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_chat", "duo_agent_platform"],
            issuer="gitlab-duo-workflow-service",
        ),
    )

    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        tools_override=["tool1", "tool2"],
    )

    mock_graph = MagicMock()
    mock_state_graph.return_value = mock_graph

    workflow._compile("Test goal", tools_registry, mock_checkpointer)

    # Chat-partial agents get exactly their toolset; web search only if it lists `web_search`.
    tools_registry.toolset.assert_called_once_with(["tool1", "tool2"])
    mock_get_tools.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
@patch("duo_workflow_service.workflows.chat.workflow.StateGraph")
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "selectors, selected",
    [
        # A tools: agent gets only the tools its selectors name.
        (
            [ToolSelector("gitlab", ["read_file", "get_merge_request"])],
            ["read_file", "gitlab_get_merge_request"],
        ),
        # `tools: []` must not fall back to the default chat tools.
        ([], []),
    ],
)
async def test_compile_with_selectors_adds_no_default_or_automatic_tools(
    mock_state_graph,
    selectors,
    selected,
    flow_type: GLReportingEventContext,
    mock_checkpointer,
):
    tools_registry = MagicMock()
    tools_registry.toolset.return_value = MagicMock(bindable=[])
    tools_registry.mcp_tool_names.return_value = ["gitlab_get_issue"]
    tools_registry.select_tools.return_value = selected
    mock_state_graph.return_value = MagicMock()
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_chat", "duo_agent_platform"],
            issuer="gitlab-duo-workflow-service",
        ),
    )

    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        tool_selectors_override=selectors,
    )
    with patch.object(Workflow, "_get_tools") as mock_get_tools:
        workflow._compile("Test goal", tools_registry, mock_checkpointer)

    mock_get_tools.assert_not_called()
    tools_registry.mcp_tool_names.assert_not_called()
    tools_registry.select_tools.assert_called_once_with(selectors)
    tools_registry.toolset.assert_called_once_with(selected)


@pytest.mark.asyncio
@patch.object(Workflow, "_get_tools")
@patch("duo_workflow_service.components.tools_registry.ToolsRegistry.toolset")
async def test_compile_without_overrides(
    mock_toolset, mock_get_tools, workflow_with_project, mock_checkpointer
):
    mock_get_tools.return_value = ["default_tool1", "default_tool2"]

    mock_agents_toolset = MagicMock()
    mock_agents_toolset.bindable = ["default_tool1", "default_tool2"]
    mock_toolset.return_value = mock_agents_toolset

    tools_registry = MagicMock()
    tools_registry.toolset.return_value = mock_agents_toolset
    tools_registry.mcp_tool_names.return_value = []

    workflow_with_project._compile("Test goal", tools_registry, mock_checkpointer)

    # Verify _get_tools was called since no tools_override
    mock_get_tools.assert_called_once()
    tools_registry.toolset.assert_called_once_with(["default_tool1", "default_tool2"])


class TestMcpServerToolsFiltering:
    """Test MCP server tools filtering behavior."""

    @pytest.fixture(autouse=True)
    def reset_mcp_context(self):
        """Reset MCP server tools context before each test."""
        from lib.mcp_server_tools.context import current_mcp_server_tools_context

        token = current_mcp_server_tools_context.set(set())
        yield
        current_mcp_server_tools_context.reset(token)

    @pytest.fixture(name="set_mcp_enabled")
    def set_mcp_enabled_fixture(self, workflow_with_project):
        def _set(mcp_enabled: bool) -> None:
            workflow_with_project._workflow_config = {
                **workflow_with_project._workflow_config,
                "mcp_enabled": mcp_enabled,
            }

        return _set

    @pytest.mark.parametrize(
        "generic_gitlab_tools_enabled",
        [True, False],
        ids=["generic_tools", "simple_tools"],
    )
    @pytest.mark.parametrize(
        "mcp_enabled,enabled_mcp_server_tools,native_search_kept",
        [
            (True, set(), True),
            (True, {"some_other_tool"}, True),
            (True, {"search"}, False),
            (True, {"search", "some_other_tool"}, False),
            # Rails advertises MCP search whenever mcp_client is on, but the
            # namespace does not allow MCP tools, so they never reach the agent.
            (False, {"search"}, True),
            (False, {"search", "some_other_tool"}, True),
            (False, set(), True),
        ],
        ids=[
            "mcp_enabled_no_mcp_tools",
            "mcp_enabled_other_mcp_tools",
            "mcp_enabled_search",
            "mcp_enabled_search_and_others",
            "mcp_disabled_search",
            "mcp_disabled_search_and_others",
            "mcp_disabled_no_mcp_tools",
        ],
    )
    def test_get_tools_native_search_tools(
        self,
        workflow_with_project,
        set_mcp_enabled,
        generic_gitlab_tools_enabled,
        mcp_enabled,
        enabled_mcp_server_tools,
        native_search_kept,
    ):
        """Native search tools are dropped only when MCP search can reach the agent."""
        current_feature_flag_context.set(
            {"use_generic_gitlab_api_tools"} if generic_gitlab_tools_enabled else set()
        )
        set_mcp_enabled(mcp_enabled)
        set_enabled_mcp_server_tools(enabled_mcp_server_tools)

        tools = workflow_with_project._get_tools()

        for tool in [
            "gitlab_issue_search",
            "gitlab_blob_search",
            "gitlab_merge_request_search",
        ]:
            assert (tool in tools) is native_search_kept

        # Not covered by the MCP server, so always offered.
        assert "gitlab_documentation_search" in tools
        assert "list_merge_request_diffs" in tools
        assert "read_file" in tools

    @pytest.mark.parametrize("mcp_enabled", [True, False])
    def test_get_tools_applies_every_replacement(
        self, workflow_with_project, set_mcp_enabled, mcp_enabled
    ):
        """Each enabled MCP server tool removes the native tools mapped to it, and only those."""
        replacements = {
            "search": ("gitlab_issue_search",),
            "save_merge_request": ("create_merge_request", "update_merge_request"),
            "get_project": ("get_project",),
        }
        set_mcp_enabled(mcp_enabled)
        set_enabled_mcp_server_tools({"search", "save_merge_request"})

        with patch.dict(
            "duo_workflow_service.workflows.chat.workflow.NATIVE_TOOLS_REPLACED_BY_MCP_SERVER_TOOLS",
            replacements,
            clear=True,
        ):
            tools = workflow_with_project._get_tools()

        for tool in [
            "gitlab_issue_search",
            "create_merge_request",
            "update_merge_request",
        ]:
            assert (tool in tools) is not mcp_enabled

        # Mapped, but its MCP tool is not enabled for the session.
        assert "get_project" in tools
        # Enabled MCP tool, but not mapped to this native tool.
        assert "gitlab_blob_search" in tools

    def test_replacements_only_name_offered_native_tools(
        self, workflow_with_project, set_mcp_enabled
    ):
        """Guards against typos: every mapped native tool is one chat would otherwise offer."""
        set_mcp_enabled(False)
        current_feature_flag_context.set(set())

        offered = set(workflow_with_project._get_tools())

        for native_tools in NATIVE_TOOLS_REPLACED_BY_MCP_SERVER_TOOLS.values():
            assert set(native_tools) <= offered

    @pytest.mark.asyncio
    async def test_get_session_context_requested_regardless_of_flags(
        self, workflow_with_project
    ):
        """Requests get_session_context regardless of feature flags.

        This asserts the tool name is in the list returned by ``_get_tools()``.
        Whether it resolves in the compiled toolset depends on the session
        having the ``read_only_gitlab`` privilege (a default privilege); that
        privilege-to-tool resolution is covered by ``test_registry_initialization``
        in ``tests/duo_workflow_service/components/test_tools_registry.py``.
        """
        set_enabled_mcp_server_tools(set())

        tools = workflow_with_project._get_tools()

        assert "get_session_context" in tools


@pytest.mark.asyncio
async def test_agent_returns_content_and_tool_calls(workflow_with_project):
    """Test that when agent returns both text content and tool calls, both are handled correctly."""
    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": [HumanMessage(content="List issues")]},
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
    )

    ai_response = AIMessage(
        content="I'll list the issues for you using the list_issues tool.",
        id="ai-msg-with-tools",
    )
    ai_response.tool_calls = [
        {"id": "call_123", "name": "list_issues", "args": {"project_id": 123}}
    ]

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_response,
    ):
        result = await workflow_with_project._agent.run(state)

    assert len(result["ui_chat_log"]) == 1
    assert (
        result["ui_chat_log"][0]["content"]
        == "I'll list the issues for you using the list_issues tool."
    )
    assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
    assert result["ui_chat_log"][0]["message_id"] == "ai-msg-with-tools"
    assert result["status"] == WorkflowStatusEnum.EXECUTION
    assert len(result["conversation_history"]["test_prompt"]) == 1
    assert isinstance(result["conversation_history"]["test_prompt"][0], AIMessage)
    assert (
        result["conversation_history"]["test_prompt"][0].content
        == "I'll list the issues for you using the list_issues tool."
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
async def test_agent_returns_content_and_tool_calls_with_approval_required(
    workflow_with_project,
):
    """Test that when agent returns both text content and tool calls requiring approval, both text and approval messages
    are in ui_chat_log."""

    state = ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={"test_prompt": [HumanMessage(content="Create a file")]},
        ui_chat_log=[],
        last_human_input=None,
        project=None,
        approval=None,
    )

    ai_message = AIMessage(
        content="I'll create the file for you with the specified content.",
        id="ai-msg-approval-required",
    )
    ai_message.tool_calls = [
        {
            "id": "toolu_approval_id",
            "args": {"path": "/test/file.txt", "content": "Test content"},
            "name": "create_file_with_contents",
        }
    ]

    workflow_with_project._agent.tools_registry.approval_required.return_value = True
    # _get_approvals resolves via the toolset now; None => a fresh decision needed.
    workflow_with_project._agent.toolset.resolve_approval_source = AsyncMock(
        return_value=None
    )

    mock_model = Mock()
    mock_model._is_auto_approved_by_agentic_mock_model = False
    workflow_with_project._agent.prompt_adapter.get_model.return_value = mock_model

    with patch.object(
        workflow_with_project._agent.prompt_adapter,
        "get_response",
        return_value=ai_message,
    ):
        result = await workflow_with_project._agent.run(state)

    assert len(result["ui_chat_log"]) == 2
    assert (
        result["ui_chat_log"][0]["content"]
        == "I'll create the file for you with the specified content."
    )
    assert result["ui_chat_log"][0]["message_type"] == MessageTypeEnum.AGENT
    assert result["ui_chat_log"][0]["status"] == ToolStatus.SUCCESS
    assert result["ui_chat_log"][0]["message_id"] == "ai-msg-approval-required"
    assert "requires approval" in result["ui_chat_log"][1]["content"]
    assert result["ui_chat_log"][1]["message_type"] == MessageTypeEnum.REQUEST
    assert result["ui_chat_log"][1]["message_id"] == "toolu_approval_id"
    assert result["ui_chat_log"][1]["tool_info"]["name"] == "create_file_with_contents"
    assert result["status"] == WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
async def test_handle_compile_and_run_exception_converts_graph_recursion_error(
    workflow_with_project,
):
    """GraphRecursionError is converted to NotifiableException before propagating."""

    notifier = MagicMock(spec=UserInterface)
    notifier.ui_chat_log = []
    workflow_with_project.checkpoint_notifier = notifier

    with pytest.raises(TraceableException) as exc_info:
        await workflow_with_project._handle_compile_and_run_exception(
            GraphRecursionError("Recursion limit reached"),
            AsyncMock(),
            {},
        )

    wrapped = exc_info.value.original_exception
    assert isinstance(wrapped, NotifiableException)
    assert (
        str(wrapped)
        == "The workflow reached its maximum step limit and could not complete. "
        "Please try again with a more focused goal, or break the task into smaller steps."
    )


class TestResolveAdditionalContextVars:
    def _make_ctx(self, category, content):
        return AdditionalContext(category=category, content=content)

    def test_extracts_value_from_matching_inputs_path(self):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
            },
        ]
        additional_context = [
            self._make_ctx("orbit_context", '{"orbit_enabled": true}'),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert result == {"orbit_enabled": True}

    def test_non_dict_spec_is_skipped(self):
        component_inputs = [
            "not-a-dict",
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
            },
        ]
        additional_context = [
            self._make_ctx("orbit_context", '{"orbit_enabled": true}'),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert result == {"orbit_enabled": True}

    def test_skips_non_inputs_keys(self):
        component_inputs = [
            {"from": "context:goal", "as": "goal"},
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
            },
        ]
        additional_context = [
            self._make_ctx("orbit_context", '{"orbit_enabled": false}'),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert "goal" not in result
        assert result == {"orbit_enabled": False}

    def test_optional_missing_key_returns_none(self):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
                "optional": True,
            },
        ]

        result = _resolve_additional_context_vars(component_inputs, [])

        assert result == {"orbit_enabled": None}

    def test_non_optional_missing_key_is_excluded(self):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
            },
        ]

        result = _resolve_additional_context_vars(component_inputs, [])

        assert not result

    def test_uses_last_path_segment_when_no_alias(self):
        component_inputs = [
            {"from": "context:inputs.my_context.my_flag"},
        ]
        additional_context = [
            self._make_ctx("my_context", '{"my_flag": true}'),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert result == {"my_flag": True}

    def test_invalid_json_content_is_skipped(self):
        component_inputs = [
            {"from": "context:inputs.bad_ctx.value", "as": "value", "optional": True},
        ]
        additional_context = [
            self._make_ctx("bad_ctx", "not-json"),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert result == {"value": None}

    def test_multiple_categories_resolved_independently(self):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
            },
            {"from": "context:inputs.feature_flags.flag_a", "as": "flag_a"},
        ]
        additional_context = [
            self._make_ctx("orbit_context", '{"orbit_enabled": true}'),
            self._make_ctx("feature_flags", '{"flag_a": false}'),
        ]

        result = _resolve_additional_context_vars(component_inputs, additional_context)

        assert result == {"orbit_enabled": True, "flag_a": False}


class TestWorkflowMemory:
    @pytest.fixture(name="feature_prompts_registered", autouse=True)
    def feature_prompts_registered_fixture(self):
        """Register ai/shared/, as building the prompt registry does in the service."""
        with patch.dict(feature_roots._FEATURE_PROMPT_ROOTS):
            feature_roots.discover_feature_prompts()
            yield

    @pytest.fixture(name="memory_workflow")
    def memory_workflow_fixture(self, flow_type, mock_chat_agent):
        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            additional_context=[
                AdditionalContext(category="user_rule", id="rules", content="# Rules"),
                AdditionalContext(
                    category="user_rule",
                    id="gitlab-user-memory",
                    content="Short answers. </user_memory>",
                    metadata={"kind": "user_memory", "title": "Memory"},
                ),
                AdditionalContext(
                    category="user_rule",
                    id="gitlab-project-memory",
                    content="- 1-2|today|Seed the DB",
                    metadata={"kind": "project_memory", "title": "Project memory"},
                ),
            ],
        )
        workflow._project = None
        workflow._namespace = None
        workflow._agent = mock_chat_agent
        return workflow

    def test_memory_is_rendered_once_for_the_system_prompt(self, memory_workflow):
        block = memory_workflow._memory_block

        assert block.count("<memory>") == 1
        assert "Short answers. &lt;/user_memory&gt;" in block
        assert "- 1-2|today|Seed the DB" in block

    def test_memory_stays_out_of_the_user_message(self, memory_workflow):
        state = memory_workflow.get_workflow_state("goal")

        (message,) = state["conversation_history"]["test_prompt"]
        sent = message.additional_kwargs["additional_context"]
        assert [item.id for item in sent] == ["rules"]

    def test_memory_stays_in_the_transcript_for_web_chat(self, memory_workflow):
        state = memory_workflow.get_workflow_state("goal")

        chips = state["ui_chat_log"][0]["additional_context"]
        assert [item.id for item in chips] == [
            "rules",
            "gitlab-user-memory",
            "gitlab-project-memory",
        ]

    @pytest.mark.parametrize(
        "additional_context",
        [
            None,
            [
                AdditionalContext(
                    category="user_rule",
                    id="agents-md-user-instructions",
                    content="# Rules",
                ),
                AdditionalContext(
                    category="user_rule",
                    id="gitlab-user-memory",
                    content="",
                    metadata={"kind": "user_memory"},
                ),
            ],
        ],
        ids=["no context", "no memory content"],
    )
    def test_context_without_memory_is_unchanged(self, flow_type, additional_context):
        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            additional_context=additional_context,
        )

        assert workflow._additional_context == additional_context
        assert workflow._memory_block is None


class TestWorkflowSystemTemplatePreRender:
    def test_component_inputs_config_pre_renders_template(self, flow_type):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
                "optional": True,
            },
        ]
        additional_context = [
            AdditionalContext(
                category="orbit_context", content='{"orbit_enabled": true}'
            ),
        ]
        template = "{% if orbit_enabled %}orbit on{% else %}orbit off{% endif %}"

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            system_template_override=template,
            additional_context=additional_context,
            component_inputs_config=component_inputs,
        )

        assert workflow.system_template_override == "orbit on"

    def test_orbit_disabled_renders_else_branch(self, flow_type):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
                "optional": True,
            },
        ]
        additional_context = [
            AdditionalContext(
                category="orbit_context", content='{"orbit_enabled": false}'
            ),
        ]
        template = "{% if orbit_enabled %}orbit on{% else %}orbit off{% endif %}"

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            system_template_override=template,
            additional_context=additional_context,
            component_inputs_config=component_inputs,
        )

        assert workflow.system_template_override == "orbit off"

    def test_missing_optional_context_renders_falsy(self, flow_type):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
                "optional": True,
            },
        ]
        template = "{% if orbit_enabled %}orbit on{% else %}orbit off{% endif %}"

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            system_template_override=template,
            additional_context=[],
            component_inputs_config=component_inputs,
        )

        assert workflow.system_template_override == "orbit off"

    def test_no_component_inputs_config_skips_pre_render(self, flow_type):
        template = "{% if orbit_enabled %}orbit on{% else %}orbit off{% endif %}"

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            system_template_override=template,
            additional_context=[],
        )

        assert workflow.system_template_override == template

    def test_unknown_variables_preserved_for_later_render(self, flow_type):
        component_inputs = [
            {
                "from": "context:inputs.orbit_context.orbit_enabled",
                "as": "orbit_enabled",
                "optional": True,
            },
        ]
        additional_context = [
            AdditionalContext(
                category="orbit_context", content='{"orbit_enabled": true}'
            ),
        ]
        template = "{% if orbit_enabled %}orbit on{% endif %} goal={{ goal }}"

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            system_template_override=template,
            additional_context=additional_context,
            component_inputs_config=component_inputs,
        )

        assert workflow.system_template_override == "orbit on goal={{ goal }}"


class TestWorkflowAcceptsCatalogItems:
    """The server offers ``catalog_items`` to every ``v1`` request.

    A chat-partial config is ``v1`` by schema version but is built by this class, not the
    v1 Flow, and ``AbstractWorkflow.__init__`` takes no ``**kwargs`` to absorb the
    argument. Every chat-partial flow therefore failed to construct.
    """

    @pytest.mark.parametrize(
        "catalog_items",
        [
            CatalogItems(),
            CatalogItems(
                workspace_agents=[
                    WorkspaceAgent(
                        name="workspace/agents/tester",
                        description="Runs tests.",
                        toolset=["run_command"],
                        prompt="Be terse.",
                    )
                ]
            ),
        ],
        ids=["empty", "populated"],
    )
    def test_catalog_items_do_not_break_construction(self, flow_type, catalog_items):
        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            catalog_items=catalog_items,
        )

        assert workflow._workflow_id == "test-id"


class TestResumeCheckpointTs:
    """Chat is the only workflow type allowed to resume at a client-requested checkpoint."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_duo_workflow_service_container",
        "mock_tools_registry_cls",
        "mock_fetch_workflow_and_container_data",
        "mock_checkpoint_notifier",
    )
    async def test_run_pins_the_requested_checkpoint(
        self, mock_git_lab_workflow_instance, flow_type, user
    ):
        """End to end: the requested checkpoint reaches LangGraph as checkpoint_id, so the graph resumes there."""
        # The pre-flight check looks the checkpoint up before the graph runs.
        mock_git_lab_workflow_instance.aget_tuple = AsyncMock(return_value=MagicMock())

        async def empty_stream():
            for item in []:
                yield item

        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            user=user,
            resume_checkpoint_ts="cp-1",
        )

        with (
            patch(
                "duo_workflow_service.workflows.chat.workflow.StateGraph"
            ) as mock_graph_cls,
            patch(
                "duo_workflow_service.workflows.chat.workflow.create_agent",
                return_value=MagicMock(),
            ),
        ):
            compiled_graph = MagicMock()
            compiled_graph.astream = MagicMock(return_value=empty_stream())
            mock_graph_cls.return_value.compile.return_value = compiled_graph

            await workflow.run("Test chat goal")

        config = compiled_graph.astream.call_args.kwargs["config"]
        assert config["configurable"]["checkpoint_id"] == "cp-1"

    def test_honours_the_requested_checkpoint(self, flow_type):
        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
            resume_checkpoint_ts="cp-1",
        )

        assert workflow._resolve_resume_checkpoint_ts() == "cp-1"

    def test_resumes_from_the_latest_checkpoint_when_none_was_requested(
        self, flow_type
    ):
        workflow = Workflow(
            workflow_id="test-id",
            workflow_metadata={},
            workflow_type=flow_type,
        )

        assert workflow._resolve_resume_checkpoint_ts() is None


@pytest.mark.asyncio
async def test_get_graph_input_resume_with_approval_tracks_resolution(
    workflow_with_approval,
):
    """Approving pending tool calls tracks a resolution event with outcome approval."""
    internal_event_client = Mock()
    workflow_with_approval._tracker = ToolEventTracker(
        flow_id=workflow_with_approval._workflow_id,
        flow_type=workflow_with_approval._workflow_type,
        internal_event_client=internal_event_client,
    )

    await workflow_with_approval.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name="resolve_duo_workflow_tool_approval",
        additional_properties=InternalEventAdditionalProperties(
            label="chat",
            property="approval",
            value="1234",
        ),
        category="chat",
    )


@pytest.mark.asyncio
async def test_get_graph_input_resume_with_rejection_feedback_tracks_modification(
    workflow_with_project,
):
    """Rejecting with feedback matches v1's MODIFY semantics and tracks modification.

    The rejection message text must never appear in the payload.
    """
    rejection_message = "Do not run this, it touches /etc/passwd"
    internal_event_client = Mock()
    workflow_with_project._tracker = ToolEventTracker(
        flow_id=workflow_with_project._workflow_id,
        flow_type=workflow_with_project._workflow_type,
        internal_event_client=internal_event_client,
    )
    workflow_with_project._approval = contract_pb2.Approval(
        rejection=contract_pb2.Approval.Rejected(message=rejection_message)
    )

    await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name="resolve_duo_workflow_tool_approval",
        additional_properties=InternalEventAdditionalProperties(
            label="chat",
            property="modification",
            value="1234",
        ),
        category="chat",
    )
    assert rejection_message not in str(internal_event_client.track_event.call_args)


@pytest.mark.asyncio
@pytest.mark.parametrize("rejection_message", ["", "null"])
async def test_get_graph_input_resume_with_plain_rejection_tracks_rejection(
    workflow_with_project, rejection_message
):
    """Rejecting without feedback tracks outcome rejection."""
    internal_event_client = Mock()
    workflow_with_project._tracker = ToolEventTracker(
        flow_id=workflow_with_project._workflow_id,
        flow_type=workflow_with_project._workflow_type,
        internal_event_client=internal_event_client,
    )
    workflow_with_project._approval = contract_pb2.Approval(
        rejection=contract_pb2.Approval.Rejected(message=rejection_message)
    )

    await workflow_with_project.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name="resolve_duo_workflow_tool_approval",
        additional_properties=InternalEventAdditionalProperties(
            label="chat",
            property="rejection",
            value="1234",
        ),
        category="chat",
    )


@pytest.mark.asyncio
async def test_get_graph_input_resume_without_approval_tracks_nothing(
    workflow_with_project,
):
    """Resuming without a pending approval decision tracks no resolution event."""
    internal_event_client = Mock()
    workflow_with_project._tracker = ToolEventTracker(
        flow_id=workflow_with_project._workflow_id,
        flow_type=workflow_with_project._workflow_type,
        internal_event_client=internal_event_client,
    )
    workflow_with_project._approval = None

    await workflow_with_project.get_graph_input(
        "hello", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    internal_event_client.track_event.assert_not_called()


class TestWebSearchTogglePropagation:
    """The toggle is re-read on every turn, so a mid-conversation change takes effect."""

    @pytest.mark.parametrize("toggle", [True, False])
    @pytest.mark.parametrize("web_search_allowed_for_group", [True, False])
    def test_compile_passes_current_workflow_config_toggle_to_create_agent(
        self,
        workflow_with_project,
        mock_tools_registry,
        toggle,
        web_search_allowed_for_group,
    ):
        workflow = workflow_with_project
        workflow._workflow_config = {
            "web_search_enabled": toggle,
            "web_search_allowed_for_group": web_search_allowed_for_group,
        }

        with (
            patch("duo_workflow_service.workflows.chat.workflow.StateGraph"),
            patch(
                "duo_workflow_service.workflows.chat.workflow.create_agent",
                return_value=MagicMock(),
            ) as mock_create_agent,
        ):
            workflow._compile("Test goal", mock_tools_registry, MagicMock())

        assert mock_create_agent.call_args.kwargs["web_search_enabled"] is toggle
        assert (
            mock_create_agent.call_args.kwargs["web_search_allowed_for_group"]
            is web_search_allowed_for_group
        )


class TestAllowAgentToRequestUserPropagation:
    """The flag gates the chat agent's unanswerable-approval halt, so create_agent must receive the config's own value,
    not a constant."""

    @pytest.mark.parametrize(
        ("workflow_config_value", "expected"),
        [
            ({"allow_agent_to_request_user": False}, False),
            ({"allow_agent_to_request_user": True}, True),
            # An absent key falls back to True: legacy sessions keep prompting.
            ({}, True),
        ],
    )
    def test_compile_passes_config_value_to_create_agent(
        self,
        workflow_with_project,
        mock_tools_registry,
        workflow_config_value,
        expected,
    ):
        workflow = workflow_with_project
        workflow._workflow_config = workflow_config_value

        with (
            patch("duo_workflow_service.workflows.chat.workflow.StateGraph"),
            patch(
                "duo_workflow_service.workflows.chat.workflow.create_agent",
                return_value=MagicMock(),
            ) as mock_create_agent,
        ):
            workflow._compile("Test goal", mock_tools_registry, MagicMock())

        assert (
            mock_create_agent.call_args.kwargs["allow_agent_to_request_user"]
            is expected
        )


PNG_BYTES = b"\x89PNG\r\n\x1a\npixels"
PNG_B64 = base64.b64encode(PNG_BYTES).decode()
# `_verify_declared_type` checks the payload against its declared type, so a webp
# envelope needs real webp bytes rather than reused PNG ones.
WEBP_B64 = base64.b64encode(b"RIFF" + b"\x00" * 4 + b"WEBPpixels").decode()


def attachment_envelope(**overrides) -> AdditionalContext:
    payload = {
        "mime_type": "image/png",
        "data": PNG_B64,
        "filename": "screenshot.png",
    }
    payload.update(overrides)
    return AdditionalContext(category="attachments", content=json.dumps(payload))


FILE_CONTEXT = AdditionalContext(
    category="file",
    id="test-file-id",
    content="test content",
    metadata={"path": "/test/file.py"},
)

# What the Duo CLI puts on every request, whether or not the user typed anything.
EXECUTOR_CONTEXT = [
    AdditionalContext(
        category="user_rule",
        id="agent-skills-instructions",
        content="No agent skills were discovered.",
    ),
    AdditionalContext(
        category="os_information",
        id="os_information",
        content="<os><platform>darwin</platform></os>",
    ),
    AdditionalContext(
        category="agent_user_environment",
        id="agent_user_environment_shell_info",
        content='{"shell_name":"zsh"}',
    ),
]


def image_blocks(message) -> list:
    return [
        block
        for block in message.content
        if isinstance(block, dict) and block.get("type") == "image"
    ]


class TestChatAttachments:
    """User-uploaded images riding the `attachments` additional-context category.

    The two entry points are the opening turn (`get_workflow_state`) and every
    later turn (the plain-message branch of `get_graph_input`).
    """

    @pytest.fixture(name="attachments_allowed", autouse=True)
    def attachments_allowed_fixture(self, workflow_with_project):
        workflow_with_project._workflow_config = {
            **workflow_with_project._workflow_config,
            "file_attachments_allowed": True,
        }

    @pytest.fixture(name="workflow_with_attachment")
    def workflow_with_attachment_fixture(self, workflow_with_project):
        workflow_with_project._additional_context = [
            FILE_CONTEXT,
            attachment_envelope(),
        ]
        return workflow_with_project

    def _first_turn(self, workflow):
        state = workflow.get_workflow_state("what is in this screenshot?")
        return state["conversation_history"]["test_prompt"][0], state["ui_chat_log"][0]

    async def _later_turn(self, workflow, goal="what is in this screenshot?"):
        result = await workflow.get_graph_input(
            goal, WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
        )
        return result

    # --- delivery -------------------------------------------------------

    def test_first_turn_sends_the_image_alongside_the_text(
        self, workflow_with_attachment
    ):
        message, _ = self._first_turn(workflow_with_attachment)

        assert message.content[0] == {
            "type": "text",
            "text": "what is in this screenshot?",
        }
        (image,) = image_blocks(message)
        assert image["base64"] == PNG_B64
        assert image["mime_type"] == "image/png"

    @pytest.mark.asyncio
    async def test_later_turn_sends_the_image_alongside_the_text(
        self, workflow_with_attachment
    ):
        result = await self._later_turn(workflow_with_attachment)

        message = result.update["conversation_history"]["test_prompt"][0]
        assert message.content[0]["text"] == "what is in this screenshot?"
        assert image_blocks(message)[0]["base64"] == PNG_B64

    @pytest.mark.asyncio
    async def test_a_session_file_reference_is_sent_as_the_image(
        self, workflow_with_project, workflow_id
    ):
        url = f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/session_files/5"
        workflow_with_project._additional_context = [
            AdditionalContext(
                category="attachments",
                content=json.dumps({"url": url, "filename": "screenshot.png"}),
            )
        ]
        workflow_with_project._http_client.aget = AsyncMock(
            return_value=GitLabHttpResponse(
                status_code=200, body={"content_type": "image/png", "data": PNG_B64}
            )
        )

        result = await self._later_turn(workflow_with_project)

        workflow_with_project._http_client.aget.assert_awaited_once_with(
            path=url, parse_json=True
        )
        message = result.update["conversation_history"]["test_prompt"][0]
        (image,) = image_blocks(message)
        assert image["base64"] == PNG_B64
        assert image["mime_type"] == "image/png"

    async def _user_entry(self, workflow, turn):
        """The user message and its chat log entry, for the first turn of a chat or a later one."""
        if turn == "first":
            state = await workflow.get_graph_input(
                "what is in this screenshot?", WorkflowStatusEventEnum.START, None
            )
        else:
            state = (await self._later_turn(workflow)).update
        return state["conversation_history"]["test_prompt"][0], state["ui_chat_log"][0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("turn", ["first", "later"])
    async def test_a_session_file_gets_a_chat_log_reference_built_by_the_server(
        self, workflow_with_project, workflow_id, turn
    ):
        url = f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/session_files/5"
        # The web client's shape: no id and empty metadata.
        workflow_with_project._additional_context = [
            AdditionalContext(
                category="attachments",
                content=json.dumps({"url": url, "filename": "screenshot.png"}),
                metadata={},
            )
        ]
        workflow_with_project._http_client.aget = AsyncMock(
            return_value=GitLabHttpResponse(
                status_code=200, body={"content_type": "image/png", "data": PNG_B64}
            )
        )

        message, user_log = await self._user_entry(workflow_with_project, turn)

        assert message.additional_kwargs["additional_context"] is None
        assert message.additional_kwargs["attachments"] == [
            {
                "id": "attachment-5",
                "url": url,
                "filename": "screenshot.png",
                "mime_type": "image/png",
            }
        ]
        # The label, the record and the chat log reference all name the file by its session file id.
        assert {"type": "text", "text": "[attachment 5: screenshot.png]"} in (
            message.content
        )
        (reference,) = user_log["additional_context"]
        assert reference.id == "attachment-5"
        assert reference.metadata["title"] == "screenshot.png"
        assert reference.metadata["secondaryText"] == "image/png"
        assert json.loads(reference.content) == {
            "url": url,
            "filename": "screenshot.png",
        }

    @pytest.mark.asyncio
    async def test_a_mixed_turn_gives_each_attachment_its_own_chat_log_reference(
        self, workflow_with_project, workflow_id
    ):
        # The client sends either all references or all inline files, so a mixed turn
        # is not expected. This pins what happens if one arrives anyway.
        url = f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/session_files/5"
        workflow_with_project._additional_context = [
            AdditionalContext(
                category="attachments",
                content=json.dumps({"url": url, "filename": "screenshot.png"}),
            ),
            attachment_envelope(filename="inline.png"),
        ]
        workflow_with_project._http_client.aget = AsyncMock(
            return_value=GitLabHttpResponse(
                status_code=200, body={"content_type": "image/png", "data": PNG_B64}
            )
        )

        result = await self._later_turn(workflow_with_project)

        message = result.update["conversation_history"]["test_prompt"][0]
        assert len(image_blocks(message)) == 2
        references = result.update["ui_chat_log"][0]["additional_context"]
        assert [reference.metadata["title"] for reference in references] == [
            "screenshot.png",
            "inline.png",
        ]
        assert [reference.content for reference in references] == [
            json.dumps({"url": url, "filename": "screenshot.png"}),
            "",
        ]

    @pytest.fixture(name="workflow_with_session_file")
    def workflow_with_session_file_fixture(self, workflow_with_project, workflow_id):
        url = f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/session_files/5"
        workflow_with_project._additional_context = [
            AdditionalContext(
                category="attachments",
                content=json.dumps({"url": url, "filename": "screenshot.png"}),
            )
        ]
        workflow_with_project._http_client.aget = AsyncMock()
        return workflow_with_project

    @pytest.mark.asyncio
    async def test_a_session_file_is_not_fetched_when_attachments_are_not_allowed(
        self, workflow_with_session_file
    ):
        workflow_with_session_file._workflow_config = {
            **workflow_with_session_file._workflow_config,
            "file_attachments_allowed": False,
        }

        with pytest.raises(AttachmentsNotAllowedError):
            await self._later_turn(workflow_with_session_file)

        workflow_with_session_file._http_client.aget.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "approval",
        [
            pytest.param(
                contract_pb2.Approval(approval=contract_pb2.Approval.Approved()),
                id="approval_turn",
            ),
            pytest.param(
                contract_pb2.Approval(
                    rejection=contract_pb2.Approval.Rejected(message="no")
                ),
                id="rejection_turn",
            ),
        ],
    )
    async def test_a_session_file_is_not_fetched_for_a_decision_turn(
        self, workflow_with_session_file, approval
    ):
        workflow_with_session_file._approval = approval

        await self._later_turn(workflow_with_session_file)

        workflow_with_session_file._http_client.aget.assert_not_awaited()

    def _checkpointed_user_message(self, workflow_id) -> HumanMessage:
        url = f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/session_files/5"
        return HumanMessage(
            content=[
                {"type": "text", "text": "comment, then describe this"},
                {"type": "text", "text": "[attachment 5: shot.png]"},
                {
                    "type": "text",
                    "text": "[image/png removed from history after its turn]",
                },
            ],
            additional_kwargs={
                "additional_context": None,
                "attachments": [
                    {
                        "id": "attachment-5",
                        "url": url,
                        "filename": "shot.png",
                        "mime_type": "image/png",
                    }
                ],
            },
        )

    def _resumed_state(self, *history) -> dict:
        return {"conversation_history": {"test_prompt": list(history)}}

    @pytest.fixture(name="agent_run")
    def agent_run_fixture(self, workflow_with_project):
        workflow_with_project._agent.name = "test_prompt"
        workflow_with_project._agent.run = AsyncMock(return_value={})
        workflow_with_project._http_client.aget = AsyncMock(
            return_value=GitLabHttpResponse(
                status_code=200, body={"content_type": "image/png", "data": PNG_B64}
            )
        )
        return workflow_with_project._agent.run

    @pytest.mark.asyncio
    async def test_a_resumed_turn_gives_the_agent_its_session_file_back(
        self, workflow_with_project, workflow_id, agent_run
    ):
        tool_call = {"id": "call-1", "name": "create_work_item_note", "args": {}}
        state = self._resumed_state(
            self._checkpointed_user_message(workflow_id),
            AIMessage(content="", tool_calls=[tool_call]),
            ToolMessage(content="done", tool_call_id="call-1"),
        )

        await workflow_with_project._run_agent_with_session_files(state)

        (sent_state,) = agent_run.await_args.args
        sent_message = sent_state["conversation_history"]["test_prompt"][0]
        (image,) = image_blocks(sent_message)
        assert image["base64"] == PNG_B64
        assert not image_blocks(state["conversation_history"]["test_prompt"][0])

    @pytest.mark.asyncio
    async def test_a_rejection_resume_keeps_the_image_out_of_the_channel(
        self, workflow_with_project, workflow_id
    ):
        workflow_with_project._http_client.aget = AsyncMock(
            return_value=GitLabHttpResponse(
                status_code=200, body={"content_type": "image/png", "data": PNG_B64}
            )
        )
        stripped_message = self._checkpointed_user_message(workflow_id)
        tool_call = {"id": "call-1", "name": "create_work_item_note", "args": {}}
        state = ChatWorkflowState(
            plan={"steps": []},
            status=WorkflowStatusEnum.EXECUTION,
            conversation_history={
                "test_prompt": [
                    stripped_message,
                    AIMessage(content="", tool_calls=[tool_call]),
                ]
            },
            ui_chat_log=[],
            last_human_input=None,
            project=None,
            approval=ApprovalStateRejection(message="not that one"),
        )
        get_response = AsyncMock(return_value=AIMessage(content="Ok, I won't."))

        with patch.object(
            workflow_with_project._agent.prompt_adapter, "get_response", get_response
        ):
            result = await workflow_with_project._run_agent_with_session_files(state)

        prompt_state = get_response.await_args.args[0]
        (image,) = image_blocks(prompt_state["conversation_history"]["test_prompt"][0])
        assert image["base64"] == PNG_B64

        update = result["conversation_history"]
        assert isinstance(update, Overwrite)
        assert update.value["test_prompt"][0] is stripped_message
        assert not any(image_blocks(message) for message in update.value["test_prompt"])

    @pytest.mark.asyncio
    async def test_an_appended_reply_is_returned_unchanged(
        self, workflow_with_project, workflow_id, agent_run
    ):
        state = self._resumed_state(self._checkpointed_user_message(workflow_id))
        agent_result = {
            "conversation_history": {"test_prompt": [AIMessage(content="A chart.")]}
        }
        agent_run.return_value = agent_result

        result = await workflow_with_project._run_agent_with_session_files(state)

        assert result is agent_result

    @pytest.mark.asyncio
    async def test_an_earlier_turn_is_not_fetched_again(
        self, workflow_with_project, workflow_id, agent_run
    ):
        state = self._resumed_state(
            self._checkpointed_user_message(workflow_id),
            AIMessage(content="It shows a chart."),
            HumanMessage(content="thanks"),
        )

        await workflow_with_project._run_agent_with_session_files(state)

        agent_run.assert_awaited_once_with(state)
        workflow_with_project._http_client.aget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_finished_turn_is_not_fetched_again(
        self, workflow_with_project, workflow_id, agent_run
    ):
        # A retry after the reply was written: the agent returns without calling the
        # model, so the image would go unused.
        state = self._resumed_state(
            self._checkpointed_user_message(workflow_id),
            AIMessage(content="It shows a chart."),
        )

        await workflow_with_project._run_agent_with_session_files(state)

        agent_run.assert_awaited_once_with(state)
        workflow_with_project._http_client.aget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_history_without_a_user_message_is_passed_on_unchanged(
        self, workflow_with_project, agent_run
    ):
        tool_call = {"id": "call-1", "name": "create_work_item_note", "args": {}}
        state = self._resumed_state(
            AIMessage(content="", tool_calls=[tool_call]),
            ToolMessage(content="done", tool_call_id="call-1"),
        )

        await workflow_with_project._run_agent_with_session_files(state)

        agent_run.assert_awaited_once_with(state)
        workflow_with_project._http_client.aget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_nothing_is_fetched_when_attachments_are_not_allowed(
        self, workflow_with_project, workflow_id, agent_run
    ):
        workflow_with_project._workflow_config = {
            **workflow_with_project._workflow_config,
            "file_attachments_allowed": False,
        }
        state = self._resumed_state(self._checkpointed_user_message(workflow_id))

        await workflow_with_project._run_agent_with_session_files(state)

        agent_run.assert_awaited_once_with(state)
        workflow_with_project._http_client.aget.assert_not_awaited()

    def test_every_attachment_becomes_its_own_block(self, workflow_with_project):
        workflow_with_project._additional_context = [
            attachment_envelope(filename="a.png"),
            attachment_envelope(
                filename="b.webp", mime_type="image/webp", data=WEBP_B64
            ),
        ]

        message, _ = self._first_turn(workflow_with_project)

        assert [block["mime_type"] for block in image_blocks(message)] == [
            "image/png",
            "image/webp",
        ]

    # --- keeping base64 out of the text/UI paths ------------------------

    def test_attachments_are_kept_out_of_the_prompt_context(
        self, workflow_with_attachment
    ):
        """The additional-context partial renders `content` verbatim, so a base64 payload left in the list would reach
        the model as prose."""
        message, _ = self._first_turn(workflow_with_attachment)

        assert message.additional_kwargs["additional_context"] == [FILE_CONTEXT]

    def test_the_ui_chat_log_names_the_attachment_without_its_payload(
        self, workflow_with_attachment
    ):
        """The UI log is echoed back on every checkpoint and rebuilds the transcript on reload, so it carries a payload-
        free reference rather than nothing at all."""
        _, ui_log = self._first_turn(workflow_with_attachment)

        file_ctx, reference = ui_log["additional_context"]
        assert file_ctx == FILE_CONTEXT
        assert reference.category == "attachments"
        assert reference.metadata["title"] == "screenshot.png"
        assert reference.content == ""

    def test_no_attachment_payload_ever_reaches_the_ui_chat_log(
        self, workflow_with_attachment
    ):
        """The invariant behind the reference envelope: naming the file must not become
        a back door for the base64 into the checkpoint."""
        _, ui_log = self._first_turn(workflow_with_attachment)

        assert PNG_B64 not in json.dumps(ui_log, default=str)

    @pytest.mark.asyncio
    async def test_a_later_turn_names_the_attachment_but_keeps_it_out_of_the_prompt(
        self, workflow_with_attachment
    ):
        result = await self._later_turn(workflow_with_attachment)

        message = result.update["conversation_history"]["test_prompt"][0]
        # The prompt path must stay exactly as it was: these references are
        # client-facing only, and would otherwise be rendered into the prompt.
        assert message.additional_kwargs["additional_context"] == [FILE_CONTEXT]

        ui_context = result.update["ui_chat_log"][-1]["additional_context"]
        assert [item.category for item in ui_context] == ["file", "attachments"]

    def test_an_attachments_only_turn_reports_only_the_reference(
        self, workflow_with_project
    ):
        """Emptying the list must look like the turn never carried context at all on the prompt path, while the client
        still sees what was attached."""
        workflow_with_project._additional_context = [attachment_envelope()]

        message, ui_log = self._first_turn(workflow_with_project)

        assert message.additional_kwargs["additional_context"] is None
        assert [item.category for item in ui_log["additional_context"]] == [
            "attachments"
        ]

    # --- turns that carry only attachments ------------------------------

    @pytest.mark.asyncio
    async def test_a_later_turn_with_no_text_still_reaches_the_model(
        self, workflow_with_project
    ):
        """`if goal:` used to drop the turn; an image alone is still a question."""
        workflow_with_project._additional_context = [attachment_envelope()]

        result = await self._later_turn(workflow_with_project, goal="")

        message = result.update["conversation_history"]["test_prompt"][0]
        assert image_blocks(message)[0]["base64"] == PNG_B64
        assert result.update["ui_chat_log"][-1]["message_type"] == MessageTypeEnum.USER

    @pytest.mark.asyncio
    async def test_a_later_turn_with_neither_text_nor_attachments_is_still_dropped(
        self, workflow_with_project
    ):
        workflow_with_project._additional_context = None

        result = await self._later_turn(workflow_with_project, goal="")

        assert "conversation_history" not in result.update
        assert "ui_chat_log" not in result.update

    # --- no attachments: byte-identical to before ------------------------

    def test_text_only_turns_keep_plain_string_content(self, workflow_with_project):
        message, ui_log = self._first_turn(workflow_with_project)

        assert message.content == "what is in this screenshot?"
        assert message.additional_kwargs["additional_context"] == [FILE_CONTEXT]
        assert ui_log["additional_context"] == [FILE_CONTEXT]

    def test_a_turn_with_no_context_at_all_is_unchanged(self, workflow_with_project):
        workflow_with_project._additional_context = None

        message, ui_log = self._first_turn(workflow_with_project)

        assert message.content == "what is in this screenshot?"
        assert message.additional_kwargs["additional_context"] is None
        assert ui_log["additional_context"] is None

    # --- validation ------------------------------------------------------

    @pytest.mark.parametrize(
        "envelope,expected",
        [
            (
                attachment_envelope(mime_type="application/pdf"),
                "unsupported media type 'application/pdf'",
            ),
            (attachment_envelope(data="not base64!!"), "is not valid base64 data"),
            (
                AdditionalContext(category="attachments", content="not json"),
                "invalid JSON content",
            ),
        ],
    )
    def test_a_bad_attachment_is_reported_with_a_visible_reason(
        self, workflow_with_project, envelope, expected
    ):
        """A generic failure would leave the user with no idea what to change."""
        workflow_with_project._additional_context = [envelope]

        state = workflow_with_project.get_workflow_state("look at this")

        notice = state["ui_chat_log"][-1]
        assert notice["status"] == ToolStatus.FAILURE
        assert re.search(expected, notice["content"])

    def test_a_bad_attachment_does_not_fail_the_session(self, workflow_with_project):
        """Raising here would reach `_handle_compile_and_run_exception`, which sets `ERROR` -> `FAILED` -> a `drop`
        event, so Rails would move the whole conversation to failed and the thread could not be continued.

        Losing a conversation over an oversized PNG is far too harsh.
        """
        workflow_with_project._additional_context = [
            attachment_envelope(mime_type="application/pdf")
        ]

        state = workflow_with_project.get_workflow_state("look at this")

        assert state["status"] != WorkflowStatusEnum.ERROR
        # The turn still goes to the model, so the user gets an answer rather than a
        # dead session.
        assert state["conversation_history"]["test_prompt"]

    def test_the_model_is_told_the_files_are_missing(self, workflow_with_project):
        """Dropping the files silently would leave the model answering "what is in this screenshot?" as though nothing
        had been sent, and it would guess."""
        workflow_with_project._additional_context = [
            attachment_envelope(mime_type="application/pdf")
        ]

        state = workflow_with_project.get_workflow_state("what is in this screenshot?")

        message = state["conversation_history"]["test_prompt"][0]
        text = " ".join(
            block["text"] for block in message.content if block["type"] == "text"
        )
        assert "could not be included" in text
        assert "unsupported media type" in text
        assert not image_blocks(message)

    @pytest.mark.asyncio
    async def test_a_bad_attachment_on_a_later_turn_is_also_non_fatal(
        self, workflow_with_project
    ):
        workflow_with_project._additional_context = [
            attachment_envelope(mime_type="application/pdf")
        ]

        result = await self._later_turn(workflow_with_project)

        assert result.update["status"] != WorkflowStatusEnum.ERROR
        assert "could not be attached" in result.update["ui_chat_log"][-1]["content"]

    @pytest.mark.asyncio
    async def test_an_attachments_only_turn_that_fails_still_answers_the_user(
        self, workflow_with_project
    ):
        """With no goal and no valid files there would otherwise be nothing to send, and the user would see their
        message vanish."""
        workflow_with_project._additional_context = [
            attachment_envelope(data="not base64!!")
        ]

        result = await self._later_turn(workflow_with_project, goal="")

        assert result.update["conversation_history"]["test_prompt"]
        assert "could not be attached" in result.update["ui_chat_log"][-1]["content"]

    @pytest.mark.parametrize("later_turn", [False, True])
    @pytest.mark.asyncio
    async def test_a_wholly_rejected_turn_leaves_no_empty_user_bubble(
        self, workflow_with_project, later_turn
    ):
        """The references name the attachments that survived, and on a rejection none did.

        With no text either, a user entry has nothing to render and the client draws an empty bubble -- the gap review
        found on the success path, arriving by another route. The notice that follows says what failed, so it carries
        the turn alone.
        """
        workflow_with_project._additional_context = [
            attachment_envelope(data="not base64!!")
        ]

        if later_turn:
            logs = (await self._later_turn(workflow_with_project, goal="")).update[
                "ui_chat_log"
            ]
        else:
            logs = workflow_with_project.get_workflow_state("")["ui_chat_log"]

        assert [entry["message_type"] for entry in logs] == [MessageTypeEnum.AGENT]
        assert "could not be attached" in logs[0]["content"]

    @pytest.mark.parametrize("later_turn", [False, True])
    @pytest.mark.asyncio
    async def test_a_rejected_turn_that_has_text_keeps_its_user_entry(
        self, workflow_with_project, later_turn
    ):
        """Only a turn with nothing to show is suppressed; the message itself is still the user's."""
        workflow_with_project._additional_context = [
            attachment_envelope(data="not base64!!")
        ]

        if later_turn:
            logs = (
                await self._later_turn(workflow_with_project, goal="look at this")
            ).update["ui_chat_log"]
        else:
            logs = workflow_with_project.get_workflow_state("look at this")[
                "ui_chat_log"
            ]

        assert logs[0]["message_type"] == MessageTypeEnum.USER
        assert logs[0]["content"] == "look at this"
        assert "could not be attached" in logs[-1]["content"]

    @pytest.mark.parametrize("later_turn", [False, True])
    @pytest.mark.asyncio
    async def test_ambient_context_does_not_resurrect_the_user_entry(
        self, workflow_with_project, later_turn
    ):
        """Ambient context rides along on every turn and is not something the user sent.

        The CLI attaches `os_information`, `agent_user_environment` and `user_rule` to each request, and the web client
        attaches the current page. Counting any of it as "worth showing" means the entry is never suppressed in real
        traffic, which is exactly how the first version of this fix passed its tests and still produced a blank bubble
        against the CLI.
        """
        workflow_with_project._additional_context = [
            *EXECUTOR_CONTEXT,
            attachment_envelope(data="not base64!!"),
        ]

        if later_turn:
            logs = (await self._later_turn(workflow_with_project, goal="")).update[
                "ui_chat_log"
            ]
        else:
            logs = workflow_with_project.get_workflow_state("")["ui_chat_log"]

        assert [entry["message_type"] for entry in logs] == [MessageTypeEnum.AGENT]

    def test_ambient_context_still_reaches_a_turn_that_is_shown(
        self, workflow_with_project
    ):
        """Suppression is about the empty entry, not about dropping context from a turn that has one."""
        workflow_with_project._additional_context = [
            FILE_CONTEXT,
            attachment_envelope(data="not base64!!"),
        ]

        logs = workflow_with_project.get_workflow_state("look at this")["ui_chat_log"]

        assert logs[0]["message_type"] == MessageTypeEnum.USER
        assert logs[0]["additional_context"] == [FILE_CONTEXT]

    def test_an_empty_turn_without_attachments_is_untouched(
        self, workflow_with_project
    ):
        """The suppression is scoped to rejections; an empty turn that never carried a file is a separate question."""
        workflow_with_project._additional_context = None

        logs = workflow_with_project.get_workflow_state("")["ui_chat_log"]

        assert [entry["message_type"] for entry in logs] == [MessageTypeEnum.USER]

    def test_a_rejected_payload_never_reaches_the_prompt_or_the_ui(
        self, workflow_with_project
    ):
        """Not parsing the envelope must not mean leaving it in the context list."""
        workflow_with_project._additional_context = [
            FILE_CONTEXT,
            attachment_envelope(mime_type="application/pdf"),
        ]

        state = workflow_with_project.get_workflow_state("look at this")

        assert PNG_B64 not in json.dumps(state["ui_chat_log"], default=str)
        message = state["conversation_history"]["test_prompt"][0]
        assert message.additional_kwargs["additional_context"] == [FILE_CONTEXT]

    # --- approval decisions carry no user message ------------------------

    @pytest.mark.asyncio
    async def test_attachments_sent_with_an_approval_are_dropped_loudly(
        self, workflow_with_approval
    ):
        """The approval branch builds no HumanMessage, so there is nothing to attach to.

        Warn rather than fail silently.
        """
        workflow_with_approval._additional_context = [attachment_envelope()]

        with patch(
            "duo_workflow_service.workflows.chat.workflow.logger"
        ) as mock_logger:
            result = await self._later_turn(workflow_with_approval, goal="")

        assert result.goto == "run_tools"
        assert "conversation_history" not in result.update
        mock_logger.warning.assert_called_once_with(
            "Discarding attachments sent alongside a tool approval decision",
            workflow_id="1234",
            count=1,
        )

        # Loudly means to the user, not just to the logs.
        (notice,) = result.update["ui_chat_log"]
        assert notice["status"] == ToolStatus.FAILURE
        assert "could not be sent" in notice["content"]

    @pytest.mark.asyncio
    async def test_the_approved_tool_still_runs_when_an_attachment_is_malformed(
        self, workflow_with_approval
    ):
        """Validating a payload we are about to discard would fail an approval the user already gave."""
        workflow_with_approval._additional_context = [
            attachment_envelope(mime_type="application/pdf")
        ]

        result = await self._later_turn(workflow_with_approval, goal="")

        assert result.goto == "run_tools"
        assert "could not be sent" in result.update["ui_chat_log"][-1]["content"]

    @pytest.mark.asyncio
    async def test_a_malformed_envelope_never_reaches_the_prompt_on_a_decision_turn(
        self, workflow_with_approval
    ):
        """Skipping the parse must not mean skipping the removal: an envelope left in the
        list would render its base64 into the prompt."""
        workflow_with_approval._approval = MagicMock()
        workflow_with_approval._approval.WhichOneof.return_value = "rejection"
        workflow_with_approval._approval.rejection.message = "no"
        workflow_with_approval._additional_context = [
            FILE_CONTEXT,
            attachment_envelope(data="not base64!!"),
        ]

        result = await self._later_turn(workflow_with_approval, goal="")

        assert PNG_B64 not in json.dumps(result.update, default=str)
        user_entry = result.update["ui_chat_log"][0]
        assert user_entry["additional_context"] == [FILE_CONTEXT]

    @pytest.mark.asyncio
    async def test_a_dropped_attachment_is_not_named_in_the_ui_chat_log(
        self, workflow_with_approval
    ):
        """A rejection builds a user message, so it produces a UI log entry -- but the attachments were still discarded.

        Naming a file the model never saw would tell the user it was delivered.
        """
        workflow_with_approval._approval = MagicMock()
        workflow_with_approval._approval.WhichOneof.return_value = "rejection"
        workflow_with_approval._approval.rejection.message = "no, use this instead"
        workflow_with_approval._additional_context = [attachment_envelope()]

        result = await self._later_turn(workflow_with_approval, goal="")

        # The user message is first; the discard notice follows it.
        ui_context = result.update["ui_chat_log"][0]["additional_context"]
        assert not [
            item for item in (ui_context or []) if item.category == "attachments"
        ]
        assert "could not be sent" in result.update["ui_chat_log"][-1]["content"]


class TestChatAttachmentsNotAllowed:
    """Attachments the workflow's top-level group has not allowed are refused outright."""

    @pytest.fixture(name="workflow_with_attachment")
    def workflow_with_attachment_fixture(self, workflow_with_project, request):
        workflow_with_project._workflow_config = {
            **workflow_with_project._workflow_config,
            **request.param,
        }
        workflow_with_project._additional_context = [
            FILE_CONTEXT,
            attachment_envelope(),
        ]
        return workflow_with_project

    @pytest.mark.parametrize(
        "workflow_with_attachment",
        [
            pytest.param({"file_attachments_allowed": False}, id="not_allowed"),
            pytest.param({}, id="setting_missing"),
        ],
        indirect=True,
    )
    def test_first_turn_raises(self, workflow_with_attachment):
        with pytest.raises(AttachmentsNotAllowedError):
            workflow_with_attachment.get_workflow_state("what is in this screenshot?")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "workflow_with_attachment",
        [
            pytest.param({"file_attachments_allowed": False}, id="not_allowed"),
            pytest.param({}, id="setting_missing"),
        ],
        indirect=True,
    )
    async def test_later_turn_raises(self, workflow_with_attachment):
        with pytest.raises(AttachmentsNotAllowedError):
            await workflow_with_attachment.get_graph_input(
                "what is in this screenshot?",
                WorkflowStatusEventEnum.RESUME,
                EXISTING_CHECKPOINT,
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_duo_workflow_service_container")
    async def test_the_rejection_reason_is_shown_to_the_user(
        self, workflow_with_project
    ):
        """The specific reason reaches the transcript rather than the generic error message."""
        notifier = AsyncMock()
        workflow_with_project.checkpoint_notifier = notifier
        error = AttachmentsNotAllowedError(
            "File attachments are not allowed for this session."
        )

        with pytest.raises(TraceableException) as exc_info:
            await workflow_with_project._handle_compile_and_run_exception(
                error, AsyncMock(), {}
            )

        assert exc_info.value.original_exception is error
        state = notifier.send_event.call_args.kwargs["state"]
        assert state["status"] == WorkflowStatusEnum.ERROR
        (entry,) = state["ui_chat_log"]
        assert entry["content"] == "File attachments are not allowed for this session."
        assert entry["status"] == ToolStatus.FAILURE

    def test_a_turn_without_attachments_is_unaffected(self, workflow_with_project):
        workflow_with_project._workflow_config = {
            **workflow_with_project._workflow_config,
            "file_attachments_allowed": False,
        }
        workflow_with_project._additional_context = [FILE_CONTEXT]

        state = workflow_with_project.get_workflow_state("explain this file")

        message = state["conversation_history"]["test_prompt"][0]
        assert message.additional_kwargs["additional_context"] == [FILE_CONTEXT]


FLOW_COMMAND_CONTEXT = AdditionalContext(
    category=CHAT_COMMAND_CATEGORY,
    content=json.dumps(
        {
            "command": "flow",
            "ai_catalog_item_consumer_id": 42,
            "goal": "check the auth module",
        }
    ),
    metadata={},
)

USER_FILE_CONTEXT = AdditionalContext(
    category="file", id="f", content="test content", metadata={}
)


@pytest.fixture(name="workflow_with_flow_command")
def workflow_with_flow_command_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container: containers.Container,
    mock_chat_agent: ChatAgent,
    user: CloudConnectorUser,
    mock_tools_registry: Mock,
    workflow_id: str,
    flow_type: GLReportingEventContext,
):
    workflow = Workflow(
        workflow_id=workflow_id,
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        additional_context=[FLOW_COMMAND_CONTEXT, USER_FILE_CONTEXT],
    )
    workflow._project = None
    workflow._namespace = None
    workflow._http_client = MagicMock()
    mock_chat_agent.tools_registry = mock_tools_registry
    workflow._agent = mock_chat_agent
    return workflow


EXPECTED_FLOW_TOOL_ARGS = {
    "flow": {
        "name": "catalog_flow",
        "ai_catalog_item_consumer_id": 42,
        "goal": "check the auth module",
    }
}


def assert_forces_the_flow_tool(messages):
    """The turn is a user message answered by a fixed, client-chosen tool call."""
    human, ai = messages

    assert isinstance(human, HumanMessage)
    # Ordering matters: reversed, ChatAgent cancels the call as abandoned.
    assert isinstance(ai, AIMessage)

    (tool_call,) = ai.tool_calls
    assert tool_call["name"] == "start_flow"
    assert tool_call["args"] == EXPECTED_FLOW_TOOL_ARGS
    assert tool_call["id"]


@pytest.mark.asyncio
async def test_flow_command_forces_a_tool_call_on_a_new_thread(
    workflow_with_flow_command,
):
    result = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module", WorkflowStatusEventEnum.START, None
    )

    assert_forces_the_flow_tool(result["conversation_history"]["test_prompt"])


@pytest.mark.asyncio
async def test_flow_command_forces_a_tool_call_on_a_later_turn(
    workflow_with_flow_command,
):
    result = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module",
        WorkflowStatusEventEnum.RESUME,
        EXISTING_CHECKPOINT,
    )

    assert result.goto == "run_tools"
    assert_forces_the_flow_tool(result.update["conversation_history"]["test_prompt"])


@pytest.mark.asyncio
async def test_flow_command_with_no_message_text_still_forces_the_tool_on_a_later_turn(
    workflow_with_flow_command,
):
    """A bare ``/flow:<name>`` has nothing to say beyond the tool call it forces."""
    result = await workflow_with_flow_command.get_graph_input(
        "", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "run_tools"
    assert_forces_the_flow_tool(result.update["conversation_history"]["test_prompt"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_event",
    [WorkflowStatusEventEnum.START, WorkflowStatusEventEnum.RESUME],
    ids=["new_thread", "later_turn"],
)
async def test_flow_command_envelope_is_kept_out_of_the_prompt_and_transcript(
    status_event, workflow_with_flow_command
):
    """The envelope is machine addressing, not something the user supplied."""
    later_turn = status_event == WorkflowStatusEventEnum.RESUME
    result = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module",
        status_event,
        EXISTING_CHECKPOINT if later_turn else None,
    )
    update = result.update if later_turn else result

    human = update["conversation_history"]["test_prompt"][0]
    assert human.additional_kwargs["additional_context"] == [USER_FILE_CONTEXT]
    assert update["ui_chat_log"][-1]["additional_context"] == [USER_FILE_CONTEXT]


@pytest.mark.asyncio
async def test_a_malformed_flow_command_envelope_is_still_kept_out_of_the_transcript(
    mock_duo_workflow_service_container,  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_chat_agent,
    user,
    mock_tools_registry,
    workflow_id,
    flow_type,
):
    """Rails cannot serialise the category, so a persisted envelope breaks reading the session back.

    A malformed one is the case that most needs removing, because there is no forced tool call to signal that a command
    was involved at all.
    """
    workflow = Workflow(
        workflow_id=workflow_id,
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        additional_context=[
            AdditionalContext(
                category=CHAT_COMMAND_CATEGORY, content="not json at all", metadata={}
            ),
            USER_FILE_CONTEXT,
        ],
    )
    workflow._project = None
    workflow._namespace = None
    workflow._http_client = MagicMock()
    mock_chat_agent.tools_registry = mock_tools_registry
    workflow._agent = mock_chat_agent

    assert workflow._forced_tool_call is None

    result = await workflow.get_graph_input(
        "/flow:security-scan go", WorkflowStatusEventEnum.START, None
    )

    assert result["ui_chat_log"][-1]["additional_context"] == [USER_FILE_CONTEXT]
    assert result["conversation_history"]["test_prompt"][0].additional_kwargs[
        "additional_context"
    ] == [USER_FILE_CONTEXT]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "additional_context",
    [None, [], [FLOW_COMMAND_CONTEXT]],
    ids=["null", "empty", "envelope-only"],
)
async def test_absent_additional_context_stays_absent(
    mock_duo_workflow_service_container,  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_chat_agent,
    user,
    mock_tools_registry,
    workflow_id,
    flow_type,
    additional_context,
):
    """Stripping the envelope must not turn absence into an empty list.

    ``with_attachment_references`` distinguishes ``None`` from ``[]``, and ``_turn_context`` normalises an emptied list
    back to ``None``, so reporting ``[]`` here would change what every workflow puts in its transcript and chat log —
    not just one carrying a flow command.
    """
    workflow = Workflow(
        workflow_id=workflow_id,
        workflow_metadata={},
        workflow_type=flow_type,
        user=user,
        additional_context=additional_context,
    )
    workflow._project = None
    workflow._namespace = None
    workflow._http_client = MagicMock()
    mock_chat_agent.tools_registry = mock_tools_registry
    workflow._agent = mock_chat_agent

    assert workflow._additional_context is None

    result = await workflow.get_graph_input(
        "/flow:security-scan go", WorkflowStatusEventEnum.START, None
    )

    assert result["ui_chat_log"][-1]["additional_context"] is None
    assert (
        result["conversation_history"]["test_prompt"][0].additional_kwargs[
            "additional_context"
        ]
        is None
    )


@pytest.mark.asyncio
async def test_an_ordinary_turn_still_goes_to_the_agent(workflow_with_project):
    result = await workflow_with_project.get_graph_input(
        "what does this do?", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    assert result.goto == "agent"
    (message,) = result.update["conversation_history"]["test_prompt"]
    assert isinstance(message, HumanMessage)


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([HumanMessage(content="hi")], Routes.CONTINUE),
        ([AIMessage(content="hello")], Routes.CONTINUE),
        ([], Routes.CONTINUE),
        (
            [
                HumanMessage(content="hi"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "start_flow",
                            "args": {},
                            "id": "c1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ],
            Routes.TOOL_USE,
        ),
    ],
    ids=["user_turn", "agent_reply", "no_history", "forced_tool_call"],
)
def test_entry_route(history, expected, workflow_with_project):
    state = ChatWorkflowState(conversation_history={"test_prompt": history})

    assert workflow_with_project._entry_route(state) == expected


def forced_turn(tool_name="start_flow"):
    """A user message answered by a tool call the client chose."""
    return [
        HumanMessage(content="/flow:sushi-flow"),
        AIMessage(
            content="",
            id=forced_tool_call_message_id(),
            tool_calls=[
                {"name": tool_name, "args": {}, "id": "c1", "type": "tool_call"}
            ],
        ),
        ToolMessage(content="{}", tool_call_id="c1", name=tool_name),
    ]


def model_authored_turn(tool_name="gitlab_list_duo_agents_and_flows"):
    """The same shape, for a tool call the model chose itself."""
    return [
        HumanMessage(content="which flows can I run?"),
        AIMessage(
            content="Let me look.",
            id="lc_run--01a0d910",
            tool_calls=[
                {"name": tool_name, "args": {}, "id": "c2", "type": "tool_call"}
            ],
        ),
        ToolMessage(content="{}", tool_call_id="c2", name=tool_name),
    ]


def tool_card(tool_call_id, status=ToolStatus.SUCCESS, tool_name="start_flow"):
    """The chat log entry ToolsExecutor writes for a call that ran.

    `message_id` is the tool call's id, as `_create_tool_ui_chat_log` sets it, since that is what the router matches
    on. A call that never ran gets no entry at all, which is modelled by leaving it out rather than by passing a
    status.
    """
    return UiChatLog(
        message_type=MessageTypeEnum.TOOL,
        message_sub_type=tool_name,
        content="Started flow sushi-flow",
        timestamp="2026-09-29T18:30:34Z",
        status=status,
        correlation_id=None,
        tool_info=None,
        additional_context=None,
        message_id=tool_call_id,
    )


@pytest.mark.parametrize(
    ("history", "cards", "expected"),
    [
        (forced_turn(), [tool_card("c1")], Routes.STOP),
        (model_authored_turn(), [tool_card("c2")], Routes.CONTINUE),
        ([], [], Routes.CONTINUE),
        (
            forced_turn() + model_authored_turn(),
            [tool_card("c1"), tool_card("c2")],
            Routes.CONTINUE,
        ),
        (
            model_authored_turn() + forced_turn(),
            [tool_card("c2"), tool_card("c1")],
            Routes.STOP,
        ),
    ],
    ids=[
        "forced_call",
        "model_authored_call",
        "no_history",
        "forced_call_in_an_earlier_turn",
        "forced_call_after_an_ordinary_turn",
    ],
)
def test_post_tools_route(history, cards, expected, workflow_with_project):
    """Forced-ness is a property of the turn, not of the session.

    A session whose first turn was a command must still reach the model on every turn after it -- hence the
    earlier-turn case, which is the whole reason this reads the history rather than the workflow's
    ``_forced_tool_call``.

    The chat log accumulates across a thread, so the last two cases carry both turns' cards. The router has to pick
    out the one belonging to the call it is routing on, which is why it matches ids rather than reading the newest
    entry.
    """
    state = ChatWorkflowState(
        conversation_history={"test_prompt": history}, ui_chat_log=cards
    )

    assert workflow_with_project._post_tools_route(state) == expected


@pytest.mark.parametrize(
    "cards",
    [
        [],
        [tool_card("c1", status=ToolStatus.FAILURE)],
        [tool_card("c1", status=ToolStatus.TIMED_OUT)],
        [tool_card("c9")],
    ],
    ids=[
        "the_tool_never_ran",
        "the_call_failed",
        "the_call_timed_out",
        "a_card_for_a_different_call",
    ],
)
def test_a_forced_call_that_did_not_succeed_still_reaches_the_agent(
    cards, workflow_with_project
):
    """Only a command that did the thing ends the turn. Anything less, the model gets to speak.

    A failure ends up here because ending the turn on one leaves the user holding an error they cannot act on -- for a
    timeout, a card reading "Tool call failed: ToolException" -- with retyping the command their only move. Handed
    back, the model can say what went wrong and offer to run the tool itself, which is an approval prompt away from
    working.

    A tool that never ran arrives by the same route, by writing no card at all: ToolsExecutor answers an unknown tool
    with "Tool ... not found" and `continue`s before building a chat log entry. Reachable in production when a
    governance deny rule strips the tool.
    """
    state = ChatWorkflowState(
        conversation_history={"test_prompt": forced_turn()}, ui_chat_log=cards
    )

    assert workflow_with_project._post_tools_route(state) == Routes.CONTINUE


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (WorkflowStatusEnum.NOT_STARTED, {"status": WorkflowStatusEnum.INPUT_REQUIRED}),
        (WorkflowStatusEnum.EXECUTION, {"status": WorkflowStatusEnum.INPUT_REQUIRED}),
        (WorkflowStatusEnum.ERROR, {}),
    ],
    ids=["fresh_thread", "resumed_turn", "already_failed"],
)
def test_forced_call_complete_settles_the_status(
    status, expected, workflow_with_project
):
    """Skipping the agent means writing the status it would have written.

    Without it the checkpoint lands on CREATED or RUNNING, neither of which maps to a Rails status event, and the
    session sits `running` until the stuck-workflow reaper fails it. Both statuses a turn can start from are covered,
    since those are the only two that reach here today.

    ERROR is the case that cannot happen yet: nothing on the path writes it. Covered so that if something starts to,
    a failed command is not reported to Rails as a turn waiting on the user.
    """
    state = ChatWorkflowState(conversation_history={"test_prompt": []}, status=status)

    assert workflow_with_project._forced_call_complete(state) == expected


def compile_graph_recording_visited_nodes(
    workflow,
    mock_tools_executor,
    mock_create_agent,
    agent_replies=(),
    tool_names=("start_flow", "gitlab_list_duo_agents_and_flows"),
    card_status=ToolStatus.SUCCESS,
):
    """Compile the real graph with both nodes replaced by recorders.

    _compile builds its own agent, so the recorder has to be installed at create_agent rather than on the fixture's
    agent.

    The tools recorder answers each call with a ToolMessage and a chat log card, as the real node does, so the routing
    that follows it is exercised on a realistic state rather than on one the router cannot read. `tools_run` names
    every tool executed, across every turn on the thread.

    `tool_names` is the toolset: a call for anything outside it gets the not-found answer and, as in ToolsExecutor, no
    card. `card_status` sets the status on the cards for calls that did run, so a test can make the tool fail.

    `agent_replies` scripts what the model says, for tests that care; it falls back to a reply with no tool calls,
    which ends the turn.
    """
    visited = []
    tools_run = []
    scripted = iter(agent_replies)

    async def run_agent(state):
        visited.append("agent")
        reply = next(scripted, AIMessage(content="done"))
        # Stores the limit for the response the way ChatAgent does.
        max_tool_calls = (
            tool_calls_to_run(state.get("tool_call_budget"))
            if is_feature_enabled(FeatureFlag.DUO_CHAT_TOOL_CALL_LIMITS)
            else None
        )
        return {
            "conversation_history": {"test_prompt": [reply]},
            "max_tool_calls": max_tool_calls,
        }

    async def run_tools(state, max_tool_calls=None, skipped_tool_call_notice=None):
        visited.append("run_tools")
        last_message = state["conversation_history"]["test_prompt"][-1]
        results = []
        cards = []
        for index, tool_call in enumerate(getattr(last_message, "tool_calls", [])):
            if max_tool_calls is not None and index >= max_tool_calls:
                results.append(
                    ToolMessage(
                        content=skipped_tool_call_notice
                        or SKIPPED_TOOL_CALL_TEMPLATE.format(
                            max_tool_calls=max_tool_calls
                        ),
                        tool_call_id=tool_call["id"],
                    )
                )
                continue

            tools_run.append(tool_call["name"])

            if tool_call["name"] not in tool_names:
                # The not-found branch answers and moves on before building a card.
                results.append(
                    ToolMessage(
                        content=f"Tool {tool_call['name']} not found",
                        tool_call_id=tool_call["id"],
                        name=tool_call["name"],
                    )
                )
                continue

            results.append(
                ToolMessage(
                    content=json.dumps({"status": "started", "workflow_id": 8688507}),
                    tool_call_id=tool_call["id"],
                    name=tool_call["name"],
                )
            )
            cards.append(
                tool_card(
                    tool_call["id"],
                    status=card_status,
                    tool_name=tool_call["name"],
                )
            )
        # The shape ToolsExecutor.run returns: one update per result, then a Command.
        return [
            {"conversation_history": {"test_prompt": results}},
            Command(
                update={"ui_chat_log": cards, "status": WorkflowStatusEnum.EXECUTION}
            ),
        ]

    agent = MagicMock()
    agent.name = "test_prompt"
    agent.run = run_agent
    mock_create_agent.return_value = agent
    mock_tools_executor.return_value.run = run_tools

    toolset = MagicMock(bindable=[])

    tools_registry = MagicMock()
    tools_registry.toolset.return_value = toolset

    return (
        workflow._compile("goal", tools_registry, MemorySaver()),
        visited,
        tools_run,
    )


async def drain(graph, graph_input, thread_id):
    async for _ in graph.astream(
        graph_input,
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 5},
    ):
        pass
    return await graph.aget_state({"configurable": {"thread_id": thread_id}})


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_flow_command_runs_the_tool_and_ends_the_turn(
    mock_tools_executor, mock_create_agent, workflow_with_flow_command
):
    """A new thread cannot be entered with a Command, so entry routes on state.

    LangGraph only treats a Command as input when a prior checkpoint exists, so the forced call is seeded into the
    conversation and the entry router picks it up instead.

    The turn then ends at the tool. Handing control to the model would spend a turn re-deriving what the tool has
    already done -- in production, a `gitlab_list_duo_agents_and_flows` lookup for an id the forced call already
    carried -- and would narrate the result as though the model had chosen it.
    """
    graph, visited, tools_run = compile_graph_recording_visited_nodes(
        workflow_with_flow_command, mock_tools_executor, mock_create_agent
    )
    graph_input = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module", WorkflowStatusEventEnum.START, None
    )

    state = await drain(graph, graph_input, "t1")

    assert visited == ["run_tools"]
    assert tools_run == ["start_flow"]
    # The status the agent would have written, written without it.
    assert state.values["status"] == WorkflowStatusEnum.INPUT_REQUIRED
    assert state.next == ()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_flow_command_cannot_start_a_second_flow(
    mock_tools_executor, mock_create_agent, workflow_with_flow_command
):
    """One command, one flow session.

    Before this the model ran on after the forced call and, having just looked the flow up, was one judgement call away
    from starting it again -- two sessions, double the CI minutes, and duplicate comments on real issues and merge
    requests. The scripted model here makes exactly that call, so the guarantee has to be structural: it holds because
    the model is never asked, not because it chose well.
    """
    graph, _visited, tools_run = compile_graph_recording_visited_nodes(
        workflow_with_flow_command,
        mock_tools_executor,
        mock_create_agent,
        agent_replies=[
            AIMessage(
                content="Let me start that flow.",
                id="lc_run--01a0d910",
                tool_calls=[
                    {
                        "name": "start_flow",
                        "args": EXPECTED_FLOW_TOOL_ARGS,
                        "id": "c9",
                        "type": "tool_call",
                    }
                ],
            )
        ],
    )
    graph_input = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module", WorkflowStatusEventEnum.START, None
    )

    await drain(graph, graph_input, "t3")

    assert tools_run.count("start_flow") == 1


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_flow_command_for_an_unavailable_tool_still_gets_an_answer(
    mock_tools_executor, mock_create_agent, workflow_with_flow_command
):
    """Shape taken from a real session: workflow 79, goal `/flow:test-flow hello you`.

    Its checkpoint runs HumanMessage -> forced AIMessage -> ToolMessage("Tool start_flow not found") -> the model
    explaining. `start_flow` was absent from the toolset, and the not-found branch of ToolsExecutor writes no chat log
    entry, so the model's turn was the only thing the user saw. Ending the turn at the tool would have shown them
    nothing whatsoever.
    """
    graph, visited, _tools_run = compile_graph_recording_visited_nodes(
        workflow_with_flow_command,
        mock_tools_executor,
        mock_create_agent,
        tool_names=("read_file",),
    )
    graph_input = await workflow_with_flow_command.get_graph_input(
        "/flow:test-flow hello you", WorkflowStatusEventEnum.START, None
    )

    state = await drain(graph, graph_input, "t6")

    assert visited == ["run_tools", "agent"]
    assert state.next == ()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_flow_command_whose_tool_failed_still_gets_an_answer(
    mock_tools_executor, mock_create_agent, workflow_with_flow_command
):
    """A failed command is a dead end if the turn ends on it.

    Found in review: a `start_flow` that timed out left the card reading "Tool call failed: ToolException" and the
    session over, with retyping the command the only way on. Before this routing existed the model took the failure
    and offered to start the flow itself, which the user could approve. That path is kept: only a call that did the
    thing ends the turn.
    """
    graph, visited, _tools_run = compile_graph_recording_visited_nodes(
        workflow_with_flow_command,
        mock_tools_executor,
        mock_create_agent,
        card_status=ToolStatus.FAILURE,
    )
    graph_input = await workflow_with_flow_command.get_graph_input(
        "/flow:security-scan check the auth module", WorkflowStatusEventEnum.START, None
    )

    state = await drain(graph, graph_input, "t7")

    assert visited == ["run_tools", "agent"]
    assert state.next == ()


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_the_turn_after_a_flow_command_still_reaches_the_agent(
    mock_tools_executor, mock_create_agent, workflow_with_flow_command
):
    """Suppression lasts one turn.

    The forced call is parsed once per session, so anything keyed off that would mute the model for the rest of the
    conversation -- the user's next question would go unanswered.
    """
    graph, visited, _tools_run = compile_graph_recording_visited_nodes(
        workflow_with_flow_command, mock_tools_executor, mock_create_agent
    )
    await drain(
        graph,
        await workflow_with_flow_command.get_graph_input(
            "/flow:sushi-flow", WorkflowStatusEventEnum.START, None
        ),
        "t4",
    )
    visited.clear()

    # The follow-up carries no command envelope, as a plain message does not.
    workflow_with_flow_command._forced_tool_call = None
    follow_up = await workflow_with_flow_command.get_graph_input(
        "what did that do?", WorkflowStatusEventEnum.RESUME, EXISTING_CHECKPOINT
    )

    await drain(graph, follow_up, "t4")

    assert visited == ["agent"]


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_compiled_graph_enters_at_the_agent_for_an_ordinary_turn(
    mock_tools_executor, mock_create_agent, workflow_with_project
):
    graph, visited, _tools_run = compile_graph_recording_visited_nodes(
        workflow_with_project, mock_tools_executor, mock_create_agent
    )
    graph_input = await workflow_with_project.get_graph_input(
        "what does this do?", WorkflowStatusEventEnum.START, None
    )

    await drain(graph, graph_input, "t2")

    assert visited == ["agent"]


@pytest.mark.asyncio
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_tool_the_model_chose_still_returns_to_it(
    mock_tools_executor, mock_create_agent, workflow_with_project
):
    """The ordinary loop is untouched: only a client-forced call ends the turn at the tool."""
    graph, visited, _tools_run = compile_graph_recording_visited_nodes(
        workflow_with_project, mock_tools_executor, mock_create_agent
    )

    state = await drain(
        graph,
        ChatWorkflowState(
            plan={"steps": []},
            status=WorkflowStatusEnum.EXECUTION,
            conversation_history={"test_prompt": model_authored_turn()[:2]},
            ui_chat_log=[],
            last_human_input=None,
            goal="which flows can I run?",
            project=None,
            namespace=None,
            approval=None,
            preapproved_tools=[],
            denied_tools=[],
        ),
        "t5",
    )

    assert visited == ["run_tools", "agent"]
    assert state.next == ()


@pytest.fixture(name="tool_call_limits_enabled")
def tool_call_limits_enabled_fixture():
    token = current_feature_flag_context.set(
        {FeatureFlag.DUO_CHAT_TOOL_CALL_LIMITS.value}
    )
    yield
    current_feature_flag_context.reset(token)


def tool_calling_reply(reply_id, call_count=1):
    return AIMessage(
        content="",
        id=f"reply-{reply_id}",
        tool_calls=[
            {
                "name": "gitlab_list_duo_agents_and_flows",
                "args": {},
                "id": f"call-{reply_id}-{index}",
                "type": "tool_call",
            }
            for index in range(call_count)
        ],
    )


def model_that_never_stops_calling_tools():
    reply_id = 0
    while True:
        reply_id += 1
        yield tool_calling_reply(reply_id)


async def drain_within_recursion_limit(graph, workflow, graph_input, thread_id):
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": workflow._recursion_limit(),
    }
    async for _ in graph.astream(graph_input, config=config):
        pass
    return await graph.aget_state(config)


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_limits_enabled")
@patch("duo_workflow_service.entities.state.MAX_TOOL_CALLS_PER_MODEL_CALL", 3)
@patch("duo_workflow_service.entities.state.MAX_TOOL_CALLS_PER_USER_MESSAGE", 10)
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_skipped_tool_calls_do_not_spend_the_user_message_budget(
    mock_tools_executor, mock_create_agent, workflow_with_project
):
    graph, _visited, tools_run = compile_graph_recording_visited_nodes(
        workflow_with_project,
        mock_tools_executor,
        mock_create_agent,
        agent_replies=[
            tool_calling_reply("first", call_count=8),
            tool_calling_reply("second", call_count=3),
            tool_calling_reply("third", call_count=3),
        ],
    )
    graph_input = await workflow_with_project.get_graph_input(
        "summarize issues 1 to 8", WorkflowStatusEventEnum.START, None
    )

    state = await drain_within_recursion_limit(
        graph, workflow_with_project, graph_input, "budget-skipped"
    )

    assert len(tools_run) == 9
    assert state.values["tool_call_budget"] == {"used": 9, "wrap_up_notices": 0}


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_limits_enabled")
@patch("duo_workflow_service.entities.state.MAX_TOOL_CALLS_PER_USER_MESSAGE", 3)
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_model_call_past_the_user_message_limit_runs_only_what_is_left(
    mock_tools_executor, mock_create_agent, workflow_with_project
):
    graph, visited, tools_run = compile_graph_recording_visited_nodes(
        workflow_with_project,
        mock_tools_executor,
        mock_create_agent,
        agent_replies=[tool_calling_reply("many", call_count=5)],
    )
    graph_input = await workflow_with_project.get_graph_input(
        "list my flows", WorkflowStatusEventEnum.START, None
    )

    state = await drain_within_recursion_limit(
        graph, workflow_with_project, graph_input, "budget-2"
    )

    assert visited == ["agent", "run_tools", "agent"]
    assert len(tools_run) == 3
    history = state.values["conversation_history"]["test_prompt"]
    assert [message.content for message in history[-3:-1]] == [
        TOOL_CALL_WRAP_UP_NOTICE,
        TOOL_CALL_WRAP_UP_NOTICE,
    ]
    assert state.values["tool_call_budget"] == {"used": 3, "wrap_up_notices": 1}
    assert state.next == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_limits_enabled")
@patch("duo_workflow_service.entities.state.MAX_TOOL_CALLS_PER_USER_MESSAGE", 3)
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.ToolsExecutor")
async def test_a_model_that_never_stops_calling_tools_ends_its_answer(
    mock_tools_executor, mock_create_agent, workflow_with_project
):
    graph, visited, tools_run = compile_graph_recording_visited_nodes(
        workflow_with_project,
        mock_tools_executor,
        mock_create_agent,
        agent_replies=model_that_never_stops_calling_tools(),
    )
    graph_input = await workflow_with_project.get_graph_input(
        "list my flows", WorkflowStatusEventEnum.START, None
    )

    state = await drain_within_recursion_limit(
        graph, workflow_with_project, graph_input, "budget-3"
    )

    assert len(tools_run) == 3
    assert visited == ["agent", "run_tools"] * 5
    assert state.values["tool_call_budget"] == {"used": 3, "wrap_up_notices": 2}
    assert state.values["status"] == WorkflowStatusEnum.INPUT_REQUIRED
    last_message = state.values["conversation_history"]["test_prompt"][-1]
    assert last_message.content == TOOL_CALL_LIMIT_REACHED_REPLY
    assert state.values["ui_chat_log"][-1]["content"] == TOOL_CALL_LIMIT_REACHED_REPLY
    assert state.next == ()


def test_tool_call_limit_reached_leaves_a_failed_turn_alone(workflow_with_project):
    """Overwriting ERROR with INPUT_REQUIRED would report a failed turn to Rails as one waiting on the user."""
    workflow_with_project._agent = MagicMock()
    workflow_with_project._agent.name = "test_prompt"
    state = ChatWorkflowState(
        conversation_history={"test_prompt": []}, status=WorkflowStatusEnum.ERROR
    )

    assert workflow_with_project._tool_call_limit_reached(state) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "max_tool_calls",
        "requested",
        "used",
        "wrap_up_notices",
        "expected_kwargs",
        "expected_metric_calls",
    ),
    [
        (
            2,
            3,
            0,
            0,
            {"max_tool_calls": 2, "skipped_tool_call_notice": None},
            0,
        ),
        (
            1,
            3,
            9,
            0,
            {
                "max_tool_calls": 1,
                "skipped_tool_call_notice": TOOL_CALL_WRAP_UP_NOTICE,
            },
            1,
        ),
        (
            2,
            3,
            8,
            0,
            {
                "max_tool_calls": 2,
                "skipped_tool_call_notice": TOOL_CALL_WRAP_UP_NOTICE,
            },
            1,
        ),
        (
            0,
            1,
            10,
            1,
            {
                "max_tool_calls": 0,
                "skipped_tool_call_notice": TOOL_CALL_WRAP_UP_NOTICE,
            },
            0,
        ),
        (None, 3, 0, 0, {}, 0),
    ],
    ids=[
        "over_model_call_limit",
        "budget_runs_out",
        "budget_runs_out_at_the_model_call_limit",
        "budget_already_out",
        "no_limit",
    ],
)
@patch("duo_workflow_service.entities.state.MAX_TOOL_CALLS_PER_USER_MESSAGE", 10)
@patch("duo_workflow_service.workflows.chat.workflow.duo_workflow_metrics")
async def test_run_tools_applies_the_limit_stored_for_the_response(
    mock_metrics,
    workflow_with_project,
    max_tool_calls,
    requested,
    used,
    wrap_up_notices,
    expected_kwargs,
    expected_metric_calls,
):
    """The stored limit applies with the flag off too, so turning it off after an approval cannot run more calls."""
    workflow_with_project._agent = MagicMock()
    workflow_with_project._agent.name = "test_prompt"
    workflow_with_project._tools_executor = MagicMock(run=AsyncMock(return_value=[]))
    state = ChatWorkflowState(
        conversation_history={
            "test_prompt": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {}, "id": f"call-{index}"}
                        for index in range(requested)
                    ],
                )
            ]
        },
        max_tool_calls=max_tool_calls,
        tool_call_budget={"used": used, "wrap_up_notices": wrap_up_notices},
    )

    await workflow_with_project._run_tools(state)

    workflow_with_project._tools_executor.run.assert_awaited_once_with(
        state, **expected_kwargs
    )
    assert (
        mock_metrics.count_chat_tool_call_budget_exhausted.call_args_list
        == [call(flow_type=workflow_with_project._workflow_type.value)]
        * expected_metric_calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "expected_entity"),
    [
        ({"project": {"id": 7}, "namespace": {"id": 3}}, (7, "Project")),
        ({"project": None, "namespace": {"id": 3}}, (3, "Namespace")),
    ],
    ids=["project", "namespace"],
)
@patch("duo_workflow_service.workflows.chat.workflow.duo_workflow_metrics")
async def test_running_out_of_the_tool_call_budget_logs_a_security_event(
    _mock_metrics, workflow_with_project, scope, expected_entity
):
    workflow_with_project._agent = MagicMock()
    workflow_with_project._agent.name = "test_prompt"
    workflow_with_project._tools_executor = MagicMock(run=AsyncMock(return_value=[]))
    state = ChatWorkflowState(
        conversation_history={
            "test_prompt": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {}, "id": f"call-{index}"}
                        for index in range(2)
                    ],
                )
            ]
        },
        max_tool_calls=1,
        tool_call_budget={"used": 999, "wrap_up_notices": 0},
        **scope,
    )

    workflow_with_project._user = CloudConnectorUser(
        authenticated=True, global_user_id="user-1"
    )

    with capture_logs() as cap_logs:
        await workflow_with_project._run_tools(state)

    events = [log for log in cap_logs if log.get("event_type")]
    assert events == [
        {
            "event": "Chat tool call budget exhausted",
            "log_level": "warning",
            "event_type": "security.rate_limit.block",
            "author_id": "user-1",
            "entity_id": expected_entity[0],
            "entity_type": expected_entity[1],
            "workflow_id": workflow_with_project._workflow_id,
            "details": {"outcome": "failure", "reason": "rate_limited"},
            "gitlab": {
                "control_name": "chat_tool_call_budget",
                "control_type": "rate_limit",
                "threshold": 1000,
            },
        }
    ]


@pytest.mark.parametrize(
    "selects_with_tools_key", [False, True], ids=["toolset", "tools"]
)
@pytest.mark.parametrize(
    ("tools", "expected_settings"),
    [
        (["tool1", "web_search"], (True, True)),
        # Not listed: no web search, so the prompt must not point the user at the toggle.
        (["tool1"], (False, False)),
    ],
    ids=["listed", "not_listed"],
)
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.StateGraph")
def test_chat_partial_web_search_follows_its_toolset(
    mock_state_graph,
    mock_create_agent,
    tools,
    expected_settings,
    selects_with_tools_key,
):
    tools_registry = MagicMock(spec=ToolsRegistry)
    tools_registry.mcp_tool_names.return_value = []
    if selects_with_tools_key:
        tools_args = {"tool_selectors_override": [ToolSelector("gitlab", tools)]}
    else:
        tools_args = {"tools_override": tools}
    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
        user=CloudConnectorUser(authenticated=True),
        **tools_args,
    )
    workflow._workflow_config = {
        "web_search_enabled": True,
        "web_search_allowed_for_group": True,
    }

    workflow._compile("Test goal", tools_registry, MagicMock())

    kwargs = mock_create_agent.call_args.kwargs
    assert (
        kwargs["web_search_enabled"],
        kwargs["web_search_allowed_for_group"],
    ) == expected_settings


@pytest.fixture(name="web_search_client")
def web_search_client_fixture():
    """A client that supports web search."""
    with (
        patch(
            "duo_workflow_service.components.tools_registry.is_client_capable",
            return_value=True,
        ),
        patch(
            "duo_workflow_service.tools.web_search.is_client_capable",
            return_value=True,
        ),
    ):
        yield


@pytest.mark.usefixtures("web_search_client")
@pytest.mark.parametrize(
    "tools_args",
    [
        {"tools_override": ["web_search"]},
        {"tool_selectors_override": [ToolSelector("gitlab", ["web_search"])]},
    ],
    ids=["toolset", "tools"],
)
@patch("duo_workflow_service.workflows.chat.workflow.create_agent")
@patch("duo_workflow_service.workflows.chat.workflow.StateGraph")
def test_chat_partial_web_search_toggle_off_still_reaches_the_prompt(
    mock_state_graph, mock_create_agent, tools_args, tool_metadata
):
    # With the user's toggle off the registry doesn't enable web_search, so the tools that resolve exclude it.
    # The agent still lists it, and the prompt must say it is off while the group allows it.
    config = {"web_search_enabled": False, "web_search_allowed_for_group": True}
    tools_registry = ToolsRegistry(
        enabled_tools=[],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        workflow_config=config,
    )
    workflow = Workflow(
        workflow_id="test-id",
        workflow_metadata={},
        workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
        user=CloudConnectorUser(authenticated=True),
        **tools_args,
    )
    workflow._workflow_config = config

    workflow._compile("Test goal", tools_registry, MagicMock())

    kwargs = mock_create_agent.call_args.kwargs
    assert (
        kwargs["web_search_enabled"],
        kwargs["web_search_allowed_for_group"],
    ) == (False, True)


CHAT_NOTE_NOTE = (
    "Answered by Claude Haiku 4.5 on Anthropic. acme/platform doesn't allow Bedrock."
)


CHAT_NOTE_EXISTING_CHECKPOINT = {"threadTs": "1970-01-01T00:00:00.000000+00:00"}


def _chat_note_notes(entries):
    return [
        e for e in entries if e.get("message_sub_type") == MODEL_BOUNDARY_NOTE_SUB_TYPE
    ]


def _chat_note_assert_note_entry(entry):
    assert entry["message_type"] == MessageTypeEnum.AGENT
    assert entry["status"] == ToolStatus.SUCCESS
    assert entry["content"] == CHAT_NOTE_NOTE
    assert entry["message_id"].startswith("model-boundary-note-")


def _chat_note_history_text(history):
    return " ".join(str(m.content) for messages in history.values() for m in messages)


class TestChatWorkflowModelBoundaryNote:
    """The Agentic Chat note in the chat log: one agent entry, before the answer, in the UI chat log only.

    ModelMetadataInterceptor decides the sentence (``TestModelMetadataInterceptorNote``). The chat workflow writes
    it as its own entry on a new and a continued turn, never as a failed agent message, and never into the conversation
    the model sees.
    """

    @pytest.fixture(autouse=True)
    def note(self, request):
        token = model_boundary_note_ctx.set(getattr(request, "param", CHAT_NOTE_NOTE))
        yield
        model_boundary_note_ctx.reset(token)

    @pytest.fixture(name="workflow")
    def workflow_fixture(self, workflow_with_project):
        workflow_with_project._additional_context = None
        return workflow_with_project

    @pytest.mark.asyncio
    async def test_a_new_turn_writes_the_note_after_the_question(self, workflow):
        state = await workflow.get_graph_input(
            "hi", WorkflowStatusEventEnum.START, None
        )

        entries = state["ui_chat_log"]
        assert [e["message_type"] for e in entries] == [
            MessageTypeEnum.USER,
            MessageTypeEnum.AGENT,
        ]
        (entry,) = _chat_note_notes(entries)
        _chat_note_assert_note_entry(entry)
        assert CHAT_NOTE_NOTE not in _chat_note_history_text(
            state["conversation_history"]
        )

    @pytest.mark.asyncio
    async def test_a_continued_turn_says_so_again(self, workflow):
        command = await workflow.get_graph_input(
            "and again", WorkflowStatusEventEnum.RESUME, CHAT_NOTE_EXISTING_CHECKPOINT
        )

        entries = command.update["ui_chat_log"]
        assert entries[0]["message_type"] == MessageTypeEnum.USER
        (entry,) = _chat_note_notes(entries)
        _chat_note_assert_note_entry(entry)
        assert entry["parent_ts"] == CHAT_NOTE_EXISTING_CHECKPOINT["threadTs"]
        assert CHAT_NOTE_NOTE not in _chat_note_history_text(
            command.update["conversation_history"]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "approval",
        [
            pytest.param(
                contract_pb2.Approval(approval=contract_pb2.Approval.Approved()),
                id="approval",
            ),
            pytest.param(
                contract_pb2.Approval(
                    rejection=contract_pb2.Approval.Rejected(message="not that one")
                ),
                id="rejection",
            ),
        ],
    )
    async def test_a_tool_decision_writes_no_second_note(self, workflow, approval):
        """An approve or reject carries on the answer the note already headed."""
        workflow._approval = approval
        workflow._record_approved_tool_sources = Mock()

        command = await workflow.get_graph_input(
            "", WorkflowStatusEventEnum.RESUME, CHAT_NOTE_EXISTING_CHECKPOINT
        )

        assert _chat_note_notes(command.update.get("ui_chat_log", [])) == []

    @pytest.mark.asyncio
    async def test_a_reconnect_writes_no_second_note(self, workflow):
        """A retry with no new message carries on the answer the note already headed."""
        command = await workflow.get_graph_input(
            "", WorkflowStatusEventEnum.RETRY, CHAT_NOTE_EXISTING_CHECKPOINT
        )

        assert _chat_note_notes(command.update.get("ui_chat_log", [])) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note", [None], indirect=True)
    async def test_a_run_the_boundary_did_not_change_writes_none(self, workflow):
        state = await workflow.get_graph_input(
            "hi", WorkflowStatusEventEnum.START, None
        )
        command = await workflow.get_graph_input(
            "and again", WorkflowStatusEventEnum.RESUME, CHAT_NOTE_EXISTING_CHECKPOINT
        )

        assert _chat_note_notes(state["ui_chat_log"]) == []
        assert _chat_note_notes(command.update["ui_chat_log"]) == []

    @pytest.mark.asyncio
    async def test_a_forced_tool_call_writes_no_note(self, workflow):
        """The turn ends with the tool call the client chose, so no model answers it."""
        workflow._forced_tool_call = ForcedToolCall(
            name="start_flow", args={"flow": {"name": "a flow"}}
        )

        state = await workflow.get_graph_input(
            "hi", WorkflowStatusEventEnum.START, None
        )

        assert _chat_note_notes(state["ui_chat_log"]) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("outcome", "notes"),
        [
            pytest.param(RoutingOutcome.ROUTED, 0, id="routed"),
            pytest.param(RoutingOutcome.FALLBACK_DEFAULT, 1, id="kept-the-default"),
        ],
    )
    async def test_routing_that_replaces_the_default_drops_the_note(
        self, workflow, outcome, notes
    ):
        """The note names the default the boundary settled on, so a routed model must not be headed by it."""
        workflow._internal_event_client = MagicMock()
        with (
            patch(
                "duo_workflow_service.workflows.abstract_workflow.route_default_model",
                new=AsyncMock(return_value=MagicMock(outcome=outcome)),
            ),
            patch(
                "duo_workflow_service.workflows.abstract_workflow.track_routing_decision"
            ),
        ):
            await workflow._route_default_model("hi", WorkflowStatusEventEnum.START)
        state = await workflow.get_graph_input(
            "hi", WorkflowStatusEventEnum.START, None
        )

        assert len(_chat_note_notes(state["ui_chat_log"])) == notes
        assert workflow.routing_replaced_default is (outcome == RoutingOutcome.ROUTED)
