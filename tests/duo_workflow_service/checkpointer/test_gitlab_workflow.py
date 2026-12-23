# pylint: disable=comparison-with-callable,import-outside-toplevel,line-too-long,no-else-raise,no-else-return,too-many-lines
import asyncio
import base64
import json
import operator
import zlib
from asyncio import CancelledError
from copy import deepcopy
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    Optional,
    Sequence,
    TypedDict,
    cast,
)
from unittest.mock import ANY, AsyncMock, Mock, call, patch
from urllib.parse import parse_qs, urlparse

import pytest
import pytest_asyncio
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    empty_checkpoint,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt
from structlog.testing import capture_logs

from ai_gateway.model_selection import ModelBoundaryRefusal
from contract import contract_pb2
from duo_workflow_service.agent_platform.core.inbox import (
    Claimant,
    Question,
    RunInbox,
    answer_or_pause,
    current_task_id,
    waiting_questions,
)
from duo_workflow_service.agent_platform.core.inbox.message import (
    InternalDirective,
    InvalidInput,
    User,
    inbound_message,
)
from duo_workflow_service.audit_events.event_types import SessionEndedEvent
from duo_workflow_service.checkpointer.gitlab_workflow import (
    MAX_NESTED_INCREMENTAL_BASELINES,
    PROPERTY_MAX_LENGTH,
    TOP_LEVEL_CHECKPOINT_NS,
    GitLabWorkflow,
    WorkflowStatusEventEnum,
    _dict_of_list_delta,
    _FlushPoint,
    _get_orbit_tool_calls,
    _latest_interrupts,
    _serialize_all_channels_full,
    _serialize_channel_blobs,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS,
    compress_checkpoint,
    uncompress_checkpoint,
)
from duo_workflow_service.checkpointer.mailbox_ledger import MailboxLedger
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.errors.typing import (
    CheckpointAccessDeniedError,
    CheckpointFetchError,
    CheckpointRefusedError,
    CheckpointSaveError,
    InvalidRequestException,
    NotifiableException,
    RunNotAdmittedError,
    UnrecoverableWorkflowException,
    WorkflowAlreadyFinishedException,
)
from duo_workflow_service.executor.action import ToolExceptionWithResponse
from duo_workflow_service.executor.outbox import (
    ClientStreamClosedError,
    Outbox,
    OutgoingMessageTooLargeError,
)
from duo_workflow_service.gitlab.executor_http_client import (
    ExecutorGitLabHttpClient,
    ExecutorRequestTimeoutError,
)
from duo_workflow_service.gitlab.http_client import (
    GitLabHttpResponse,
    checkpoint_decoder,
)
from duo_workflow_service.interceptors.authentication_interceptor import current_user
from duo_workflow_service.json_encoder.encoder import CustomEncoder
from duo_workflow_service.status_projection import IDLE_STATUS_EVENT_CAPABILITY
from duo_workflow_service.status_updater.gitlab_status_updater import (
    ForbiddenStatusEvent,
    SessionAlreadyStopped,
    UnsupportedStatusEvent,
)
from duo_workflow_service.tracking.monitoring_context import (
    MonitoringContext,
    current_monitoring_context,
)
from duo_workflow_service.workflows.abstract_workflow import TraceableException
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_SERVICE_ERROR,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    BOUNDARY_TOKEN_EXPIRED_DROP_REASON,
    OUTGOING_MESSAGE_TOO_LARGE,
)
from lib.billing_events import BillingEvent, ExecutionEnvironment
from lib.billing_events.service import LLMOperation
from lib.context import (
    client_capabilities,
    current_model_metadata_context,
    gitlab_version,
    llm_operations,
)
from lib.context.tool_executions import init_tool_executions, tool_executions
from lib.context.tool_loop import (
    init_tool_loop_counters,
    record_tool_calls,
    tool_loop_stats,
)
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context
from lib.internal_events import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum, EventLabelEnum, EventPropertyEnum
from tests.duo_workflow_service.checkpointer.in_memory_rails import (
    GraphQLTipRails,
    InMemoryRails,
    SaverFactory,
    gitlab_savers,
    memory_savers,
    unentered_gitlab_workflow,
)
from tests.duo_workflow_service.checkpointer.mailbox_rails import (
    FAIL,
    LOSE_REPLY,
    SEND_TWICE,
    GraphQLTipMailboxRails,
    MailboxRails,
)


class CustomRunnableConfig(TypedDict):
    configurable: Optional[dict]


# A nested subgraph invocation (e.g. a delegated subagent) keeps its own checkpoint
# lineage under this namespace; the blank string is the top-level graph.
_NESTED_CHECKPOINT_NS = "delegation:task-1"

# Deferred-status dict entries in the (flush_point, checkpoint_id) shape used across
# the aput/completion tests.
_DEFERRED_FINISH = (_FlushPoint.ON_COMPLETION, "checkpoint-id")
_DEFERRED_TOOL_APPROVAL = (_FlushPoint.ON_NEXT_CHECKPOINT, "checkpoint-id")


def _decode_blob(blob: dict[str, Any]) -> Any:
    return json.loads(zlib.decompress(base64.b64decode(blob["data"])))


@pytest.fixture(name="http_client_for_retry")
def http_client_for_retry_fixture(http_client, workflow_id):
    async def mock_aget(path, **_kwargs):
        if (
            path
            == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints?per_page=1"
        ):
            # Return a checkpoint to make aget_tuple return something (not None)
            return [
                {
                    "thread_ts": "some-id",
                    "parent_ts": None,
                    "checkpoint": {"id": "some-id"},
                    "metadata": {},
                }
            ]
        elif path == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}":
            # Return status for workflow completion
            return GitLabHttpResponse(status_code=200, body={"status": "finished"})
        else:
            raise ValueError(f"Unexpected path: {path}")

    http_client.aget = mock_aget
    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
    http_client.apost.return_value = {"status": 200}

    return http_client


@pytest.fixture(name="config")
def config_fixture() -> CustomRunnableConfig:
    return {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}


@pytest.fixture(name="http_client")
def http_client_fixture():
    client = AsyncMock()
    # Rails accepts a status event unless a test says otherwise.
    client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
    return client


@pytest.fixture(name="mock_user")
def mock_user_fixture():
    return CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_instance_uid="test-instance-123")
    )


@pytest.fixture(name="mock_llm_operations")
def mock_llm_operations_fixture():
    """Set up LLM operations context for billing tests."""
    operations = [
        {
            "token_count": 100,
            "model_id": "claude-3-sonnet",
            "model_engine": "anthropic",
            "model_provider": "anthropic",
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "agent_name": "foo",
            "cache_read_tokens": 50,
            "cache_write_tokens": 10,
        },
        {
            "token_count": 150,
            "model_id": "gpt-4",
            "model_engine": "openai",
            "model_provider": "openai",
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "agent_name": "bar",
            "cache_read_tokens": 10,
            "cache_write_tokens": 5,
        },
    ]
    llm_operations.set(operations)
    # Return the expected serialized output after LLMOperation.model_validate().model_dump()
    # which includes default values for operation_type
    return [LLMOperation.model_validate(op).model_dump() for op in operations]


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    pass


@pytest.fixture(name="workflow_config")
def workflow_config_fixture():
    return {
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "incremental_checkpoints_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }


@pytest.fixture(name="incremental_enabled")
def incremental_enabled_fixture(workflow_config):
    """Enable incremental checkpoints on the workflow_config consumed by the gitlab_workflow fixture."""
    workflow_config["incremental_checkpoints_enabled"] = True


@pytest.fixture(name="incremental_checkpoints_only_capable")
def incremental_checkpoints_only_capable_fixture():
    """The instance advertises the incremental_checkpoints_only server capability.

    Workhorse appends server capabilities to clientCapabilities, and is_client_capable also requires a GitLab version
    that forwards them.
    """
    capabilities_token = client_capabilities.set({"incremental_checkpoints_only"})
    version_token = gitlab_version.set("19.4.0")
    yield
    client_capabilities.reset(capabilities_token)
    gitlab_version.reset(version_token)


async def _admitted(workflow: GitLabWorkflow) -> GitLabWorkflow:
    """Enter `workflow` and admit its run, as `AbstractWorkflow` does before the graph runs, so the run may write."""
    await workflow.__aenter__()
    await workflow.admit()
    return workflow


@pytest.fixture(name="gitlab_workflow")
def gitlab_workflow_fixture(
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
):
    return GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )


@pytest.fixture(name="checkpoint_body")
def checkpoint_body_fixture():
    return """[
        {
            "thread_ts": "5678",
            "parent_ts": null,
            "checkpoint": {
                "id": "5678",
                "channel_values": {
                    "conversation_history": {
                        "planner": [
                            {
                                "type": "SystemMessage",
                                "content": "You are a planner. Could you create a detailed plan that the execution agent"
                            },
                            {
                                "type": "HumanMessage",
                                "content": "Work"
                            },
                            {
                                "type": "AIMessage",
                                "content": "I did"
                            }
                        ]
                    }
                }
            },
            "metadata": {"timestamp": "2024-01-01"}
        }
    ]"""


@pytest.fixture(name="checkpoint_data")
def checkpoint_data_fixture(checkpoint_body):
    return json.loads(checkpoint_body, object_hook=checkpoint_decoder)


@pytest.fixture(name="compressed_checkpoint_data")
def compressed_checkpoint_data_fixture(checkpoint_data):
    compressed_checkpoint = compress_checkpoint(checkpoint_data[0]["checkpoint"])
    compressed_data = [
        {
            **checkpoint_data[0],
            "compressed_checkpoint": compressed_checkpoint,
        }
    ]
    del compressed_data[0]["checkpoint"]
    return compressed_data


@pytest.fixture(name="checkpoint_metadata")
def checkpoint_metadata_fixture():
    metadata = CheckpointMetadata()
    metadata["writes"] = {"some_node": {"status": "Created", "last_human_input": {}}}
    return metadata


def _incremental_state(gitlab_workflow, checkpoint_ns=TOP_LEVEL_CHECKPOINT_NS):
    """Incremental-checkpoint delta state for one LangGraph checkpoint namespace."""
    return gitlab_workflow._incremental_state_for(checkpoint_ns)


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_event_tracking_for_cancelled_workflow(
    mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    # Create a workflow config with no checkpoint to trigger START
    workflow_config = {
        "first_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    async def mock_aget(path, **_kwargs):
        if (
            path
            == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints?per_page=1"
        ):
            return GitLabHttpResponse(
                status_code=200, body=[]
            )  # No checkpoints for a new workflow
        elif path == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}":
            return GitLabHttpResponse(
                status_code=200, body={"status": "stopped"}
            )  # Workflow was cancelled
        raise ValueError(f"Unexpected path: {path}")

    async def mock_apatch(  # pylint: disable=unused-argument  # http_client.apatch callback signature
        path, **kwargs
    ):
        return GitLabHttpResponse(status_code=200, body={})

    http_client.aget.side_effect = mock_aget
    http_client.apatch.side_effect = mock_apatch

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)

    http_client.apatch.assert_called_once_with(
        path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}",
        body=json.dumps({"status_event": WorkflowStatusEventEnum.START.value}),
        parse_json=True,
    )

    mock_duo_workflow_metrics.count_agent_platform_session_start.assert_called_once_with(
        flow_type=workflow_type.value,
    )

    assert internal_event_client.track_event.call_count == 2
    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_START.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_START_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_ID.value,
                    value="1234",
                ),
                category=workflow_type.value,
            ),
            call(
                event_name=EventEnum.WORKFLOW_FINISH_SUCCESS.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                    property=EventPropertyEnum.CANCELLED_BY_USER.value,
                    value="1234",
                    duration_seconds=ANY,
                ),
                category=workflow_type.value,
            ),
        ]
    )

    mock_duo_workflow_metrics.count_agent_platform_session_success.assert_called_once_with(
        flow_type=workflow_type.value,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_context_manager_success(
    mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    # Create a workflow config with no checkpoint to trigger START
    workflow_config = {
        "first_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    async def mock_aget(path, **_kwargs):
        if (
            path
            == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints?per_page=1"
        ):
            return GitLabHttpResponse(
                status_code=200, body=[]
            )  # No checkpoints for a new workflow
        elif path == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}":
            return GitLabHttpResponse(status_code=200, body={"status": "finished"})
        raise ValueError(f"Unexpected path: {path}")

    async def mock_apatch(  # pylint: disable=unused-argument  # http_client.apatch callback signature
        path, **kwargs
    ):
        return GitLabHttpResponse(status_code=200, body={})

    http_client.aget.side_effect = mock_aget
    http_client.apatch.side_effect = mock_apatch

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)

    http_client.apatch.assert_called_once_with(
        path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}",
        body=json.dumps({"status_event": WorkflowStatusEventEnum.START.value}),
        parse_json=True,
    )

    mock_duo_workflow_metrics.count_agent_platform_session_start.assert_called_once_with(
        flow_type=workflow_type.value,
    )

    assert internal_event_client.track_event.call_count == 2

    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_START.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_START_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_ID.value,
                    value="1234",
                ),
                category=workflow_type,
            ),
            call(
                event_name=EventEnum.WORKFLOW_FINISH_SUCCESS.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_COMPLETED.value,
                    value="1234",
                    duration_seconds=ANY,
                ),
                category=workflow_type,
            ),
        ]
    )

    mock_duo_workflow_metrics.count_agent_platform_session_success.assert_called_once_with(
        flow_type=workflow_type.value,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
@patch("duo_workflow_service.checkpointer.gitlab_workflow.log_exception")
async def test_workflow_context_manager_startup_error(
    mock_log_exception,
    mock_duo_workflow_metrics,
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
    internal_event_client: Mock,
):
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )
    gitlab_workflow._internal_event_client = internal_event_client

    # Set up the mock to raise an exception during the first status update call
    # but succeed on the second call (DROP status)
    call_count = 0

    async def mock_apatch(  # pylint: disable=unused-argument  # http_client.apatch callback signature
        path, **kwargs
    ):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            # First call (START status) returns 400
            return GitLabHttpResponse(
                status_code=400,
                body={"message": "Can not start workflow that has status failed"},
            )
        else:
            # Second call (DROP status) succeeds
            return GitLabHttpResponse(status_code=200, body={})

    http_client.apatch.side_effect = mock_apatch

    with pytest.raises(UnsupportedStatusEvent) as exc_info:
        async with gitlab_workflow:
            pytest.fail("Context manager body should not execute")

    assert (
        str(exc_info.value)
        == "Session status cannot be updated due to bad status event: start, error: {'message': 'Can not start workflow that has status failed'}"
    )

    # Verify that apatch was called once - with START (which failed)
    assert http_client.apatch.call_count == 1

    # Check the first call was START
    first_call = http_client.apatch.call_args_list[0]
    assert first_call[1]["path"] == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}"
    assert (
        json.loads(first_call[1]["body"])["status_event"]
        == WorkflowStatusEventEnum.START.value
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name=EventEnum.WORKFLOW_REJECT.value,
        additional_properties=InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_REJECT_LABEL.value,
            property="BadStatusEvent(\"Session status cannot be updated due to bad status event: start, error: {'message': 'Can not start workflow that has status failed'}\")",
            value=workflow_id,
        ),
        category=workflow_type,
    )

    assert mock_log_exception.call_count == 1
    assert isinstance(mock_log_exception.call_args[0][0], UnsupportedStatusEvent)

    # Verify the failure metric was called
    mock_duo_workflow_metrics.count_agent_platform_session_failure.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
@patch("duo_workflow_service.checkpointer.gitlab_workflow.log_exception")
async def test_workflow_context_manager_startup_error_with_status_update_failure(
    mock_log_exception,
    mock_duo_workflow_metrics,
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
    internal_event_client: Mock,
):
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )
    gitlab_workflow._internal_event_client = internal_event_client

    # Set up the mock to raise an exception during the first status update call
    # and fail on the second call (DROP status)
    call_count = 0

    # Create a specific instance of the error to use in both the mock and assertion
    status_error = ConnectionError("Status update failed")

    async def mock_apatch(  # pylint: disable=unused-argument  # http_client.apatch callback signature
        path, **kwargs
    ):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            # First call (START status) raises an exception
            raise ValueError("Startup error simulated")
        else:
            # Second call (DROP status) fails with a connection error
            raise status_error

    http_client.apatch.side_effect = mock_apatch

    # Set up aget to return empty checkpoints (for a new workflow)
    async def mock_aget(path, **_kwargs):
        if "checkpoints" in path:
            return GitLabHttpResponse(status_code=200, body=[])
        else:
            return GitLabHttpResponse(status_code=200, body={"status": "created"})

    http_client.aget.side_effect = mock_aget

    with pytest.raises(ValueError) as exc_info:
        async with gitlab_workflow:
            pytest.fail("Context manager body should not execute")

    assert str(exc_info.value) == "Startup error simulated"

    # Verify that apatch was called twice - first with START (which failed) and then with DROP (which also failed)
    assert http_client.apatch.call_count == 2

    # Check the first call was START
    first_call = http_client.apatch.call_args_list[0]
    assert first_call[1]["path"] == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}"
    assert (
        json.loads(first_call[1]["body"])["status_event"]
        == WorkflowStatusEventEnum.START.value
    )

    # Check the second call was DROP
    second_call = http_client.apatch.call_args_list[1]
    assert second_call[1]["path"] == f"/api/v4/ai/duo_workflows/workflows/{workflow_id}"
    assert (
        json.loads(second_call[1]["body"])["status_event"]
        == WorkflowStatusEventEnum.DROP.value
    )

    internal_event_client.track_event.assert_called_once_with(
        event_name=EventEnum.WORKFLOW_FINISH_FAILURE.value,
        additional_properties=InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
            property="ValueError('Startup error simulated')",
            value=workflow_id,
            error_type="ValueError",
        ),
        category=workflow_type,
    )

    # Verify the status update error was logged
    assert mock_log_exception.call_count == 2
    assert isinstance(mock_log_exception.call_args_list[0][0][0], ValueError)
    assert str(mock_log_exception.call_args_list[0][0][0]) == "Startup error simulated"
    assert mock_log_exception.call_args_list[1][0][0] == status_error
    assert (
        mock_log_exception.call_args_list[1][1]["extra"]["workflow_id"] == workflow_id
    )
    assert (
        mock_log_exception.call_args_list[1][1]["extra"]["context"]
        == "Failed to update workflow status during startup error"
    )

    # Verify the failure metric was called
    mock_duo_workflow_metrics.count_agent_platform_session_failure.assert_called_once_with(
        flow_type=workflow_type.value,
        failure_reason="ValueError",
    )


@pytest.mark.asyncio
async def test_workflow_context_manager_resume_interrupted(
    gitlab_workflow,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    # Create a workflow config with a checkpoint and INPUT_REQUIRED status
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": WorkflowStatusEnum.INPUT_REQUIRED,
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )

    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)

    gitlab_workflow._status_handler.update_workflow_status.assert_called_once_with(
        workflow_id, WorkflowStatusEventEnum.RESUME
    )

    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_RESUME.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_RESUME_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_RESUME_BY_PLAN_AFTER_INPUT.value,
                    value=workflow_id,
                ),
                category=workflow_type,
            ),
        ]
    )


def _make_workflow_for_reconciliation(
    http_client,
    workflow_id,
    workflow_type,
    *,
    checkpoint_status: WorkflowStatusEnum,
    use_prev_channel_values: bool = True,
) -> tuple[GitLabWorkflow, AsyncMock]:
    """Build a GitLabWorkflow wired for reconciliation tests.

    Constructs the workflow with a resumable config and replaces _status_handler with an AsyncMock so tests can assert
    on update_workflow_status calls.  Returns both the workflow and the mock so callers can configure
    get_workflow_status.return_value and inspect call_args_list with proper typing.

    Does NOT configure http_client.aget — each test is responsible for setting up the HTTP responses it needs
    (checkpoint API, Rails status, etc.).

    When use_prev_channel_values=True the checkpoint status is injected into _prev_channel_values
    (incremental_checkpoints fast path).  Set it to False to leave _prev_channel_values empty, forcing the API fallback
    path.
    """
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": WorkflowStatusEnum.INPUT_REQUIRED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    status_handler_mock = AsyncMock()
    gitlab_workflow._status_handler = status_handler_mock

    if use_prev_channel_values:
        _incremental_state(gitlab_workflow).prev_channel_values = {
            "status": checkpoint_status
        }

    return gitlab_workflow, status_handler_mock


def _make_checkpoint_aget(
    workflow_id: str, checkpoint_status: WorkflowStatusEnum, rails_status: str
):
    """Return an async aget function that serves checkpoint and workflow status responses."""
    inner = {"id": "cp-1", "channel_values": {"status": checkpoint_status}}
    compressed = compress_checkpoint(inner)  # type: ignore[arg-type]

    async def mock_aget(path, **_kwargs):
        if "checkpoints?per_page=1" in path:
            return GitLabHttpResponse(
                status_code=200,
                body=[
                    {
                        "thread_ts": "cp-1",
                        "parent_ts": None,
                        "compressed_checkpoint": compressed,
                        "metadata": {},
                    }
                ],
            )
        if f"/workflows/{workflow_id}" in path:
            return GitLabHttpResponse(status_code=200, body={"status": rails_status})
        raise ValueError(f"Unexpected path: {path}")

    return mock_aget


@pytest.mark.asyncio
async def test_bad_request_reconciles_rails_to_checkpoint_status_via_prev_channel_values(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """Core bug (gitlab-org/gitlab#602799): after an empty-goal reconnect is rejected, Rails is driven back to
    INPUT_REQUIRED using the in-memory checkpoint status (_prev_channel_values, incremental_checkpoints-capable client).

    The checkpoint API must NOT be called — the status is read from memory.
    """
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
        use_prev_channel_values=True,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock.get_workflow_status.return_value = "running"

    checkpoint_api_calls = []

    async def tracking_aget(path, **_kwargs):
        if "checkpoints?per_page=1" in path:
            checkpoint_api_calls.append(path)
        raise ValueError(f"Unexpected path: {path}")

    http_client.aget = tracking_aget

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [
        WorkflowStatusEventEnum.RESUME,
        WorkflowStatusEventEnum.REQUIRE_INPUT,
    ]
    assert not checkpoint_api_calls, (
        "checkpoint API must not be called when _prev_channel_values is populated"
    )


@pytest.mark.asyncio
async def test_bad_request_reconciles_rails_to_checkpoint_status_via_api_fallback(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """Same reconciliation but via the API fallback path (older client without incremental_checkpoints, so
    _prev_channel_values is empty).

    The checkpoint API MUST be called to fetch the status.
    """
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
        use_prev_channel_values=False,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock.get_workflow_status.return_value = "running"

    checkpoint_api_calls = []
    real_aget = _make_checkpoint_aget(
        workflow_id, WorkflowStatusEnum.INPUT_REQUIRED, "running"
    )

    async def tracking_aget(path, **kwargs):
        if "checkpoints?per_page=1" in path:
            checkpoint_api_calls.append(path)
        return await real_aget(path, **kwargs)

    http_client.aget = tracking_aget

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [
        WorkflowStatusEventEnum.RESUME,
        WorkflowStatusEventEnum.REQUIRE_INPUT,
    ]
    assert len(checkpoint_api_calls) == 1, (
        "checkpoint API must be called when _prev_channel_values is empty"
    )


@pytest.mark.asyncio
async def test_bad_request_skips_reconciliation_when_rails_already_matches(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """No update is sent when Rails already reflects the checkpoint status."""
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock.get_workflow_status.return_value = (
        WorkflowStatusEnum.INPUT_REQUIRED
    )

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [WorkflowStatusEventEnum.RESUME]


@pytest.mark.asyncio
async def test_bad_request_skips_reconciliation_when_checkpoint_status_has_no_rails_event(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """No update is sent when the checkpoint status has no corresponding Rails event.

    EXECUTION maps to RUNNING which has no entry in CHECKPOINT_STATUS_TO_STATUS_EVENT.
    """
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.EXECUTION,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock.get_workflow_status.return_value = "running"

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [WorkflowStatusEventEnum.RESUME]


@pytest.mark.asyncio
async def test_bad_request_reconciliation_survives_checkpoint_api_error(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """A checkpoint API failure during reconciliation must not mask the original exception."""
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
        use_prev_channel_values=False,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock.get_workflow_status.return_value = "running"

    async def failing_aget(path, **_kwargs):
        if "checkpoints?per_page=1" in path:
            return GitLabHttpResponse(status_code=500, body={"error": "server error"})
        raise ValueError(f"Unexpected path: {path}")

    http_client.aget = failing_aget

    # The InvalidRequestException must still propagate despite the API error.
    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [WorkflowStatusEventEnum.RESUME]


@pytest.mark.asyncio
async def test_bad_request_skips_reconciliation_when_no_checkpoints_exist(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """No update is sent when the checkpoint API returns an empty list.

    Covers the ``_fetch_most_recent_checkpoint`` → ``return None`` path
    and the ``_reconcile_session_status`` early-return when
    ``_get_latest_checkpoint_status`` returns ``None``.
    """
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
        use_prev_channel_values=False,
    )
    gitlab_workflow._internal_event_client = internal_event_client

    async def empty_aget(path, **_kwargs):
        if "checkpoints?per_page=1" in path:
            return GitLabHttpResponse(status_code=200, body=[])
        raise ValueError(f"Unexpected path: {path}")

    http_client.aget = empty_aget

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    # Only the entry RESUME — no reconciliation update because there are no checkpoints.
    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [WorkflowStatusEventEnum.RESUME]


@pytest.mark.asyncio
async def test_bad_request_skips_reconciliation_when_checkpoint_status_has_no_workflow_mapping(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """No update is sent when the checkpoint status has no WORKFLOW_STATUS_TO_CHECKPOINT_STATUS entry.

    Covers the ``checkpoint_status_str is None`` early-return in
    ``_reconcile_session_status``.  We inject a raw string value that is
    not a member of ``WorkflowStatusEnum`` directly into ``_prev_channel_values`` to
    simulate a future/unknown status that the current mapping does not cover.
    """
    gitlab_workflow, status_handler_mock = _make_workflow_for_reconciliation(
        http_client,
        workflow_id,
        workflow_type,
        checkpoint_status=WorkflowStatusEnum.INPUT_REQUIRED,
        use_prev_channel_values=False,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    # Inject an unknown status value that has no entry in WORKFLOW_STATUS_TO_CHECKPOINT_STATUS.
    _incremental_state(gitlab_workflow).prev_channel_values = {
        "status": "UNKNOWN_FUTURE_STATUS"
    }

    with pytest.raises(InvalidRequestException):
        async with gitlab_workflow:
            raise InvalidRequestException("empty goal")

    # Only the entry RESUME — no reconciliation update because the status is unmapped.
    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert status_calls == [WorkflowStatusEventEnum.RESUME]


@pytest.mark.asyncio
async def test_infra_stop_leaves_rails_status_untouched(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """Infrastructure-initiated stops (e.g. Workhorse pod rotation) must NOT persist a `stopped` status to Rails.  The
    session should remain `running` so that the client's automatic reconnect is classified as a plain RETRY (LangGraph
    replay from the last checkpoint) rather than a STOP_RECOVERY.

    server.py maps every stop reason in INFRA_STOP_REASONS to the single cancellation
    message AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST (tested in
    test_execute_workflow_stop_workflow_event_cancels_with_correct_message).  This test
    verifies that __aexit__ skips the Rails status update when it receives that message.

    Verifies that:
    - No STOP status event is sent to Rails.
    - No DROP status event is sent to Rails.
    - Only the entry event (RETRY in this case) is sent.
    """
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "running",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": False,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock = AsyncMock()
    gitlab_workflow._status_handler = status_handler_mock

    with pytest.raises(asyncio.CancelledError):
        async with gitlab_workflow:
            # server.py cancels with AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST when the
            # stop reason is in INFRA_STOP_REASONS, so __aexit__ can detect it without
            # consulting MonitoringContext.
            raise asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST)

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    # Only the entry RETRY event — no STOP or DROP must be sent.
    assert WorkflowStatusEventEnum.STOP not in status_calls, (
        "STOP must not be sent for an infrastructure-initiated stop"
    )
    assert WorkflowStatusEventEnum.DROP not in status_calls, (
        "DROP must not be sent for an infrastructure-initiated stop"
    )


@pytest.mark.asyncio
async def test_infra_stop_still_emits_billing_event(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
    billing_event_service,
    billing_event_client,
    mock_user,
    mock_llm_operations,
):
    """Tokens consumed before an infrastructure-initiated stop are still billable.

    The client's reconnect re-enters the checkpointer and resets the per-session LLM operation counters, so the billing
    event must be emitted on the way out even though the Rails workflow status is deliberately left untouched.
    """
    current_user.set(mock_user)
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "running",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": False,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = billing_event_service
    status_handler_mock = AsyncMock()
    gitlab_workflow._status_handler = status_handler_mock

    with pytest.raises(asyncio.CancelledError):
        async with gitlab_workflow:
            llm_operations.set(mock_llm_operations)
            raise asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST)

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert WorkflowStatusEventEnum.STOP not in status_calls
    assert WorkflowStatusEventEnum.DROP not in status_calls

    billing_event_client.send_billing_event.assert_called_once_with(
        mock_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "GitLabWorkflow",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "workflow_id": workflow_id,
            "feature_qualified_name": workflow_type.feature_qualified_name,
            "feature_ai_catalog_item": workflow_type.feature_ai_catalog_item,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": mock_llm_operations,
            "tool_names": [],
            "orbit_called": False,
        },
    )


@pytest.mark.asyncio
async def test_user_stop_still_persists_stopped_status(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """A genuine user stop (e.g. stop_button_click) must still persist `stopped` to Rails — only infra stops are
    exempted."""
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "running",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": False,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler_mock = AsyncMock()
    gitlab_workflow._status_handler = status_handler_mock

    # A user-initiated stop uses AIO_CANCEL_STOP_WORKFLOW_REQUEST — must still
    # persist `stopped` to Rails.
    with pytest.raises(asyncio.CancelledError):
        async with gitlab_workflow:
            raise asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST)

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert WorkflowStatusEventEnum.STOP in status_calls, (
        "STOP must be sent for a genuine user stop"
    )


def _cancelled_while_langgraph_unwinds(message: str) -> asyncio.CancelledError:
    """The cancellation as it arrives when LangGraph's loop was unwinding: the loop's exit task is appended."""
    return asyncio.CancelledError(message, Mock(spec=asyncio.Task))


def _a_workflow_for_a_stop(
    http_client, workflow_id, workflow_type, internal_event_client
):
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "running",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": False,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()
    return gitlab_workflow


async def _status_events_and_logged_cancels(gitlab_workflow, raised):
    with (
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
        ) as logged,
        pytest.raises(type(raised)),
    ):
        async with gitlab_workflow:
            raise raised
    calls = gitlab_workflow._status_handler.update_workflow_status.call_args_list
    return [c.args[1] for c in calls], [
        c.args[0] for c in logged.call_args_list if isinstance(c.args[0], type(raised))
    ]


@pytest.mark.asyncio
async def test_a_user_stop_cancelled_while_langgraph_unwinds_is_still_a_stop(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """A stop that LangGraph appended its exit task to is still a stop, not a failure that drops the session."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )

    statuses, logged = await _status_events_and_logged_cancels(
        gitlab_workflow,
        _cancelled_while_langgraph_unwinds(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
    )

    assert WorkflowStatusEventEnum.STOP in statuses
    assert WorkflowStatusEventEnum.DROP not in statuses
    assert logged == []


@pytest.mark.asyncio
async def test_an_infra_stop_cancelled_while_langgraph_unwinds_leaves_the_status(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """An infrastructure stop that LangGraph appended its exit task to keeps the session running for a reconnect."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )

    statuses, logged = await _status_events_and_logged_cancels(
        gitlab_workflow,
        _cancelled_while_langgraph_unwinds(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
    )

    assert WorkflowStatusEventEnum.STOP not in statuses
    assert WorkflowStatusEventEnum.DROP not in statuses
    assert logged == []


def _a_refusal(gitlab_workflow, checkpoint_id="checkpoint-1"):
    return gitlab_workflow._refuse_save(
        checkpoint_id,
        ["00000000-0000-4000-8000-000000000001"],
        GitLabHttpResponse(status_code=409, body={"message": "handed back"}),
    )


@pytest.mark.asyncio
async def test_a_refusal_that_reaches_a_sync_run_audits_and_logs_it_as_stopped(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """The audit status and the session-ending telemetry agree with the `stop` sent to GitLab."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    refusal = _a_refusal(gitlab_workflow)
    collector = Mock()

    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
        return_value=collector,
    ):
        gitlab_workflow._capture_audit_session_ended(type(refusal), refusal)

    (ended,) = [
        c.args[0]
        for c in collector.capture.call_args_list
        if isinstance(c.args[0], SessionEndedEvent)
    ]
    assert ended.status == "stopped"
    assert gitlab_workflow._session_ending(type(refusal), refusal) == "stopped"


@pytest.mark.asyncio
async def test_a_refusal_with_no_stop_recorded_is_still_a_failure(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    refusal = CheckpointRefusedError("Checkpoint refused")

    assert gitlab_workflow._session_ending(type(refusal), refusal) == "failure"


@pytest.mark.asyncio
async def test_a_refused_save_is_not_one_gitlab_may_hold(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """A 409 means GitLab stored nothing, so the tip lookup must not ask for that save."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    gitlab_workflow._unconfirmed_carrying_saves = ["checkpoint-0", "checkpoint-1"]

    _a_refusal(gitlab_workflow, "checkpoint-1")

    assert gitlab_workflow._unconfirmed_carrying_saves == ["checkpoint-0"]


@pytest.mark.asyncio
async def test_a_refusal_that_reaches_a_sync_run_still_persists_stopped(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """Under sync durability the run gets the refusal itself, not the cancel, and GitLab has stopped the session."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    refusal = _a_refusal(gitlab_workflow)

    statuses, _ = await _status_events_and_logged_cancels(gitlab_workflow, refusal)

    assert WorkflowStatusEventEnum.STOP in statuses
    assert WorkflowStatusEventEnum.DROP not in statuses


@pytest.mark.asyncio
async def test_an_infrastructure_stop_after_gitlab_refused_a_save_still_persists_stopped(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """GitLab stopped the session (it refused a save), so a later infrastructure stop doesn't leave it running."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    status_handler_mock = gitlab_workflow._status_handler

    with pytest.raises(asyncio.CancelledError):
        async with gitlab_workflow:
            _a_refusal(gitlab_workflow)
            raise _cancelled_while_langgraph_unwinds(
                AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST
            )

    status_calls = [
        c.args[1] for c in status_handler_mock.update_workflow_status.call_args_list
    ]
    assert WorkflowStatusEventEnum.STOP in status_calls
    assert WorkflowStatusEventEnum.DROP not in status_calls


@pytest.mark.asyncio
async def test_a_refusal_after_the_answer_was_due_ends_as_a_stop_not_a_finish(
    http_client, workflow_id, workflow_type, internal_event_client: Mock
):
    """The answer's save was refused, so nothing finished: no FINISH, no `success` audit."""
    gitlab_workflow = _a_workflow_for_a_stop(
        http_client, workflow_id, workflow_type, internal_event_client
    )
    collector = Mock()

    with (
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
            return_value=collector,
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        async with gitlab_workflow:
            gitlab_workflow._deferred_statuses = {
                WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
            }
            _a_refusal(gitlab_workflow)
            raise asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST)

    statuses = [
        c.args[1]
        for c in gitlab_workflow._status_handler.update_workflow_status.call_args_list
    ]
    (ended,) = [
        c.args[0]
        for c in collector.capture.call_args_list
        if isinstance(c.args[0], SessionEndedEvent)
    ]
    assert WorkflowStatusEventEnum.FINISH not in statuses
    assert WorkflowStatusEventEnum.STOP in statuses
    assert ended.status == "stopped"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel,expected_audit_status",
    [
        (asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST), "stopped"),
        (asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST), "stopped"),
        (asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED), "stopped"),
        (asyncio.CancelledError("Client-side streaming has been closed."), "aborted"),
        (
            _cancelled_while_langgraph_unwinds(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
            "stopped",
        ),
    ],
    ids=[
        "user_stop",
        "infra_stop",
        "token_expiry",
        "other_cancellation",
        "user_stop_while_langgraph_unwinds",
    ],
)
async def test_session_ended_audit_status_of_each_kind_of_stop(
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
    cancel,
    expected_audit_status,
):
    """Both stop kinds audit as `stopped`, also when the stop arrives while LangGraph unwinds.

    `ai_agent_session_ended.details.status` is a documented compliance field that customers can stream externally. An
    infra stop audits as it did before it got its own cancellation constant, and `aborted` is kept for every other kind
    of cancellation. A stop that LangGraph wrapped audited as `aborted` before `cancel_message`. A run the model
    boundary ends at its token's expiry is a stop, and audits as `stopped`.
    """
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "running",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": False,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()

    collector = Mock()
    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
        return_value=collector,
    ):
        with pytest.raises(asyncio.CancelledError):
            async with gitlab_workflow:
                raise cancel

    session_ended_events = [
        c.args[0]
        for c in collector.capture.call_args_list
        if isinstance(c.args[0], SessionEndedEvent)
    ]
    assert len(session_ended_events) == 1
    assert session_ended_events[0].status == expected_audit_status


@pytest.mark.parametrize(
    "exc_value,expected_audit_status",
    [
        (SessionAlreadyStopped(WorkflowStatusEventEnum.REQUIRE_INPUT, {}), "stopped"),
        (RuntimeError("boom"), "failure"),
    ],
    ids=["stopped_in_gitlab", "other_error"],
)
def test_session_ended_audit_status_for_a_session_stopped_in_gitlab(
    gitlab_workflow, exc_value, expected_audit_status
):
    """A session Rails stopped during the run audits as `stopped`, like a user stop, not as a failure."""
    collector = Mock()
    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
        return_value=collector,
    ):
        gitlab_workflow._capture_audit_session_ended(type(exc_value), exc_value)

    assert collector.capture.call_args.args[0].status == expected_audit_status


def _model_metadata_stub(model: str, identifier: str):
    return SimpleNamespace(
        identifier=identifier,
        name="gl-name",
        llm_definition=SimpleNamespace(
            name="definition-name", params=SimpleNamespace(model=model)
        ),
    )


@pytest.fixture(name="reset_model_metadata_context")
def reset_model_metadata_context_fixture():
    token = current_model_metadata_context.set(None)
    yield
    current_model_metadata_context.reset(token)


@pytest.mark.usefixtures("reset_model_metadata_context")
@pytest.mark.parametrize(
    "model_metadata,expected",
    [
        (None, (None, None)),
        (_model_metadata_stub("claude-x", "claude_x"), ("claude-x", "claude_x")),
    ],
    ids=["no_model", "selected_model"],
)
def test_session_ended_audit_records_the_model_in_effect_at_session_end(
    gitlab_workflow, model_metadata, expected
):
    current_model_metadata_context.set(model_metadata)

    collector = Mock()
    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
        return_value=collector,
    ):
        gitlab_workflow._capture_audit_session_ended(None, None)

    ended = collector.capture.call_args.args[0]
    assert (ended.model_name, ended.model_identifier) == expected


@pytest.mark.asyncio
async def test_workflow_context_manager_resume_interrupted_approval(
    gitlab_workflow,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    # Create a workflow config with a checkpoint and PLAN_APPROVAL_REQUIRED status
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )

    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)

    gitlab_workflow._status_handler.update_workflow_status.assert_called_once_with(
        workflow_id, WorkflowStatusEventEnum.RESUME
    )

    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_RESUME.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_RESUME_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_RESUME_BY_PLAN_AFTER_APPROVAL.value,
                    value=workflow_id,
                ),
                category=workflow_type,
            ),
        ]
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_context_manager_retry_success(
    mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client_for_retry,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    # Create a workflow config with a checkpoint and a status that will trigger RETRY
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "workflow_status": "failed",  # Only statuses that can be retried should be used
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client_for_retry,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )

    gitlab_workflow._internal_event_client = internal_event_client

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)

    http_client_for_retry.apatch.assert_called_once_with(
        path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}",
        body=json.dumps({"status_event": WorkflowStatusEventEnum.RETRY.value}),
        parse_json=True,
    )

    assert internal_event_client.track_event.call_count == 2
    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_RETRY.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_RESUME_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_RESUME_BY_USER.value,
                    value=workflow_id,
                ),
                category=workflow_type,
            ),
            call(
                event_name=EventEnum.WORKFLOW_FINISH_SUCCESS.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_COMPLETED.value,
                    value=workflow_id,
                    duration_seconds=ANY,
                ),
                category=workflow_type,
            ),
        ]
    )

    mock_duo_workflow_metrics.count_agent_platform_session_success.assert_called_once_with(
        flow_type=workflow_type.value,
    )
    mock_duo_workflow_metrics.count_agent_platform_session_retry.assert_called_once_with(
        flow_type=workflow_type.value,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
@pytest.mark.parametrize(
    "exception,expected_event_name,expected_additional_properties",
    [
        (
            ValueError("Test error"),
            EventEnum.WORKFLOW_FINISH_FAILURE.value,
            InternalEventAdditionalProperties(
                label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                property="ValueError('Test error')",
                value="1234",
                error_type="ValueError",
            ),
        ),
        (
            asyncio.exceptions.CancelledError("Task cancelled"),
            EventEnum.WORKFLOW_ABORTED.value,
            InternalEventAdditionalProperties(
                label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                property="CancelledError('Task cancelled')",
                value="1234",
                error_type="CancelledError",
            ),
        ),
    ],
)
async def test_workflow_context_manager_error(
    mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
    exception,
    expected_event_name,
    expected_additional_properties,
):
    # Create a workflow config with no checkpoint to trigger START
    workflow_config = {
        "first_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    # Mock different responses for different API calls
    def mock_aget(path, **_kwargs):
        if "checkpoints" in path:
            return GitLabHttpResponse(status_code=200, body=[])
        else:
            return GitLabHttpResponse(status_code=200, body={"status": "running"})

    http_client.aget.side_effect = mock_aget
    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})

    with pytest.raises(type(exception)):
        async with gitlab_workflow:
            raise exception

    http_client.apatch.assert_called_with(
        path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}",
        body=json.dumps({"status_event": WorkflowStatusEventEnum.DROP.value}),
        parse_json=True,
    )

    mock_duo_workflow_metrics.count_agent_platform_session_start.assert_called_once_with(
        flow_type=workflow_type.value,
    )

    assert internal_event_client.track_event.call_count == 2

    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_START.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_START_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_ID.value,
                    value="1234",
                ),
                category=workflow_type,
            ),
            call(
                event_name=expected_event_name,
                additional_properties=expected_additional_properties,
                category=workflow_type,
            ),
        ]
    )

    # Verify the failure metric was called
    if isinstance(exception, ValueError):
        mock_duo_workflow_metrics.count_agent_platform_session_failure.assert_called_once_with(
            flow_type=workflow_type.value,
            failure_reason="ValueError",
        )

    if isinstance(exception, CancelledError):
        mock_duo_workflow_metrics.count_agent_platform_session_abort.assert_called_once_with(
            flow_type=workflow_type.value,
        )


@pytest.mark.asyncio
async def test_aget_tuple(
    gitlab_workflow,
    http_client,
    config,
    workflow_id,
    checkpoint_data,
    compressed_checkpoint_data,
):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body=compressed_checkpoint_data,
    )
    http_client.aget.return_value = mock_response

    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert isinstance(result, CheckpointTuple)

    assert result.config is not None
    configurable = result.config.get("configurable")
    assert isinstance(configurable, dict)
    assert configurable.get("thread_id") == "1234"
    assert configurable.get("checkpoint_id") == "5678"

    assert result.checkpoint == checkpoint_data[0]["checkpoint"]
    assert result.metadata == checkpoint_data[0]["metadata"]

    http_client.aget.assert_called_once()
    call_kwargs = http_client.aget.call_args[1]
    assert (
        f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints"
        in call_kwargs["path"]
    )
    assert "accept_compressed=true" in call_kwargs["path"]
    assert call_kwargs.get("object_hook") == checkpoint_decoder


@pytest.mark.asyncio
async def test_aget_tuple_uses_by_thread_ts_when_column_enabled(
    incremental_enabled,
    gitlab_workflow,
    http_client,
    config,
    workflow_id,
    checkpoint_data,
    compressed_checkpoint_data,
):
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=compressed_checkpoint_data[0],
    )

    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert isinstance(result, CheckpointTuple)
    assert result.checkpoint == checkpoint_data[0]["checkpoint"]
    assert result.metadata == checkpoint_data[0]["metadata"]

    http_client.aget.assert_called_once()
    call_kwargs = http_client.aget.call_args[1]
    assert (
        f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints/by_thread_ts"
        in call_kwargs["path"]
    )
    assert "thread_ts=5678" in call_kwargs["path"]
    assert "accept_compressed=true" in call_kwargs["path"]
    assert call_kwargs.get("object_hook") == checkpoint_decoder


@pytest.mark.asyncio
async def test_aget_tuple_returns_none_on_404_when_reading_incremental(
    incremental_enabled,
    gitlab_workflow,
    http_client,
    config,
):
    http_client.aget.return_value = GitLabHttpResponse(status_code=404, body={})

    result = await gitlab_workflow.aget_tuple(config)

    assert result is None
    http_client.aget.assert_called_once()
    assert "by_thread_ts" in http_client.aget.call_args[1]["path"]


@pytest.mark.asyncio
async def test_aget_tuple_raises_on_non_404_when_reading_incremental(
    incremental_enabled,
    gitlab_workflow,
    http_client,
    config,
):
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=500, body={"error": "server error"}
    )

    with pytest.raises(CheckpointFetchError):
        await gitlab_workflow.aget_tuple(config)

    http_client.aget.assert_called_once()
    assert "by_thread_ts" in http_client.aget.call_args[1]["path"]


@pytest.mark.asyncio
async def test_aget_tuple_returns_none_on_empty_body_when_reading_incremental(
    incremental_enabled,
    gitlab_workflow,
    http_client,
    config,
):
    http_client.aget.return_value = GitLabHttpResponse(status_code=200, body={})

    result = await gitlab_workflow.aget_tuple(config)

    assert result is None
    http_client.aget.assert_called_once()
    assert "by_thread_ts" in http_client.aget.call_args[1]["path"]


@pytest.mark.asyncio
async def test_aget_tuple_uses_list_when_column_disabled(
    gitlab_workflow,
    http_client,
    config,
    checkpoint_data,
    compressed_checkpoint_data,
):
    # incremental_checkpoints_enabled defaults to False in workflow_config.
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=compressed_checkpoint_data,
    )

    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert result.checkpoint == checkpoint_data[0]["checkpoint"]

    http_client.aget.assert_called_once()
    assert "by_thread_ts" not in http_client.aget.call_args[1]["path"]


@pytest.mark.asyncio
async def test_aget_tuple_logs_error_when_list_scan_returns_non_success(
    gitlab_workflow,
    http_client,
    config,
):
    # Column disabled, so aget_tuple takes the paginated list-and-scan path.
    # A failed page fetch must raise, not be reported as "checkpoint absent".
    gitlab_workflow._logger = Mock()
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=500,
        body=[],
    )

    with pytest.raises(Exception) as exc_info:
        await gitlab_workflow.aget_tuple(config)

    assert str(exc_info.value) == "Failed to fetch checkpoints: []"
    http_client.aget.assert_called_once()
    assert "by_thread_ts" not in http_client.aget.call_args[1]["path"]
    gitlab_workflow._logger.error.assert_called_once_with(
        "Failed to fetch checkpoint page",
        workflow_id=gitlab_workflow._workflow_id,
        status_code=500,
        page=1,
    )


@pytest.mark.asyncio
async def test_aget_tuple_when_config_has_no_checkpoint_id_and_checkpoints_present(
    http_client, workflow_id, checkpoint_data, compressed_checkpoint_data, workflow_type
):
    # Set first_checkpoint to non-None to allow API call
    workflow_config = {
        "first_checkpoint": {},
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    mock_response = GitLabHttpResponse(
        status_code=200,
        body=compressed_checkpoint_data,
    )
    http_client.aget.return_value = mock_response

    result = await gitlab_workflow.aget_tuple(config)
    assert result is not None
    assert isinstance(result, CheckpointTuple)
    assert result.checkpoint == checkpoint_data[0]["checkpoint"]
    assert result.metadata == checkpoint_data[0]["metadata"]

    http_client.aget.assert_called_once()
    call_kwargs = http_client.aget.call_args[1]
    assert (
        f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints"
        in call_kwargs["path"]
    )
    assert "per_page=1" in call_kwargs["path"]
    assert "accept_compressed=true" in call_kwargs["path"]
    assert call_kwargs.get("object_hook") == checkpoint_decoder


@pytest.mark.asyncio
async def test_aget_tuple_no_checkpoints(gitlab_workflow, http_client, config):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body=[],
    )
    http_client.aget.return_value = mock_response
    result = await gitlab_workflow.aget_tuple(config)
    assert result is None


@pytest.mark.asyncio
async def test_aget_tuple_when_server_returns_non_success_response(
    http_client, workflow_id, workflow_type
):
    # Set first_checkpoint to non-None to allow API call
    workflow_config = {
        "first_checkpoint": {},
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    mock_response = GitLabHttpResponse(
        status_code=400,
        body={"status": 400, "reason": "Bad request"},
    )
    gitlab_workflow._client.aget = AsyncMock(return_value=mock_response)

    with pytest.raises(Exception) as exc_info:
        await gitlab_workflow.aget_tuple(config)

    assert (
        str(exc_info.value)
        == "Failed to fetch checkpoints: {'status': 400, 'reason': 'Bad request'}"
    )

    gitlab_workflow._client.aget.assert_called_once()
    call_kwargs = gitlab_workflow._client.aget.call_args[1]
    assert (
        f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints"
        in call_kwargs["path"]
    )
    assert "per_page=1" in call_kwargs["path"]
    assert "accept_compressed=true" in call_kwargs["path"]
    assert call_kwargs.get("object_hook") == checkpoint_decoder


@pytest.mark.asyncio
async def test_alist(gitlab_workflow, http_client, workflow_id):
    checkpoints = [
        {
            "thread_ts": "checkpoint-1",
            "parent_ts": None,
            "checkpoint": {"id": "checkpoint-1", "data": "test1"},
            "metadata": {"timestamp": "2024-01-01"},
        },
        {
            "thread_ts": "checkpoint-2",
            "parent_ts": "checkpoint-1",
            "checkpoint": {"id": "checkpoint-2", "data": "test2"},
            "metadata": {"timestamp": "2024-01-02"},
        },
    ]

    compressed_checkpoints = [
        {
            **{k: v for k, v in cp.items() if k != "checkpoint"},
            "compressed_checkpoint": compress_checkpoint(cp["checkpoint"]),
        }
        for cp in checkpoints
    ]

    mock_response = GitLabHttpResponse(
        status_code=200,
        body=compressed_checkpoints,
    )
    http_client.aget.return_value = mock_response

    results: list[CheckpointTuple] = [
        checkpoint async for checkpoint in gitlab_workflow.alist(None)
    ]

    assert len(results) == 2
    assert results[0].checkpoint == checkpoints[0]["checkpoint"]
    assert results[1].checkpoint == checkpoints[1]["checkpoint"]

    call_path = http_client.aget.call_args[1]["path"]
    assert f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoints" in call_path
    assert "accept_compressed=true" in call_path


@pytest.mark.asyncio
async def test_aput(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata, workflow_id
):
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    result = await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "compressed_checkpoint" in post_call_body
    assert "checkpoint" not in post_call_body
    assert post_call_body["compressed_checkpoint"] == compress_checkpoint(checkpoint)
    assert post_call_body["thread_ts"] == checkpoint["id"]
    assert post_call_body["parent_ts"] == "parent-checkpoint"
    assert "channel_blobs" not in post_call_body
    # Omitted for the flow's own top-level lineage.
    assert "checkpoint_ns" not in post_call_body

    assert result == {
        "configurable": {
            "thread_id": workflow_id,
            "checkpoint_id": checkpoint["id"],
            "checkpoint_ns": TOP_LEVEL_CHECKPOINT_NS,
        }
    }


@pytest.mark.asyncio
async def test_aput_drops_nul_characters(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
):
    # PostgreSQL `jsonb` cannot store NUL, so GitLab would reject the checkpoint.
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["command_output"] = "Exit code: 0\n\x1b]633;C\x07\x00"

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])
    saved = uncompress_checkpoint(post_call_body["compressed_checkpoint"])

    assert saved["channel_values"]["command_output"] == "Exit code: 0\n\x1b]633;C\x07"


def _checkpoint_saved_kwargs(logger):
    for logger_call in logger.info.call_args_list:
        if logger_call.args and logger_call.args[0] == "Checkpoint saved":
            return logger_call.kwargs
    raise AssertionError("'Checkpoint saved' was not logged")


@pytest.mark.asyncio
async def test_aput_logs_full_checkpoint_strategy(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
):
    await _admitted(gitlab_workflow)
    gitlab_workflow._logger = Mock()
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint_data[0]["checkpoint"], checkpoint_metadata, ChannelVersions()
    )

    assert _checkpoint_saved_kwargs(gitlab_workflow._logger)["checkpoint_strategy"] == (
        "full"
    )
    assert "?checkpoint_strategy=full" in http_client.apost.call_args[1]["path"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("incremental_enabled")
async def test_aput_logs_incremental_checkpoint_strategy(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
):
    await _admitted(gitlab_workflow)
    gitlab_workflow._logger = Mock()
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint_data[0]["checkpoint"], checkpoint_metadata, ChannelVersions()
    )

    assert _checkpoint_saved_kwargs(gitlab_workflow._logger)["checkpoint_strategy"] == (
        "incremental"
    )
    assert "?checkpoint_strategy=incremental" in http_client.apost.call_args[1]["path"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_includes_model_metadata_json_when_context_is_set(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    model_metadata,
):
    """Test that aput() includes model_metadata_json in the HTTP POST payload when the context is set."""
    await _admitted(gitlab_workflow)
    current_model_metadata_context.set(model_metadata)

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "model_metadata_json" in post_call_body
    assert post_call_body["model_metadata_json"] == model_metadata.model_dump_json(
        exclude={"llm_definition", "friendly_name", "api_key"}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_excludes_api_key_from_model_metadata_json(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    model_metadata,
):
    """api_key must never be persisted: GitLab Rails stores this JSON verbatim and later
    echoes it back as a gRPC header for provider-stickiness replay, so it must not carry a
    live secret."""
    await _admitted(gitlab_workflow)
    current_model_metadata_context.set(
        model_metadata.model_copy(update={"api_key": "super-secret-key"})
    )

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])
    persisted_metadata = json.loads(post_call_body["model_metadata_json"])
    assert "api_key" not in persisted_metadata
    assert "super-secret-key" not in post_call_body["model_metadata_json"]


@pytest.mark.asyncio
async def test_aput_omits_model_metadata_json_when_context_is_not_set(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Test that aput() does not include model_metadata_json in the HTTP POST payload when the context is not set."""
    await _admitted(gitlab_workflow)
    # Ensure context is not set (default)
    current_model_metadata_context.set(None)

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "model_metadata_json" not in post_call_body


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_includes_flow_metadata_json_for_registry_flow(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Registry flows carry a resolved flow_version, so flow_metadata_json is included in the payload."""
    await _admitted(gitlab_workflow)
    current_monitoring_context.set(
        MonitoringContext(
            flow_version="2.1.0",
            schema_version="v1",
            flow_id="software_development",
        )
    )

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "flow_metadata_json" in post_call_body
    assert post_call_body["flow_metadata_json"] == json.dumps(
        {
            "flow_id": "software_development",
            "flow_version": "2.1.0",
            "schema_version": "v1",
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_includes_flow_metadata_json_for_inline_catalog_flow(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Inline AI catalog flows carry no resolved flow_version, but must still persist flow_metadata_json."""
    await _admitted(gitlab_workflow)
    current_monitoring_context.set(
        MonitoringContext(
            schema_version="experimental",
        )
    )

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "flow_metadata_json" in post_call_body
    assert post_call_body["flow_metadata_json"] == json.dumps(
        {
            "schema_version": "experimental",
        }
    )


@pytest.mark.asyncio
async def test_aput_omits_flow_metadata_json_when_no_flow_identity(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Legacy flows carry no flow identity fields, so flow_metadata_json is omitted from the payload."""
    await _admitted(gitlab_workflow)
    current_monitoring_context.set(MonitoringContext())

    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.COMPLETED

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "flow_metadata_json" not in post_call_body


@pytest.mark.usefixtures("checkpoint_data", "checkpoint_metadata")
def test_aput_with_no_status_update(
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
):
    workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type=workflow_type,
        workflow_config=workflow_config,
    )

    # no status update in writes
    writes: Sequence[tuple[str, Any]] = []
    status_event = workflow._get_workflow_status_event(writes)
    assert status_event is None

    # status update in writes but not "status" attribute
    writes = [("execution_handover", {"handover": []})]
    status_event = workflow._get_workflow_status_event(writes)
    assert status_event is None


@pytest.mark.parametrize(
    "status", [WorkflowStatusEnum.APPROVAL_ERROR, WorkflowStatusEnum.RECOVERY]
)
def test_aput_with_noop_status_update(
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
    status,
):
    workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type=workflow_type,
        workflow_config=workflow_config,
    )

    writes: Sequence[tuple[str, Any]] = [("status", status)]
    status_event = workflow._get_workflow_status_event(writes)
    assert status_event is None


def test_aput_with_no_status_update_and_human_input(
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
):
    workflow = GitLabWorkflow(
        client=http_client,
        workflow_id=workflow_id,
        workflow_type=workflow_type,
        workflow_config=workflow_config,
    )

    # no status update in writes
    writes: Sequence[tuple[str, Any]] = []
    status_event = workflow._get_workflow_status_event(writes)
    assert status_event is None

    # status update with non-matching attribute
    writes = [
        ("planning_check_human_input", {"last_human_input": {"event_type": "resume"}})
    ]
    status_event = workflow._get_workflow_status_event(writes)
    assert status_event is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,expected_event",
    [
        # Every status event is deferred to its flush point: the checkpoint (which
        # carries this same status channel) must be durable before Rails is told.
        # FINISH waits for the terminal checkpoint; everything else fires on the
        # next checkpoint save. See test_aput_writes_defers_status_until_checkpoint_saved.
        (WorkflowStatusEnum.ERROR, WorkflowStatusEventEnum.DROP),
        (WorkflowStatusEnum.CANCELLED, WorkflowStatusEventEnum.STOP),
        (WorkflowStatusEnum.PAUSED, WorkflowStatusEventEnum.PAUSE),
    ],
)
async def test_workflow_status_events(
    gitlab_workflow,
    http_client,
    workflow_id,
    status,
    expected_event,
):
    await _admitted(gitlab_workflow)
    http_client.apatch.reset_mock()  # The entry's status event, not this write's.
    config: RunnableConfig = {
        "configurable": {"checkpoint_id": "test-id", "thread_id": workflow_id}
    }
    writes: Sequence[tuple[str, Any]] = [("status", status)]

    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    # Not PATCHed from aput_writes; parked for the post-checkpoint flush.
    http_client.apatch.assert_not_called()
    assert gitlab_workflow._deferred_statuses.get(expected_event) == (
        _FlushPoint.ON_NEXT_CHECKPOINT,
        "test-id",
    )


@pytest.fixture(name="workflow_with_deferred_statuses")
def workflow_with_deferred_statuses_fixture(gitlab_workflow):
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.PAUSE: (_FlushPoint.ON_NEXT_CHECKPOINT, "cp-1"),
        WorkflowStatusEventEnum.FINISH: (_FlushPoint.ON_COMPLETION, "cp-1"),
        WorkflowStatusEventEnum.REQUIRE_INPUT: (
            _FlushPoint.ON_NEXT_CHECKPOINT,
            "cp-2",
        ),
    }
    return gitlab_workflow


@pytest.mark.parametrize(
    ("flush_point", "checkpoint_id", "expected"),
    [
        (
            _FlushPoint.ON_NEXT_CHECKPOINT,
            None,
            [WorkflowStatusEventEnum.PAUSE, WorkflowStatusEventEnum.REQUIRE_INPUT],
        ),
        (_FlushPoint.ON_NEXT_CHECKPOINT, "cp-1", [WorkflowStatusEventEnum.PAUSE]),
        (
            _FlushPoint.ON_NEXT_CHECKPOINT,
            "cp-2",
            [WorkflowStatusEventEnum.REQUIRE_INPUT],
        ),
        (_FlushPoint.ON_NEXT_CHECKPOINT, "cp-unknown", []),
        (_FlushPoint.ON_COMPLETION, None, [WorkflowStatusEventEnum.FINISH]),
    ],
)
def test_due_deferred_statuses(
    workflow_with_deferred_statuses, flush_point, checkpoint_id, expected
):
    before = dict(workflow_with_deferred_statuses._deferred_statuses)

    assert (
        workflow_with_deferred_statuses._due_deferred_statuses(
            flush_point, checkpoint_id
        )
        == expected
    )
    # Pure: predicting what a flush sends must not consume the parked entries.
    assert workflow_with_deferred_statuses._deferred_statuses == before


@pytest.mark.asyncio
async def test_track_workflow_completion_early_return(
    gitlab_workflow, internal_event_client: Mock
):
    gitlab_workflow._internal_event_client = internal_event_client

    # Test with a status that doesn't match any of the specific cases
    await gitlab_workflow._track_workflow_completion("some_other_status")

    # Verify no event was tracked
    internal_event_client.track_event.assert_not_called()


@pytest.mark.asyncio
@patch.dict("os.environ", {"USE_MEMSAVER": "true"}, clear=True)
async def test_offline_mode(http_client, workflow_id, workflow_type, workflow_config):
    gitlab_workflow = GitLabWorkflow(
        client=http_client,
        workflow_id=workflow_id,
        workflow_type=workflow_type,
        workflow_config=workflow_config,
    )

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, MemorySaver)

    http_client.apost.assert_not_called()
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
async def test_aput_writes_without_interrupt(gitlab_workflow, http_client):
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "id", "thread_id": "thread_id"}}
    writes: Sequence[tuple[str, Any]] = []

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    http_client.apost.assert_not_called()


@pytest.mark.asyncio
async def test_aput_writes_with_interrupt(gitlab_workflow, http_client):
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "id", "thread_id": "123"}}
    writes = [("__interrupt__", "some value")]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    http_client.apost.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/123/checkpoint_writes_batch",
        body=json.dumps(
            {
                "thread_ts": "id",
                "checkpoint_writes": [
                    {
                        "task": "task_id",
                        "channel": "__interrupt__",
                        "data": "qnNvbWUgdmFsdWU=",
                        "write_type": "msgpack",
                        "idx": 0,
                    }
                ],
            }
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "checkpoint_status,expected_event,expected_flush_point",
    [
        # FINISH waits for the terminal (final-answer) checkpoint, so it flushes
        # only at completion (see gitlab-org/gitlab#605913).
        (
            WorkflowStatusEnum.COMPLETED,
            WorkflowStatusEventEnum.FINISH,
            _FlushPoint.ON_COMPLETION,
        ),
        # The awaiting statuses back their Rails transition with the current
        # super-step's checkpoint, so they flush on the next checkpoint save.
        (
            WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            _FlushPoint.ON_NEXT_CHECKPOINT,
        ),
        (
            WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
            WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
            _FlushPoint.ON_NEXT_CHECKPOINT,
        ),
        (
            WorkflowStatusEnum.INPUT_REQUIRED,
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            _FlushPoint.ON_NEXT_CHECKPOINT,
        ),
        (
            WorkflowStatusEnum.IDLE,
            WorkflowStatusEventEnum.IDLE,
            _FlushPoint.ON_NEXT_CHECKPOINT,
        ),
    ],
)
async def test_aput_writes_defers_status_until_checkpoint_saved(
    gitlab_workflow,
    workflow_id,
    checkpoint_status,
    expected_event,
    expected_flush_point,
):
    """Statuses whose Rails transition reads the pending request/answer from the checkpoint are not PATCHed inside
    aput_writes — that checkpoint is not saved yet.

    Each is parked until its flush point.
    """
    await _admitted(gitlab_workflow)
    gitlab_workflow._status_handler = AsyncMock()
    config: RunnableConfig = {
        "configurable": {"checkpoint_id": "test-id", "thread_id": workflow_id}
    }
    writes: Sequence[tuple[str, Any]] = [("status", checkpoint_status)]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    gitlab_workflow._status_handler.update_workflow_status.assert_not_called()
    assert gitlab_workflow._deferred_statuses == {
        expected_event: (expected_flush_point, "test-id")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "awaiting_event",
    [
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
        WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
        WorkflowStatusEventEnum.REQUIRE_INPUT,
    ],
    ids=["tool_call_approval", "plan_approval", "input_required"],
)
@pytest.mark.parametrize(
    "parked_checkpoint_id,aput_checkpoint_id,expected_fires",
    [
        # The aput whose checkpoint builds on the id the deferring aput_writes saw
        # carries the payload, so it releases the status...
        ("checkpoint-a", "checkpoint-a", True),
        # ...but a save with any other parent id does not: it is a previous
        # super-step still in flight, or another lineage's checkpoint.
        ("checkpoint-a", "checkpoint-b", False),
    ],
    ids=["matching_checkpoint_releases", "other_checkpoint_does_not_release"],
)
async def test_aput_releases_only_the_deferred_status_for_its_own_checkpoint(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    workflow_id,
    awaiting_event,
    parked_checkpoint_id,
    aput_checkpoint_id,
    expected_fires,
):
    """A checkpoint save releases exactly the awaiting statuses parked against the checkpoint id it builds on."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        awaiting_event: (_FlushPoint.ON_NEXT_CHECKPOINT, parked_checkpoint_id)
    }
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    config = {"configurable": {"checkpoint_id": aput_checkpoint_id}}

    await gitlab_workflow.aput(
        config, checkpoint_data[0]["checkpoint"], checkpoint_metadata, ChannelVersions()
    )

    http_client.apost.assert_called_once()
    if expected_fires:
        status_handler.update_workflow_status.assert_awaited_once_with(
            workflow_id, awaiting_event
        )
        assert gitlab_workflow._deferred_statuses == {}
    else:
        status_handler.update_workflow_status.assert_not_called()
        assert gitlab_workflow._deferred_statuses == {
            awaiting_event: (_FlushPoint.ON_NEXT_CHECKPOINT, parked_checkpoint_id)
        }


@pytest.mark.asyncio
async def test_aput_keeps_deferred_awaiting_status_when_save_fails(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
):
    """A failed checkpoint save must not flip Rails to an awaiting status the checkpoint cannot back."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
    }
    http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
    config = {"configurable": {"checkpoint_id": "checkpoint-id"}}

    with pytest.raises(CheckpointSaveError):
        await gitlab_workflow.aput(
            config,
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    status_handler.update_workflow_status.assert_not_called()
    assert gitlab_workflow._deferred_statuses == {
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
    }


@pytest.mark.asyncio
async def test_aput_propagates_status_patch_failure_and_keeps_the_status_parked(
    gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
):
    """The checkpoint saved but the status PATCH failed: the error propagates (the flush is not guarded), and the
    status stays parked so the completion backstop can retry it."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.update_workflow_status.side_effect = RuntimeError("rails down")
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
    }
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    config = {"configurable": {"checkpoint_id": "checkpoint-id"}}

    with pytest.raises(RuntimeError, match="rails down"):
        await gitlab_workflow.aput(
            config,
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    http_client.apost.assert_called_once()
    assert gitlab_workflow._deferred_statuses == {
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
    }


@pytest.mark.asyncio
async def test_handle_completion_fires_deferred_awaiting_status(
    gitlab_workflow, workflow_id
):
    """Backstop: an awaiting status still pending at completion reaches Rails."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "tool_call_approval_required"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        await gitlab_workflow._handle_completion()

    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL
    )
    assert gitlab_workflow._deferred_statuses == {}


@pytest.mark.asyncio
async def test_handle_completion_fires_deferred_finish(gitlab_workflow, workflow_id):
    """A deferred FINISH is fired on completion, after the graph loop (and its terminal checkpoint) has drained."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    # Patch _track_workflow_completion to isolate the deferred-FINISH behaviour
    # from the billing/internal-event path (which swallows exceptions).
    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        await gitlab_workflow._handle_completion()

    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.FINISH
    )
    assert gitlab_workflow._deferred_statuses == {}


@pytest.mark.asyncio
async def test_handle_completion_without_deferred_finish(gitlab_workflow, workflow_id):
    """No spurious FINISH when the workflow did not complete (e.g. interrupt)."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "input_required"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {}

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        await gitlab_workflow._handle_completion()

    status_handler.update_workflow_status.assert_not_called()


@pytest.mark.asyncio
async def test_handle_completion_finish_error_propagates(
    gitlab_workflow,
):
    """If the deferred FINISH PATCH raises, the error propagates (not swallowed)."""
    status_handler = AsyncMock()
    status_handler.update_workflow_status.side_effect = RuntimeError("boom")
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        with pytest.raises(RuntimeError, match="boom"):
            await gitlab_workflow._handle_completion()


@pytest.mark.asyncio
async def test_handle_completion_finish_error_swallowed_when_not_reraising(
    gitlab_workflow, workflow_id
):
    """With reraise_errors=False the completion error is logged and swallowed."""
    status_handler = AsyncMock()
    status_handler.update_workflow_status.side_effect = RuntimeError("boom")
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with (
        patch.object(gitlab_workflow, "_track_workflow_completion"),
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
        ) as mock_log_exception,
    ):
        await gitlab_workflow._handle_completion(reraise_errors=False)

    mock_log_exception.assert_called_once()
    assert isinstance(mock_log_exception.call_args[0][0], RuntimeError)
    assert mock_log_exception.call_args[1]["extra"]["workflow_id"] == workflow_id


@pytest.fixture(name="declare_capabilities")
def declare_capabilities_fixture():
    """Patch ``status_projection.is_client_capable`` so only the given capability names are declared."""
    with patch(
        "duo_workflow_service.status_projection.is_client_capable"
    ) as is_client_capable:

        def _declare(*names: str):
            is_client_capable.side_effect = lambda capability: capability in names

        _declare()
        yield _declare


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_event,capabilities,expected_status",
    [
        pytest.param(WorkflowStatusEventEnum.FINISH, (), "finished", id="finish"),
        pytest.param(WorkflowStatusEventEnum.STOP, (), "stopped", id="stop"),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            (),
            "input_required",
            id="require_input",
        ),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
            (),
            "plan_approval_required",
            id="require_plan_approval",
        ),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            (),
            "tool_call_approval_required",
            id="require_tool_call_approval",
        ),
        # IDLE reaches Rails as IDLE only on an instance that accepts it ...
        pytest.param(
            WorkflowStatusEventEnum.IDLE,
            (IDLE_STATUS_EVENT_CAPABILITY,),
            "idle",
            id="idle_on_instance_accepting_idle",
        ),
        # ... and as REQUIRE_INPUT otherwise, so Rails records input_required.
        pytest.param(
            WorkflowStatusEventEnum.IDLE,
            (),
            "input_required",
            id="idle_on_older_instance",
        ),
    ],
)
async def test_handle_completion_prefers_cached_terminal_status(
    gitlab_workflow, declare_capabilities, terminal_event, capabilities, expected_status
):
    """When _last_status_event ends or pauses the session in a billable Rails status, _handle_completion uses the
    workflow status it maps to instead of the remote Rails status for _track_workflow_completion.

    This avoids a race where Rails has not yet reflected the transition that this instance already sent (or attempted to
    send). The cached event is translated to the event Rails received first, so the status matches what Rails recorded.
    """
    declare_capabilities(*capabilities)
    status_handler = AsyncMock()
    # Rails returns a stale non-terminal status
    status_handler.get_workflow_status.return_value = "running"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._pending_finish = False
    gitlab_workflow._last_status_event = terminal_event

    with patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track:
        await gitlab_workflow._handle_completion()

    # The mapped terminal workflow status must be used and the remote lookup skipped
    status_handler.get_workflow_status.assert_not_called()
    mock_track.assert_awaited_once_with(expected_status, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "non_billable_event",
    [
        WorkflowStatusEventEnum.START,
        WorkflowStatusEventEnum.RESUME,
        WorkflowStatusEventEnum.PAUSE,
        WorkflowStatusEventEnum.RETRY,
        WorkflowStatusEventEnum.STOP_RECOVERY,
        # DROP is terminal (in TERMINAL_WORKFLOW_STATUS_EVENTS) but deliberately
        # not billable, so it must not be trusted from the cache either.
        WorkflowStatusEventEnum.DROP,
    ],
    ids=["start", "resume", "pause", "retry", "stop_recovery", "drop"],
)
async def test_handle_completion_uses_remote_status_for_non_billable_cached_event(
    gitlab_workflow, declare_capabilities, non_billable_event
):
    """When _last_status_event does not map to a billable Rails status (including the terminal DROP event),
    _handle_completion falls through to the remote Rails status returned by get_workflow_status."""
    assert non_billable_event not in BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS
    # The IDLE capability does not change the translation of any of these events
    # (STOP_RECOVERY is still sent as RETRY), so they stay non-billable.
    declare_capabilities(IDLE_STATUS_EVENT_CAPABILITY)

    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "input_required"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._pending_finish = False
    gitlab_workflow._last_status_event = non_billable_event

    with patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track:
        await gitlab_workflow._handle_completion()

    # The remote status must be used, not the cached non-billable event
    status_handler.get_workflow_status.assert_awaited_once_with(
        workflow_id=gitlab_workflow._workflow_id
    )
    mock_track.assert_awaited_once_with("input_required", None, None)


@pytest.mark.asyncio
async def test_handle_completion_uses_remote_status_when_no_cached_event(
    gitlab_workflow,
):
    """When _last_status_event is None (no status update attempted yet), _handle_completion uses the remote Rails
    status."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._pending_finish = False
    gitlab_workflow._last_status_event = None

    with patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track:
        await gitlab_workflow._handle_completion()

    status_handler.get_workflow_status.assert_awaited_once_with(
        workflow_id=gitlab_workflow._workflow_id
    )
    mock_track.assert_awaited_once_with("finished", None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_llm_operations")
@pytest.mark.parametrize(
    "terminal_event,capabilities,expected_event,expected_property,expect_session_summary",
    [
        pytest.param(
            WorkflowStatusEventEnum.FINISH,
            (),
            EventEnum.WORKFLOW_FINISH_SUCCESS,
            EventPropertyEnum.WORKFLOW_COMPLETED,
            True,
            id="finish",
        ),
        pytest.param(
            WorkflowStatusEventEnum.STOP,
            (),
            EventEnum.WORKFLOW_FINISH_SUCCESS,
            EventPropertyEnum.CANCELLED_BY_USER,
            True,
            id="stop",
        ),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            (),
            EventEnum.WORKFLOW_PAUSE,
            EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_INPUT,
            False,
            id="require_input",
        ),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
            (),
            EventEnum.WORKFLOW_PAUSE,
            EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_APPROVAL,
            False,
            id="require_plan_approval",
        ),
        pytest.param(
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            (),
            None,
            None,
            False,
            id="require_tool_call_approval",
        ),
        # IDLE is at rest (pause event) but ends a whole turn, so the session
        # summary fires too.
        pytest.param(
            WorkflowStatusEventEnum.IDLE,
            (IDLE_STATUS_EVENT_CAPABILITY,),
            EventEnum.WORKFLOW_PAUSE,
            EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_INPUT,
            True,
            id="idle_on_instance_accepting_idle",
        ),
        # An older instance records input_required for IDLE: a pause, so no
        # session summary, matching what the Rails status lookup would give.
        pytest.param(
            WorkflowStatusEventEnum.IDLE,
            (),
            EventEnum.WORKFLOW_PAUSE,
            EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_INPUT,
            False,
            id="idle_on_older_instance",
        ),
    ],
)
async def test_handle_completion_cached_terminal_status_end_to_end(
    gitlab_workflow,
    internal_event_client: Mock,
    billing_event_service,
    billing_event_client,
    mock_user,
    declare_capabilities,
    terminal_event,
    capabilities,
    expected_event,
    expected_property,
    expect_session_summary,
):
    """Runs the real _track_workflow_completion on the status mapped from the cached terminal event.

    Unlike the mocked variants above, this exercises the comparisons inside _track_workflow_completion
    (BILLABLE_STATUSES membership, the session-summary gate, the finished/stopped checks and the pause-status checks),
    so a mapped value of the wrong type or value fails here instead of silently skipping billing or the completion
    event.
    """
    declare_capabilities(*capabilities)
    current_user.set(mock_user)
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = billing_event_service
    status_handler = AsyncMock()
    # Rails returns a stale non-terminal status, which would bill nothing
    status_handler.get_workflow_status.return_value = "running"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._pending_finish = False
    gitlab_workflow._last_status_event = terminal_event
    # A tool call gives the tool-loop session summary something to report.
    init_tool_loop_counters()
    record_tool_calls([("read_file", {"path": "a.py"}, "body")])

    with capture_logs() as cap_logs:
        await gitlab_workflow._handle_completion()

    status_handler.get_workflow_status.assert_not_called()

    # Every cached event in this table is billable.
    billing_event_client.send_billing_event.assert_called_once()
    assert (
        billing_event_client.send_billing_event.call_args.args[1]
        == BillingEvent.DAP_FLOW_ON_COMPLETION
    )

    tracked_event_names = [
        c.kwargs["event_name"] for c in internal_event_client.track_event.call_args_list
    ]
    assert tracked_event_names.count(
        EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value
    ) == (1 if expect_session_summary else 0)

    completion_events = [
        c.kwargs
        for c in internal_event_client.track_event.call_args_list
        if c.kwargs["event_name"]
        in (EventEnum.WORKFLOW_FINISH_SUCCESS.value, EventEnum.WORKFLOW_PAUSE.value)
    ]
    if expected_event is None:
        assert completion_events == []
    else:
        assert len(completion_events) == 1
        assert completion_events[0]["event_name"] == expected_event.value
        assert (
            completion_events[0]["additional_properties"].property
            == expected_property.value
        )

    stopped_warnings = [
        log
        for log in cap_logs
        if log["event"] == "Marking session successful because it's stopped"
    ]
    assert len(stopped_warnings) == (
        1 if terminal_event == WorkflowStatusEventEnum.STOP else 0
    )


# ---------------------------------------------------------------------------
# Completion billing must not depend on any executor reply (security issue 25):
# the executor is the client and relays every Rails call DWS makes here.
# ---------------------------------------------------------------------------

_DEFERRED_INPUT_FIRST_STEP = (_FlushPoint.ON_NEXT_CHECKPOINT, None)


async def _executor_never_answers(*_args: Any, **_kwargs: Any) -> None:
    """Stand in for an executor-relayed request that the executor never answers."""
    await asyncio.Event().wait()


async def _wait_until_awaited(mock: AsyncMock) -> None:
    """Yield to the event loop until ``mock`` has been awaited."""
    for _ in range(100):
        if mock.await_count:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"{mock} was never awaited")


@pytest.fixture(name="status_handler")
def status_handler_fixture() -> AsyncMock:
    """A mocked status handler standing in for the executor-relayed status PATCH and GET."""
    return AsyncMock()


@pytest_asyncio.fixture(name="billing_workflow")
async def billing_workflow_fixture(
    gitlab_workflow: GitLabWorkflow,
    status_handler: AsyncMock,
    internal_event_client: Mock,
    billing_event_service,
    mock_user,
    mock_llm_operations,  # pylint: disable=unused-argument  # billing needs LLM operations in context
) -> GitLabWorkflow:
    """An admitted ``GitLabWorkflow`` that emits real billing events, with a mocked status handler.

    The test observes how the run ends. Entering the run resets its LLM operations, so the ones that
    ``mock_llm_operations`` recorded are put back as the operations of the run, and the mocks forget the entry.
    """
    current_user.set(mock_user)
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = billing_event_service
    gitlab_workflow._status_handler = status_handler
    operations = llm_operations.get()
    await _admitted(gitlab_workflow)
    llm_operations.set(operations)
    status_handler.reset_mock()
    internal_event_client.reset_mock()
    return gitlab_workflow


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses,last_status_event,exit_kwargs,stalled_call",
    [
        pytest.param(
            {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH},
            WorkflowStatusEventEnum.START,
            {},
            "update_workflow_status",
            id="finish_patch_never_answered",
        ),
        pytest.param(
            {WorkflowStatusEventEnum.REQUIRE_INPUT: _DEFERRED_INPUT_FIRST_STEP},
            WorkflowStatusEventEnum.START,
            {},
            "update_workflow_status",
            id="require_input_patch_never_answered",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            {},
            "get_workflow_status",
            id="status_get_never_answered",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.START,
            {
                "exc_type": asyncio.CancelledError,
                "exc_value": asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                "reraise_errors": False,
                "exit_status_event": WorkflowStatusEventEnum.STOP,
            },
            "update_workflow_status",
            id="stop_patch_never_answered",
        ),
    ],
)
async def test_handle_completion_bills_when_executor_never_answers(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    deferred_statuses: dict,
    last_status_event: WorkflowStatusEventEnum,
    exit_kwargs: dict[str, Any],
    stalled_call: str,
):
    """A billable status DWS decided is billed even if the executor never answers the status PATCH or GET."""
    stalled = AsyncMock(side_effect=_executor_never_answers)
    setattr(status_handler, stalled_call, stalled)
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = dict(deferred_statuses)
    billing_workflow._last_status_event = last_status_event

    task = asyncio.create_task(billing_workflow._handle_completion(**exit_kwargs))
    if stalled_call == "update_workflow_status":
        await _wait_until_awaited(stalled)
        # Still stuck on the PATCH, yet already billed.
        assert not task.done()
        billing_event_client.send_billing_event.assert_called_once()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        # Billing is settled from DWS state alone, so the GET is never sent.
        await task
        stalled.assert_not_awaited()

    billing_event_client.send_billing_event.assert_called_once()
    assert (
        billing_event_client.send_billing_event.call_args.args[1]
        == BillingEvent.DAP_FLOW_ON_COMPLETION
    )


@pytest.mark.asyncio
async def test_handle_completion_bills_when_finish_patch_times_out(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
):
    """A DWS-side executor timeout on the FINISH PATCH still surfaces, but only after the session is billed."""
    status_handler.update_workflow_status.side_effect = ExecutorRequestTimeoutError(
        "PATCH", f"/api/v4/ai/duo_workflows/workflows/{workflow_id}", 60.0
    )
    billing_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with pytest.raises(ExecutorRequestTimeoutError):
        await billing_workflow._handle_completion()

    billing_event_client.send_billing_event.assert_called_once()
    status_handler.get_workflow_status.assert_not_called()
    # The entry stays parked, as before, when its PATCH fails.
    assert WorkflowStatusEventEnum.FINISH in billing_workflow._deferred_statuses


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses,last_status_event",
    [
        pytest.param(
            {WorkflowStatusEventEnum.REQUIRE_INPUT: _DEFERRED_INPUT_FIRST_STEP},
            WorkflowStatusEventEnum.START,
            id="deferred_require_input",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            id="cached_require_input",
        ),
    ],
)
async def test_aexit_bills_require_input_turn_despite_spoofed_running_get(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
    deferred_statuses: dict,
    last_status_event: WorkflowStatusEventEnum,
):
    """A chat turn that ends at require_input is billed even if the executor would answer the GET with ``running``."""
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = dict(deferred_statuses)
    billing_workflow._last_status_event = last_status_event

    await billing_workflow.__aexit__(None, None, None)

    billing_event_client.send_billing_event.assert_called_once()
    status_handler.get_workflow_status.assert_not_called()
    assert [c.args for c in status_handler.update_workflow_status.await_args_list] == [
        (workflow_id, WorkflowStatusEventEnum.REQUIRE_INPUT) for _ in deferred_statuses
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses,last_status_event,capabilities",
    [
        pytest.param(
            {}, WorkflowStatusEventEnum.REQUIRE_INPUT, (), id="cached_require_input"
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.IDLE,
            (IDLE_STATUS_EVENT_CAPABILITY,),
            id="cached_idle_on_instance_accepting_idle",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            (),
            id="cached_require_tool_call_approval",
        ),
        # The final checkpoint aput was interrupted, so the turn's status is
        # still parked (ON_NEXT_CHECKPOINT) instead of PATCHed. RESUME is what
        # __aenter__ cached when this turn started.
        pytest.param(
            {WorkflowStatusEventEnum.REQUIRE_INPUT: _DEFERRED_INPUT_FIRST_STEP},
            WorkflowStatusEventEnum.RESUME,
            (),
            id="deferred_require_input_over_cached_resume",
        ),
    ],
)
async def test_aexit_bills_interrupted_turn_on_client_cancel(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    declare_capabilities,
    workflow_id: str,
    deferred_statuses: dict,
    last_status_event: WorkflowStatusEventEnum,
    capabilities: tuple[str, ...],
):
    """A chat turn that already reached a billable status is billed even when the client then cancels the RPC.

    The plain CancelledError (not a stop request) takes the DROP branch in __aexit__: the DROP PATCH is still sent so
    Rails records the drop, but billing falls back to the billable status DWS already reached -- a cancel must not turn
    a delivered answer into an unbilled DROP (security issue 25).
    """
    declare_capabilities(*capabilities)
    # A spoofed executor would answer the fallback GET with a non-billable status.
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = dict(deferred_statuses)
    billing_workflow._last_status_event = last_status_event

    await billing_workflow.__aexit__(
        asyncio.CancelledError, asyncio.CancelledError(), None
    )

    billing_event_client.send_billing_event.assert_called_once()
    assert (
        billing_event_client.send_billing_event.call_args.args[1]
        == BillingEvent.DAP_FLOW_ON_COMPLETION
    )
    # Billing is settled from DWS state alone, so the executor-relayed GET is never sent.
    status_handler.get_workflow_status.assert_not_called()
    # Rails still records the drop; the parked REQUIRE_INPUT is not flushed on an exception exit.
    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP
    )
    assert billing_workflow._deferred_statuses == deferred_statuses


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses,last_status_event",
    [
        pytest.param(
            {}, WorkflowStatusEventEnum.REQUIRE_INPUT, id="cached_require_input"
        ),
        pytest.param(
            {WorkflowStatusEventEnum.REQUIRE_INPUT: _DEFERRED_INPUT_FIRST_STEP},
            WorkflowStatusEventEnum.RESUME,
            id="deferred_require_input_over_cached_resume",
        ),
    ],
)
async def test_aexit_bills_interrupted_turn_when_drop_patch_never_answers(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
    deferred_statuses: dict,
    last_status_event: WorkflowStatusEventEnum,
):
    """The interrupted turn is already billed while the DROP PATCH the executor never answers is still in flight."""
    status_handler.update_workflow_status.side_effect = _executor_never_answers
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = dict(deferred_statuses)
    billing_workflow._last_status_event = last_status_event

    task = asyncio.create_task(
        billing_workflow.__aexit__(
            asyncio.CancelledError, asyncio.CancelledError(), None
        )
    )
    await _wait_until_awaited(status_handler.update_workflow_status)

    # Still stuck on the DROP PATCH, yet already billed from DWS state.
    assert not task.done()
    billing_event_client.send_billing_event.assert_called_once()
    assert (
        billing_event_client.send_billing_event.call_args.args[1]
        == BillingEvent.DAP_FLOW_ON_COMPLETION
    )
    assert status_handler.update_workflow_status.await_args.args == (
        workflow_id,
        WorkflowStatusEventEnum.DROP,
    )
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    billing_event_client.send_billing_event.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_status_event",
    [
        WorkflowStatusEventEnum.START,
        WorkflowStatusEventEnum.RESUME,
        WorkflowStatusEventEnum.RETRY,
        WorkflowStatusEventEnum.PAUSE,
    ],
    ids=["start", "resume", "retry", "pause"],
)
async def test_aexit_client_cancel_without_billable_status_bills_llm_calls_made(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
    last_status_event: WorkflowStatusEventEnum,
):
    """A cancel before any billable status bills the LLM calls made so far, once, and still sends DROP."""
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = {}
    billing_workflow._last_status_event = last_status_event

    await billing_workflow.__aexit__(
        asyncio.CancelledError, asyncio.CancelledError(), None
    )

    billing_event_client.send_billing_event.assert_called_once()
    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP
    )
    status_handler.get_workflow_status.assert_awaited_once_with(workflow_id=workflow_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_value,with_llm_operations,drop_patch_error,rails_status,billed",
    [
        pytest.param(
            asyncio.CancelledError("Client-side streaming has been closed."),
            True,
            None,
            "running",
            True,
            id="client_stream_closed",
        ),
        pytest.param(
            asyncio.CancelledError("Client-side streaming has been closed."),
            True,
            ClientStreamClosedError(),
            "running",
            True,
            id="client_stream_closed_drop_patch_fails",
        ),
        pytest.param(
            asyncio.CancelledError(
                f"{AIO_CANCEL_SERVICE_ERROR}: Terminated workflow 1234 execution due to an RuntimeError: boom"
            ),
            True,
            None,
            "running",
            False,
            id="rpc_failed",
        ),
        pytest.param(
            asyncio.CancelledError("Client-side streaming has been closed."),
            True,
            None,
            "input_required",
            True,
            id="billable_remote_status_bills_once",
        ),
        pytest.param(
            asyncio.CancelledError("Client-side streaming has been closed."),
            False,
            None,
            "running",
            False,
            id="no_llm_calls",
        ),
        pytest.param(ValueError("boom"), True, None, "failed", False, id="run_failed"),
    ],
)
async def test_aexit_drop_bills_only_client_endings(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
    exc_value: BaseException,
    with_llm_operations: bool,
    drop_patch_error: Optional[Exception],
    rails_status: str,
    billed: bool,
):
    """A session dropped mid-run bills its LLM calls when the client ended it, not on a GitLab-side failure."""
    if not with_llm_operations:
        llm_operations.set([])
    billing_workflow._deferred_statuses = {}
    billing_workflow._last_status_event = WorkflowStatusEventEnum.RESUME
    status_handler.update_workflow_status.side_effect = drop_patch_error
    status_handler.get_workflow_status.return_value = rails_status

    await billing_workflow.__aexit__(type(exc_value), exc_value, None)

    assert billing_event_client.send_billing_event.call_count == (1 if billed else 0)
    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP
    )


async def _expire(billing_workflow, status_handler, last_status_event):
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = {}
    billing_workflow._last_status_event = last_status_event

    await billing_workflow.__aexit__(
        asyncio.CancelledError,
        asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED),
        None,
    )


@pytest.mark.asyncio
async def test_aexit_at_token_expiry_bills_a_reached_status_and_drops_with_the_reason(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
):
    """A run the model boundary ends at its token's expiry bills exactly as any other drop: the turn's billable status.

    Rails gets the drop, so the session is `failed` and the next message retries from the latest checkpoint, with
    ``token_expired`` as the reason Rails shows.
    """
    await _expire(
        billing_workflow, status_handler, WorkflowStatusEventEnum.REQUIRE_INPUT
    )

    billing_event_client.send_billing_event.assert_called_once()
    assert (
        billing_event_client.send_billing_event.call_args.args[1]
        == BillingEvent.DAP_FLOW_ON_COMPLETION
    )
    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP, drop_reason="token_expired"
    )


@pytest.mark.asyncio
async def test_aexit_at_token_expiry_bills_nothing_before_a_billable_status(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    workflow_id: str,
):
    await _expire(billing_workflow, status_handler, WorkflowStatusEventEnum.RESUME)

    billing_event_client.send_billing_event.assert_not_called()
    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP, drop_reason="token_expired"
    )


def _success_events(internal_event_client: Mock) -> list[str]:
    return [
        tracked.kwargs["additional_properties"].property
        for tracked in internal_event_client.track_event.call_args_list
        if tracked.kwargs.get("event_name") == EventEnum.WORKFLOW_FINISH_SUCCESS.value
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_status_event",
    [
        pytest.param(WorkflowStatusEventEnum.RESUME, id="nothing_billable"),
        pytest.param(WorkflowStatusEventEnum.REQUIRE_INPUT, id="paused"),
        pytest.param(WorkflowStatusEventEnum.FINISH, id="turn_finished"),
    ],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aexit_at_token_expiry_tracks_one_success_and_counts_none(
    mock_duo_workflow_metrics,
    billing_workflow: GitLabWorkflow,
    internal_event_client: Mock,
    status_handler: AsyncMock,
    last_status_event: WorkflowStatusEventEnum,
):
    """One `token_expired` success event per expiry, even after a turn that finished, and no success count."""
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = {}
    billing_workflow._last_status_event = last_status_event

    await billing_workflow.__aexit__(
        asyncio.CancelledError,
        asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED),
        None,
    )

    assert _success_events(internal_event_client) == [
        EventPropertyEnum.TOKEN_EXPIRED.value
    ]
    mock_duo_workflow_metrics.count_agent_platform_session_success.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aexit_a_finished_turn_counts_one_success(
    mock_duo_workflow_metrics,
    billing_workflow: GitLabWorkflow,
    internal_event_client: Mock,
    status_handler: AsyncMock,
):
    status_handler.get_workflow_status.return_value = "finished"
    billing_workflow._deferred_statuses = {}
    billing_workflow._last_status_event = WorkflowStatusEventEnum.FINISH

    await billing_workflow.__aexit__(None, None, None)

    assert _success_events(internal_event_client) == [
        EventPropertyEnum.WORKFLOW_COMPLETED.value
    ]
    mock_duo_workflow_metrics.count_agent_platform_session_success.assert_called_once_with(
        flow_type=billing_workflow._workflow_type.value
    )


@pytest.mark.asyncio
async def test_aexit_at_token_expiry_logs_at_info_and_tracks_no_abort(
    gitlab_workflow: GitLabWorkflow,
    internal_event_client: Mock,
    workflow_id: str,
):
    """An expiry is an expected stop: no error log, not tracked as aborted or as a user cancel."""
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()
    await _admitted(gitlab_workflow)

    with (
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
        ) as logged_exception,
        capture_logs() as logs,
    ):
        await gitlab_workflow.__aexit__(
            asyncio.CancelledError,
            asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED),
            None,
        )

    logged_exception.assert_not_called()
    assert {
        "event": "Session ended at its token's expiry",
        "log_level": "info",
    }.items() <= next(
        log for log in logs if log["event"] == "Session ended at its token's expiry"
    ).items()
    tracked = [
        (c.kwargs.get("event_name"), c.kwargs.get("additional_properties"))
        for c in internal_event_client.track_event.call_args_list
    ]
    assert (
        EventEnum.WORKFLOW_FINISH_SUCCESS.value,
        InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
            property=EventPropertyEnum.TOKEN_EXPIRED.value,
            value=workflow_id,
        ),
    ) in tracked
    assert EventEnum.WORKFLOW_ABORTED.value not in [name for name, _ in tracked]
    assert all(
        getattr(props, "property", None) != EventPropertyEnum.CANCELLED_BY_USER.value
        for _, props in tracked
    )


def test_a_run_ended_at_token_expiry_ends_its_session_as_stopped(
    gitlab_workflow: GitLabWorkflow,
):
    """The tool-loop summary names an expiry a stop, as the audit does, not an abort."""
    expiry = asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED)

    assert gitlab_workflow._session_ending(type(expiry), expiry) == "stopped"


@pytest.mark.asyncio
async def test_aexit_at_a_token_expiry_that_arrives_while_langgraph_unwinds_drops_with_the_reason(
    billing_workflow: GitLabWorkflow,
    status_handler: AsyncMock,
    workflow_id: str,
):
    """An expiry that reaches the run while LangGraph's loop unwinds carries the loop's exit task too."""
    status_handler.get_workflow_status.return_value = "running"
    billing_workflow._deferred_statuses = {}
    expiry = _cancelled_while_langgraph_unwinds(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED)

    await billing_workflow.__aexit__(asyncio.CancelledError, expiry, None)

    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.DROP, drop_reason="token_expired"
    )


@pytest.mark.parametrize(
    "deferred_statuses,last_status_event,expected",
    [
        # A pending deferred status wins over the event cached by the last PATCH.
        pytest.param(
            {WorkflowStatusEventEnum.REQUIRE_INPUT: _DEFERRED_INPUT_FIRST_STEP},
            WorkflowStatusEventEnum.RESUME,
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            id="deferred_billable_wins_over_cached",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            id="cached_billable_when_nothing_deferred",
        ),
        pytest.param(
            {},
            WorkflowStatusEventEnum.RESUME,
            WorkflowStatusEventEnum.DROP,
            id="neither_billable_returns_drop",
        ),
        pytest.param(
            {},
            None,
            WorkflowStatusEventEnum.DROP,
            id="nothing_reached_returns_drop",
        ),
    ],
)
def test_final_status_event_drop_exit_bills_last_dws_billable_status(
    gitlab_workflow: GitLabWorkflow,
    deferred_statuses: dict,
    last_status_event: Optional[WorkflowStatusEventEnum],
    expected: WorkflowStatusEventEnum,
):
    """On a DROP exit, _final_status_event falls back to the last billable status DWS already reached."""
    gitlab_workflow._deferred_statuses = dict(deferred_statuses)
    gitlab_workflow._last_status_event = last_status_event

    assert (
        gitlab_workflow._final_status_event(
            asyncio.CancelledError, WorkflowStatusEventEnum.DROP
        )
        == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aexit_args,deferred_statuses,patch_error,track_error,last_status_event",
    [
        pytest.param(
            (None, None, None),
            {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH},
            None,
            None,
            None,
            id="clean_finish",
        ),
        pytest.param(
            (None, None, None),
            {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH},
            RuntimeError("PATCH failed"),
            None,
            None,
            id="clean_finish_patch_fails",
        ),
        pytest.param(
            (
                asyncio.CancelledError,
                asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                None,
            ),
            {},
            None,
            None,
            None,
            id="user_stop",
        ),
        # A user stop bills STOP itself, never a billable status cached from an
        # earlier point in the turn.
        pytest.param(
            (
                asyncio.CancelledError,
                asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                None,
            ),
            {},
            None,
            None,
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            id="user_stop_with_cached_require_input",
        ),
        pytest.param(
            (
                asyncio.CancelledError,
                asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                None,
            ),
            {},
            RuntimeError("PATCH failed"),
            None,
            None,
            id="user_stop_patch_fails",
        ),
        pytest.param(
            (None, None, None),
            {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH},
            None,
            RuntimeError("tracking failed"),
            None,
            id="clean_finish_tracking_fails",
        ),
    ],
)
async def test_completion_bills_exactly_once(
    billing_workflow: GitLabWorkflow,
    billing_event_client: Mock,
    status_handler: AsyncMock,
    aexit_args: tuple,
    deferred_statuses: dict,
    patch_error: Optional[Exception],
    track_error: Optional[Exception],
    last_status_event: Optional[WorkflowStatusEventEnum],
):
    """Billing runs exactly once per completion, and the status PATCH is still sent when tracking raises."""
    status_handler.update_workflow_status.side_effect = patch_error
    status_handler.get_workflow_status.return_value = "finished"
    billing_workflow._deferred_statuses = dict(deferred_statuses)
    billing_workflow._last_status_event = last_status_event

    with patch.object(
        billing_workflow,
        "_track_tool_loop_session_summary",
        side_effect=track_error,
    ):
        try:
            await billing_workflow.__aexit__(*aexit_args)
        except RuntimeError as error:
            # Only a clean exit reraises completion errors.
            assert aexit_args[0] is None
            assert error in (patch_error, track_error)

    billing_event_client.send_billing_event.assert_called_once()
    status_handler.update_workflow_status.assert_awaited_once()
    status_handler.get_workflow_status.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch_error,reraise_errors,expected_logged",
    [
        pytest.param(
            RuntimeError("PATCH failed"),
            True,
            ["tracking failed"],
            id="both_fail_reraised",
        ),
        pytest.param(
            RuntimeError("PATCH failed"),
            False,
            ["tracking failed", "PATCH failed"],
            id="both_fail_swallowed",
        ),
        pytest.param(None, True, [], id="patch_succeeds"),
    ],
)
async def test_handle_completion_logs_tracking_error_hidden_by_patch_error(
    billing_workflow: GitLabWorkflow,
    status_handler: AsyncMock,
    workflow_id: str,
    patch_error: Optional[Exception],
    reraise_errors: bool,
    expected_logged: list[str],
):
    """A tracking error hidden by a failed status PATCH is logged, not left only as the PATCH error's ``__context__``.

    The PATCH error is the one that propagates (or is swallowed and logged). When the PATCH succeeds, nothing hides the
    tracking error, so it propagates as is and is not logged twice.
    """
    tracking_error = RuntimeError("tracking failed")
    status_handler.update_workflow_status.side_effect = patch_error
    billing_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with (
        patch.object(
            billing_workflow,
            "_track_tool_loop_session_summary",
            side_effect=tracking_error,
        ),
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
        ) as mock_log_exception,
    ):
        if reraise_errors:
            with pytest.raises(RuntimeError) as raised:
                await billing_workflow._handle_completion(reraise_errors=True)
            assert raised.value is (patch_error or tracking_error)
        else:
            await billing_workflow._handle_completion(reraise_errors=False)

    logged = [str(c.args[0]) for c in mock_log_exception.call_args_list]
    assert logged == expected_logged
    for arg in mock_log_exception.call_args_list:
        assert arg.kwargs["extra"]["workflow_id"] == workflow_id
    status_handler.update_workflow_status.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses,expected_status_event",
    [
        pytest.param(
            {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH},
            WorkflowStatusEventEnum.FINISH,
            id="finish",
        ),
        pytest.param(
            {
                WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL
            },
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            id="tool_call_approval",
        ),
        # ON_COMPLETION entries flush before ON_NEXT_CHECKPOINT ones, so the
        # latter is what Rails ends up with.
        pytest.param(
            {
                WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: _DEFERRED_TOOL_APPROVAL,
                WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH,
            },
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            id="finish_then_tool_call_approval",
        ),
    ],
)
async def test_handle_completion_bills_status_the_flush_leaves_cached(
    gitlab_workflow: GitLabWorkflow,
    workflow_id: str,
    deferred_statuses: dict,
    expected_status_event: WorkflowStatusEventEnum,
):
    """The status billed before the flush is the one ``_last_status_event`` holds after it, as before this change."""
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._last_status_event = WorkflowStatusEventEnum.START
    gitlab_workflow._deferred_statuses = dict(deferred_statuses)

    with patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track:
        await gitlab_workflow._handle_completion()

    assert gitlab_workflow._last_status_event == expected_status_event
    mock_track.assert_awaited_once_with(
        BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS[expected_status_event], None, None
    )
    status_handler.get_workflow_status.assert_not_called()
    assert status_handler.update_workflow_status.await_count == len(deferred_statuses)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_status_event,executor_status,expect_warning",
    [
        pytest.param(
            WorkflowStatusEventEnum.RESUME, "finished", True, id="billable_report"
        ),
        pytest.param(
            WorkflowStatusEventEnum.DROP, "failed", False, id="non_billable_report"
        ),
        pytest.param(None, "finished", False, id="no_dws_status"),
    ],
)
async def test_handle_completion_logs_executor_status_mismatch(
    gitlab_workflow: GitLabWorkflow,
    workflow_id: str,
    last_status_event: Optional[WorkflowStatusEventEnum],
    executor_status: str,
    expect_warning: bool,
):
    """The fallback GET logs a status that contradicts DWS on billability, without an extra request."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = executor_status
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._last_status_event = last_status_event

    with (
        patch.object(gitlab_workflow, "_track_workflow_completion"),
        capture_logs() as cap_logs,
    ):
        await gitlab_workflow._handle_completion()

    status_handler.get_workflow_status.assert_awaited_once()
    mismatches = [
        log
        for log in cap_logs
        if log["event"] == "Executor-reported workflow status differs from DWS status"
    ]
    if expect_warning:
        assert last_status_event is not None
        assert mismatches == [
            {
                "event": "Executor-reported workflow status differs from DWS status",
                "log_level": "warning",
                "workflow_id": workflow_id,
                "executor_reported_status": executor_status,
                "dws_status_event": last_status_event.value,
            }
        ]
    else:
        assert mismatches == []


@pytest.mark.asyncio
async def test_handle_completion_offline_mode_caches_exit_status(
    gitlab_workflow: GitLabWorkflow,
):
    """Offline mode sends nothing, but an exception exit still caches its status event, as before."""
    gitlab_workflow._offline_mode = "true"
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler

    with patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track:
        await gitlab_workflow._handle_completion(
            RuntimeError,
            RuntimeError("boom"),
            reraise_errors=False,
            exit_status_event=WorkflowStatusEventEnum.DROP,
        )

    assert gitlab_workflow._last_status_event == WorkflowStatusEventEnum.DROP
    status_handler.update_workflow_status.assert_not_called()
    mock_track.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("offline_mode", [False, True])
async def test_handle_completion_exception_exit_without_exit_status_drops(
    gitlab_workflow: GitLabWorkflow, workflow_id: str, offline_mode: bool
):
    """An exception exit that omits its exit status is a caller bug: it is logged, not raised (which would replace the
    original teardown exception), and the session ends as DROP so Rails still hears of it."""
    gitlab_workflow._offline_mode = "true" if offline_mode else None
    gitlab_workflow._last_status_event = WorkflowStatusEventEnum.REQUIRE_INPUT
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler

    with (
        patch.object(gitlab_workflow, "_track_workflow_completion") as mock_track,
        capture_logs() as cap_logs,
    ):
        await gitlab_workflow._handle_completion(
            RuntimeError, RuntimeError("boom"), reraise_errors=False
        )

    assert {
        "event": "Exception exit without an exit status event; ending the session as DROP",
        "log_level": "error",
        "workflow_id": workflow_id,
        "exc_type": "RuntimeError",
    } in cap_logs
    assert gitlab_workflow._last_status_event == WorkflowStatusEventEnum.DROP
    if offline_mode:
        status_handler.update_workflow_status.assert_not_called()
        mock_track.assert_not_called()
    else:
        status_handler.update_workflow_status.assert_awaited_once_with(
            workflow_id, WorkflowStatusEventEnum.DROP
        )
        # DROP still bills the billable status DWS already reached.
        mock_track.assert_awaited_once_with(
            WorkflowStatusEnum.INPUT_REQUIRED, RuntimeError, ANY
        )


@pytest.mark.asyncio
async def test_aexit_clean_exit_propagates_completion_error(gitlab_workflow):
    """On a clean exit there is no original exception to preserve, so a completion failure must surface rather than
    silently leaving Rails out of sync."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.get_workflow_status.side_effect = RuntimeError("status fetch failed")
    gitlab_workflow._status_handler = status_handler

    with pytest.raises(RuntimeError, match="status fetch failed"):
        await gitlab_workflow.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_aexit_exception_exit_swallows_completion_error(gitlab_workflow):
    """On a failure exit the completion error must not replace the original teardown exception: __aexit__ returns
    without raising (so the original propagates) after the DROP transition."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.get_workflow_status.side_effect = RuntimeError("status fetch failed")
    gitlab_workflow._status_handler = status_handler

    with (
        patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
        ) as mock_log_exception,
        # The mock replaces _update_workflow_status_safely entirely, so
        # _update_workflow_status never runs and _last_status_event stays
        # the entry's START.  That reflects this test double, not the real failure
        # path: production _update_workflow_status caches the event before
        # the Rails call, so a failed DROP update still leaves DROP cached
        # (DROP is not billable, so completion still looks up Rails).  The
        # completion path therefore falls through to the remote status
        # lookup, which also fails.  The mock returns False like the real
        # method always does.
        patch.object(
            gitlab_workflow,
            "_update_workflow_status_safely",
            return_value=False,
        ) as mock_update_safely,
    ):
        suppressed = await gitlab_workflow.__aexit__(
            ValueError, ValueError("graph blew up"), None
        )

    assert not suppressed
    mock_update_safely.assert_awaited_once_with(WorkflowStatusEventEnum.DROP)
    assert gitlab_workflow._last_status_event == WorkflowStatusEventEnum.START
    status_handler.get_workflow_status.assert_awaited_once_with(
        workflow_id=gitlab_workflow._workflow_id
    )
    logged = [c[0][0] for c in mock_log_exception.call_args_list]
    assert any(
        isinstance(e, RuntimeError) and str(e) == "status fetch failed" for e in logged
    )


@pytest.mark.asyncio
async def test_aexit_teardown_error_branch_swallows_completion_error(gitlab_workflow):
    """A completed workflow whose deferred FINISH also fails still suppresses the benign teardown error instead of
    surfacing the FINISH failure in its place."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    status_handler.update_workflow_status.side_effect = RuntimeError("PATCH failed")
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
    ) as mock_log_exception:
        suppressed = await gitlab_workflow.__aexit__(
            RuntimeError, RuntimeError("stream closed"), None
        )

    assert suppressed is True
    logged = [c[0][0] for c in mock_log_exception.call_args_list]
    assert any(isinstance(e, RuntimeError) and str(e) == "PATCH failed" for e in logged)


@pytest.mark.asyncio
async def test_aexit_clean_success_fires_deferred_finish(gitlab_workflow, workflow_id):
    """A clean completion (no teardown exception) fires the deferred FINISH via the online-mode completion branch, not
    the teardown-error path."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        await gitlab_workflow.__aexit__(None, None, None)

    status_handler.update_workflow_status.assert_awaited_once_with(
        workflow_id, WorkflowStatusEventEnum.FINISH
    )
    assert WorkflowStatusEventEnum.FINISH not in gitlab_workflow._deferred_statuses


@pytest.mark.asyncio
async def test_aexit_with_checkpoint_error_does_not_fire_deferred_finish(
    gitlab_workflow, workflow_id
):
    """A completion with checkpoint error does not fires the deferred FINISH."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        await gitlab_workflow.__aexit__(
            CheckpointSaveError, CheckpointSaveError("Failed to save checkpoint"), None
        )

    calls = [c.args[1] for c in status_handler.update_workflow_status.call_args_list]
    assert WorkflowStatusEventEnum.DROP in calls
    assert WorkflowStatusEventEnum.FINISH not in calls
    assert (
        gitlab_workflow._deferred_statuses.get(WorkflowStatusEventEnum.FINISH)
        == _DEFERRED_FINISH
    )


@pytest.mark.asyncio
async def test_aexit_finishes_completed_workflow_despite_teardown_error(
    gitlab_workflow, workflow_id
):
    """A completed workflow (pending FINISH) is finished, not dropped, even when __aexit__ receives a teardown
    exception; the exception is suppressed."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        suppressed = await gitlab_workflow.__aexit__(
            RuntimeError, RuntimeError("stream closed"), None
        )

    assert suppressed is True
    calls = [c.args[1] for c in status_handler.update_workflow_status.call_args_list]
    assert WorkflowStatusEventEnum.FINISH in calls
    assert WorkflowStatusEventEnum.DROP not in calls


@pytest.mark.asyncio
async def test_aexit_pending_finish_oversized_save_fails_loudly(
    gitlab_workflow, workflow_id
):
    """An oversized terminal checkpoint save must not be suppressed by the pending-finish branch: the workflow is
    dropped, no FINISH fires, no completion is tracked, and the exception propagates (see !6528)."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }
    error = OutgoingMessageTooLargeError(OUTGOING_MESSAGE_TOO_LARGE)

    with (
        patch.object(gitlab_workflow, "_track_workflow_completion") as mock_completion,
        patch.object(gitlab_workflow, "_handle_workflow_exception") as mock_exception,
        patch.object(gitlab_workflow, "_handle_completion") as mock_handle_completion,
    ):
        suppressed = await gitlab_workflow.__aexit__(type(error), error, None)

    assert not suppressed
    mock_completion.assert_not_called()
    mock_exception.assert_awaited_once()
    # The exit status PATCH is sent by _handle_completion, after billing is settled.
    mock_handle_completion.assert_awaited_once_with(
        type(error),
        error,
        reraise_errors=False,
        exit_status_event=WorkflowStatusEventEnum.DROP,
    )
    status_handler.update_workflow_status.assert_not_called()


@pytest.mark.asyncio
async def test_aexit_teardown_error_path_survives_finish_patch_failure(
    gitlab_workflow, workflow_id
):
    """If the deferred FINISH PATCH raises during the teardown-error path, the FINISH failure is logged rather than
    surfaced, and the original teardown exception's handling (suppression) is preserved."""
    status_handler = AsyncMock()
    status_handler.update_workflow_status.side_effect = RuntimeError("rails down")
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        result = await gitlab_workflow.__aexit__(
            RuntimeError, RuntimeError("stream closed"), None
        )

    assert result is True


@pytest.mark.asyncio
async def test_aexit_completed_workflow_reraises_cancellation(
    gitlab_workflow, workflow_id
):
    """Cancellation is never swallowed: a completed workflow is still finished,
    but the CancelledError propagates (not suppressed)."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        suppressed = await gitlab_workflow.__aexit__(
            asyncio.CancelledError, asyncio.CancelledError(), None
        )

    assert suppressed is False
    calls = [c.args[1] for c in status_handler.update_workflow_status.call_args_list]
    assert WorkflowStatusEventEnum.FINISH in calls
    assert WorkflowStatusEventEnum.STOP not in calls
    assert WorkflowStatusEventEnum.DROP not in calls


@pytest.mark.asyncio
async def test_aexit_drops_when_answer_checkpoint_save_failed(
    gitlab_workflow, internal_event_client, workflow_id
):
    """A pending FINISH must not suppress a CheckpointSaveError: with FINISH deferred, the failed save IS the answer
    checkpoint, so the session drops instead of finishing without its answer (issue 627533)."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    error = CheckpointSaveError("Failed to save checkpoint")
    with patch.object(gitlab_workflow, "_handle_completion") as mock_handle_completion:
        suppressed = await gitlab_workflow.__aexit__(CheckpointSaveError, error, None)

    assert not suppressed
    # The exit status PATCH is sent by _handle_completion, after billing is settled.
    mock_handle_completion.assert_awaited_once_with(
        CheckpointSaveError,
        error,
        reraise_errors=False,
        exit_status_event=WorkflowStatusEventEnum.DROP,
    )
    status_handler.update_workflow_status.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aexit_finishes_when_answer_checkpoint_save_timed_out(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    workflow_id,
):
    """A terminal checkpoint save that times out on the DWS side reaches __aexit__ as itself, not as
    CheckpointSaveError: the executor may still have saved it, so the pending FINISH finishes the session."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }
    http_client.apost.side_effect = ExecutorRequestTimeoutError(
        "POST", "/api/v4/ai/duo_workflows/workflows/1/checkpoints", 60.0
    )

    with pytest.raises(ExecutorRequestTimeoutError) as raised:
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": None}},
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    with patch.object(gitlab_workflow, "_track_workflow_completion"):
        suppressed = await gitlab_workflow.__aexit__(
            type(raised.value), raised.value, None
        )

    assert suppressed is True
    calls = [c.args[1] for c in status_handler.update_workflow_status.call_args_list]
    assert WorkflowStatusEventEnum.FINISH in calls
    assert WorkflowStatusEventEnum.DROP not in calls


@pytest.mark.asyncio
async def test_created_status_with_no_checkpoint_succeeds(
    http_client,
    workflow_id,
    workflow_type,
):
    workflow_config = {
        "first_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.CREATED,
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: RunnableConfig = {"configurable": {}}

    # This should succeed and return START event
    status_event, event_property = await gitlab_workflow._get_initial_status_event(
        config
    )

    assert status_event == WorkflowStatusEventEnum.START
    assert event_property == EventPropertyEnum.WORKFLOW_ID


@pytest.mark.asyncio
async def test_created_status_with_existing_checkpoint_raises_error(
    http_client,
    workflow_id,
    workflow_type,
):
    mock_checkpoint = {"checkpoint": "test_checkpoint_data"}
    workflow_config = {
        "first_checkpoint": mock_checkpoint,
        "workflow_status": WorkflowStatusEnum.CREATED,
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: RunnableConfig = {"configurable": {}}

    with pytest.raises(UnsupportedStatusEvent) as exc_info:
        await gitlab_workflow._get_initial_status_event(config)

    assert "Workflow with status 'created' should not have existing checkpoints" in str(
        exc_info.value
    )
    assert f"Found checkpoint: {mock_checkpoint}" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        WorkflowStatusEnum.FINISHED,
        WorkflowStatusEnum.STOPPED,
        WorkflowStatusEnum.INPUT_REQUIRED,
        WorkflowStatusEnum.IDLE,
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
    ],
)
async def test_track_workflow_completion_with_billing_event(
    gitlab_workflow,
    workflow_id,
    workflow_type,
    billing_event_service,
    billing_event_client,
    mock_user,
    mock_llm_operations,
    status,
):
    """Test that workflow completion triggers billing event for trackable statuses."""
    current_user.set(mock_user)
    gitlab_workflow._billing_event_service = billing_event_service

    await gitlab_workflow._track_workflow_completion(status)

    billing_event_client.send_billing_event.assert_called_once_with(
        mock_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "GitLabWorkflow",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "workflow_id": workflow_id,
            "feature_qualified_name": workflow_type.feature_qualified_name,
            "feature_ai_catalog_item": workflow_type.feature_ai_catalog_item,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": mock_llm_operations,
            "tool_names": [],
            "orbit_called": False,
        },
    )


@pytest.mark.asyncio
async def test_track_workflow_completion_with_non_billable_status(
    gitlab_workflow,
    billing_event_service,
    billing_event_client,
):
    """Test that workflow completion doesn't trigger billing event for non-trackable statuses."""
    gitlab_workflow._billing_event_service = billing_event_service

    await gitlab_workflow._track_workflow_completion("some_other_status")

    billing_event_client.send_billing_event.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_llm_operations")
@pytest.mark.parametrize(
    ("tracked", "expected_success_logs"),
    [(True, 1), (False, 0)],
)
async def test_track_workflow_completion_logs_success_only_when_tracked(
    gitlab_workflow,
    billing_event_service,
    billing_event_client,
    mock_user,
    tracked,
    expected_success_logs,
):
    """Test that the success log is only emitted when the billing event was actually tracked, e.g. not when billing
    events are disabled."""
    current_user.set(mock_user)
    gitlab_workflow._billing_event_service = billing_event_service
    billing_event_client.send_billing_event.return_value = tracked

    with capture_logs() as cap_logs:
        await gitlab_workflow._track_workflow_completion(WorkflowStatusEnum.FINISHED)

    billing_event_client.send_billing_event.assert_called_once()
    success_logs = [
        log
        for log in cap_logs
        if log["event"].startswith("Successfully sent billing event for workflow")
    ]
    assert len(success_logs) == expected_success_logs


@pytest.mark.asyncio
async def test_track_workflow_completion_with_orbit_called(
    gitlab_workflow,
    workflow_id,
    workflow_type,
    billing_event_service,
    billing_event_client,
    mock_user,
):
    """Test that orbit_called=True is passed to billing when orbit tools were used."""
    current_user.set(mock_user)
    gitlab_workflow._billing_event_service = billing_event_service
    gitlab_workflow._orbit_called = True

    operations = [
        {
            "token_count": 100,
            "model_id": "claude-3-sonnet",
            "model_engine": "anthropic",
            "model_provider": "anthropic",
            "prompt_tokens": 80,
            "completion_tokens": 20,
        },
    ]
    llm_operations.set(operations)

    await gitlab_workflow._track_workflow_completion(WorkflowStatusEnum.FINISHED)

    mock_llm_operations = [
        LLMOperation.model_validate(op).model_dump() for op in operations
    ]
    billing_event_client.send_billing_event.assert_called_once_with(
        mock_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "GitLabWorkflow",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "workflow_id": workflow_id,
            "feature_qualified_name": workflow_type.feature_qualified_name,
            "feature_ai_catalog_item": workflow_type.feature_ai_catalog_item,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": mock_llm_operations,
            "tool_names": [],
            "orbit_called": True,
        },
    )


@pytest.mark.asyncio
async def test_track_workflow_completion_with_source_type(
    gitlab_workflow,
    workflow_config,
    billing_event_service,
    billing_event_client,
    mock_user,
):
    """Test that the workflow source_type is passed to billing metadata as source."""
    current_user.set(mock_user)
    gitlab_workflow._billing_event_service = billing_event_service
    workflow_config["source_type"] = "merge_request_code_conflict"
    llm_operations.set(
        [
            {
                "token_count": 100,
                "model_id": "claude-3-sonnet",
                "model_engine": "anthropic",
                "model_provider": "anthropic",
                "prompt_tokens": 80,
                "completion_tokens": 20,
            },
        ]
    )

    await gitlab_workflow._track_workflow_completion(WorkflowStatusEnum.FINISHED)

    metadata = billing_event_client.send_billing_event.call_args.kwargs["metadata"]
    assert metadata["source"] == "merge_request_code_conflict"


class TestGetOrbitToolCalls:
    def test_no_tool_calls(self):
        checkpoint = {"channel_values": {"ui_chat_log": []}}
        assert _get_orbit_tool_calls(checkpoint) is False

    def test_no_orbit_tools(self):
        checkpoint = {
            "channel_values": {
                "ui_chat_log": [
                    {"tool_info": {"name": "read_file", "args": {}}},
                    {"tool_info": {"name": "run_command", "args": {}}},
                ]
            }
        }
        assert _get_orbit_tool_calls(checkpoint) is False

    def test_with_orbit_tool(self):
        checkpoint = {
            "channel_values": {
                "ui_chat_log": [
                    {"tool_info": {"name": "read_file", "args": {}}},
                    {"tool_info": {"name": "orbit_search", "args": {}}},
                ]
            }
        }
        assert _get_orbit_tool_calls(checkpoint) is True

    def test_missing_channel_values(self):
        checkpoint = {}
        assert _get_orbit_tool_calls(checkpoint) is False

    def test_entries_without_tool_info(self):
        checkpoint = {
            "channel_values": {
                "ui_chat_log": [
                    {"tool_info": None},
                    {"message_type": "agent"},
                ]
            }
        }
        assert _get_orbit_tool_calls(checkpoint) is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_sets_orbit_called_when_orbit_tool_present(
    gitlab_workflow, http_client, checkpoint_metadata
):
    """Test that aput sets _orbit_called when checkpoint contains orbit tool calls."""
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = {
        "id": "new-id",
        "channel_values": {
            "ui_chat_log": [{"tool_info": {"name": "orbit_search", "args": {}}}]
        },
    }
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    assert gitlab_workflow._orbit_called is False
    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )
    assert gitlab_workflow._orbit_called is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id")
async def test_aput_does_not_reset_orbit_called_once_set(
    gitlab_workflow, http_client, checkpoint_metadata
):
    """Test that _orbit_called stays True once set, even if subsequent checkpoints have no orbit tools."""
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    gitlab_workflow._orbit_called = True
    checkpoint = {
        "id": "new-id",
        "channel_values": {
            "ui_chat_log": [{"tool_info": {"name": "read_file", "args": {}}}]
        },
    }
    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )
    assert gitlab_workflow._orbit_called is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("workflow_id", "workflow_type")
async def test_track_workflow_completion_includes_duration_seconds(
    gitlab_workflow,
    internal_event_client: Mock,
):
    """Test that completion events include duration_seconds when _flow_start_time is set."""
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = Mock()
    gitlab_workflow._flow_start_time = 1000.0

    with patch("duo_workflow_service.checkpointer.gitlab_workflow.time") as mock_time:
        mock_time.time.return_value = 1005.5
        await gitlab_workflow._track_workflow_completion("finished")

    internal_event_client.track_event.assert_called_once()
    call_kwargs = internal_event_client.track_event.call_args[1]
    additional_props = call_kwargs["additional_properties"]

    assert additional_props.extra["duration_seconds"] == 5.5
    assert additional_props.label == EventLabelEnum.WORKFLOW_FINISH_LABEL.value
    assert call_kwargs["event_name"] == EventEnum.WORKFLOW_FINISH_SUCCESS.value


@pytest.mark.asyncio
async def test_track_workflow_completion_without_start_time(
    gitlab_workflow,
    internal_event_client: Mock,
):
    """Test that completion events omit duration_seconds when _flow_start_time is not set."""
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = Mock()

    await gitlab_workflow._track_workflow_completion("finished")

    internal_event_client.track_event.assert_called_once()
    call_kwargs = internal_event_client.track_event.call_args[1]
    additional_props = call_kwargs["additional_properties"]

    assert "duration_seconds" not in additional_props.extra


@pytest.mark.asyncio
async def test_aget_tuple_with_latest_checkpoint(
    http_client,
    workflow_id,
    workflow_type,
    checkpoint_data,
):
    """Test aget_tuple uses latestCheckpoint when available."""
    latest_checkpoint = {
        "threadTs": "latest-id",
        "parentTs": None,
        "checkpoint": json.dumps(checkpoint_data[0]["checkpoint"], cls=CustomEncoder),
        "metadata": json.dumps(checkpoint_data[0]["metadata"], cls=CustomEncoder),
    }

    workflow_config = {
        "first_checkpoint": None,
        "latest_checkpoint": latest_checkpoint,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert isinstance(result, CheckpointTuple)
    assert result.checkpoint == checkpoint_data[0]["checkpoint"]
    assert result.metadata == checkpoint_data[0]["metadata"]

    # Should not call the API when latestCheckpoint is available
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
async def test_aget_tuple_with_compressed_latest_checkpoint(
    http_client,
    workflow_id,
    workflow_type,
    checkpoint_data,
):
    """Test aget_tuple decompresses compressedCheckpoint from GraphQL latestCheckpoint (19.0+)."""
    compressed = compress_checkpoint(checkpoint_data[0]["checkpoint"])
    latest_checkpoint = {
        "threadTs": "latest-id",
        "parentTs": None,
        "compressedCheckpoint": compressed,
        "metadata": json.dumps(checkpoint_data[0]["metadata"], cls=CustomEncoder),
    }

    workflow_config = {
        "first_checkpoint": None,
        "latest_checkpoint": latest_checkpoint,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert isinstance(result, CheckpointTuple)
    assert result.checkpoint == checkpoint_data[0]["checkpoint"]
    assert result.metadata == checkpoint_data[0]["metadata"]

    # Should not call the API when latestCheckpoint is available
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current_thread, expected",
    [
        pytest.param(4, 4, id="19.4_selects_currentThread"),
        pytest.param(None, 0, id="older_gitlab_omits_it"),
    ],
)
async def test_aget_tuple_hydrates_current_thread_from_graphql_latest_checkpoint(
    http_client,
    workflow_id,
    workflow_type,
    checkpoint_data,
    current_thread,
    expected,
):
    """A GraphQL resume must restore current_thread, or later writes land in the wrong group.

    See https://gitlab.com/gitlab-org/gitlab/-/issues/619496. The payload here is
    shaped like a real latestCheckpoint response (camelCase), unlike the REST tests.
    """
    latest_checkpoint = {
        "threadTs": "latest-id",
        "parentTs": None,
        "compressedCheckpoint": compress_checkpoint(checkpoint_data[0]["checkpoint"]),
        "metadata": json.dumps(checkpoint_data[0]["metadata"], cls=CustomEncoder),
    }
    if current_thread is not None:
        latest_checkpoint["currentThread"] = current_thread

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        {
            "first_checkpoint": None,
            "latest_checkpoint": latest_checkpoint,
            "workflow_status": "created",
            "agent_privileges_names": ["read_repository"],
            "pre_approved_agent_privileges_names": [],
            "mcp_enabled": True,
            "incremental_checkpoints_enabled": True,
            "allow_agent_to_request_user": True,
            "archived": False,
            "stalled": False,
        },
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}
    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert _incremental_state(gitlab_workflow).current_thread == expected
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
async def test_aget_tuple_returns_none_when_no_first_checkpoint_and_no_latest_checkpoint(
    http_client,
    workflow_id,
    workflow_type,
):
    """Test aget_tuple returns None when first_checkpoint is None and latest_checkpoint is not set."""
    workflow_config = {
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    result = await gitlab_workflow.aget_tuple(config)

    assert result is None


@pytest.mark.asyncio
async def test_archived_workflow_raises_error(
    http_client,
    workflow_id,
    workflow_type,
):
    """Test that archived workflows raise UnrecoverableWorkflowException."""
    workflow_config = {
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": True,
        "stalled": False,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    with pytest.raises(UnrecoverableWorkflowException) as exc_info:
        await gitlab_workflow._get_initial_status_event(config)

    assert (
        "Archived workflow can not be executed. Please create a new workflow."
        in str(exc_info.value)
    )
    # The gRPC layer reports `type(last_error).__name__`, which resolves to the cause.
    assert isinstance(exc_info.value.__cause__, UnsupportedStatusEvent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_status,expected_event",
    [
        ("running", WorkflowStatusEventEnum.RETRY),
        ("failed", WorkflowStatusEventEnum.RETRY),
        ("input_required", WorkflowStatusEventEnum.RESUME),
        ("idle", WorkflowStatusEventEnum.RESUME),
        ("stopped", WorkflowStatusEventEnum.STOP_RECOVERY),
    ],
)
async def test_stalled_workflow_is_not_rejected(
    http_client,
    workflow_id,
    workflow_type,
    workflow_status,
    expected_event,
):
    """Rails reports `stalled` for the whole window between `start` and the first checkpoint, so it must never reject a
    run.

    The wire event stays whatever the current Rails status accepts; starting the graph fresh is the caller's decision.
    """
    workflow_config = {
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": workflow_status,
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": True,
    }

    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    config: CustomRunnableConfig = {"configurable": {"thread_id": workflow_id}}

    status_event, _ = await gitlab_workflow._get_initial_status_event(config)

    assert status_event == expected_event


@pytest.mark.asyncio
async def test_track_workflow_completion_includes_response_schema_tracking(
    gitlab_workflow,
    internal_event_client: Mock,
):
    """Test that completion event includes response schema tracking data from ContextVar."""
    from duo_workflow_service.tracking.response_schema_tracking_context import (
        response_schema_tracking_results,
    )

    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_client = Mock()

    token = response_schema_tracking_results.set(
        {
            "fix_pipeline_decide_approach": {
                "failure_category": "test_failure",
                "suggested_fix_type": "code_fix",
            }
        }
    )
    try:
        await gitlab_workflow._track_workflow_completion("finished")
    finally:
        response_schema_tracking_results.reset(token)

    internal_event_client.track_event.assert_called_once()
    call_kwargs = internal_event_client.track_event.call_args[1]
    additional_props = call_kwargs["additional_properties"]

    assert additional_props.extra["fix_pipeline_decide_approach_output"] == json.dumps(
        {"failure_category": "test_failure", "suggested_fix_type": "code_fix"}
    )


@pytest.mark.asyncio
async def test_track_workflow_completion_omits_tracking_when_absent(
    gitlab_workflow,
    internal_event_client: Mock,
):
    """Test that completion event has no tracking data when no components tracked."""
    from duo_workflow_service.tracking.response_schema_tracking_context import (
        response_schema_tracking_results,
    )

    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_client = Mock()

    token = response_schema_tracking_results.set({})
    try:
        await gitlab_workflow._track_workflow_completion("finished")
    finally:
        response_schema_tracking_results.reset(token)

    internal_event_client.track_event.assert_called_once()
    call_kwargs = internal_event_client.track_event.call_args[1]
    additional_props = call_kwargs["additional_properties"]

    assert "fix_pipeline_decide_approach_output" not in additional_props.extra


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        WorkflowStatusEnum.FINISHED,
        WorkflowStatusEnum.STOPPED,
        WorkflowStatusEnum.INPUT_REQUIRED,
        WorkflowStatusEnum.IDLE,
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
    ],
)
async def test_track_workflow_completion_with_billing_event_includes_tool_names(
    gitlab_workflow,
    workflow_id,
    workflow_type,
    billing_event_service,
    billing_event_client,
    mock_user,
    mock_llm_operations,
    status,
):
    """Test that tool names accumulated during workflow are passed to billing event."""
    current_user.set(mock_user)
    gitlab_workflow._billing_event_service = billing_event_service

    # Simulate tools that were executed during the workflow
    init_tool_executions()
    tool_executions.get().append("read_file")
    tool_executions.get().append("write_file")
    tool_executions.get().append("read_file")

    await gitlab_workflow._track_workflow_completion(status)

    billing_event_client.send_billing_event.assert_called_once_with(
        mock_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "GitLabWorkflow",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "feature_qualified_name": workflow_type.feature_qualified_name,
            "feature_ai_catalog_item": workflow_type.feature_ai_catalog_item,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": mock_llm_operations,
            "tool_names": ["read_file", "write_file", "read_file"],
            "orbit_called": False,
            "workflow_id": workflow_id,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        pytest.param("finished", id="finished"),
        # The run that ends IDLE is a whole turn of a session that stays open.
        pytest.param(WorkflowStatusEnum.IDLE, id="idle"),
    ],
)
async def test_track_workflow_completion_fires_orbit_session_summary(
    gitlab_workflow,
    internal_event_client,
    workflow_id,
    workflow_type,
    status,
):
    """Test that orbit_dap_session_summary fires when orbit tools were used."""
    from lib.context.orbit import orbit_tool_call_count, total_tool_call_count

    gitlab_workflow._internal_event_client = internal_event_client

    orbit_tool_call_count.set(3)
    total_tool_call_count.set(7)

    await gitlab_workflow._track_workflow_completion(status)

    assert internal_event_client.track_event.call_count == 2

    orbit_calls = [
        c
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"] == EventEnum.ORBIT_DAP_SESSION_SUMMARY.value
    ]
    assert len(orbit_calls) == 1
    orbit_call = orbit_calls[0]

    additional_props = orbit_call[1]["additional_properties"]
    assert additional_props.value == workflow_id
    assert additional_props.extra["workflow_type"] == workflow_type.value
    assert additional_props.extra["orbit_calls_count"] == 3
    assert additional_props.extra["non_orbit_tool_calls"] == 4
    assert additional_props.extra["total_tool_calls"] == 7


@pytest.mark.asyncio
async def test_track_workflow_completion_skips_orbit_summary_when_no_orbit_calls(
    gitlab_workflow,
    internal_event_client,
):
    """Test that orbit_dap_session_summary does NOT fire when no orbit tools were used."""
    from lib.context.orbit import orbit_tool_call_count, total_tool_call_count

    gitlab_workflow._internal_event_client = internal_event_client

    orbit_tool_call_count.set(0)
    total_tool_call_count.set(5)

    await gitlab_workflow._track_workflow_completion("finished")

    assert internal_event_client.track_event.call_count == 1
    call_args = internal_event_client.track_event.call_args
    assert call_args[1]["event_name"] != EventEnum.ORBIT_DAP_SESSION_SUMMARY.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pause_status",
    [
        WorkflowStatusEnum.INPUT_REQUIRED,
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
    ],
)
async def test_track_workflow_completion_skips_orbit_summary_on_pause(
    gitlab_workflow,
    internal_event_client,
    pause_status,
):
    """Orbit summary must not fire on pause statuses — counters reset on each resume, so firing here would produce
    partial summaries instead of one session-level summary."""
    from lib.context.orbit import orbit_tool_call_count, total_tool_call_count

    gitlab_workflow._internal_event_client = internal_event_client

    orbit_tool_call_count.set(2)
    total_tool_call_count.set(4)

    await gitlab_workflow._track_workflow_completion(pause_status)

    event_names = [
        c[1]["event_name"] for c in internal_event_client.track_event.call_args_list
    ]
    assert EventEnum.ORBIT_DAP_SESSION_SUMMARY.value not in event_names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_ending"),
    [
        pytest.param("finished", "success", id="finished"),
        # A gracefully handled user stop raises nothing, so only the Rails status
        # distinguishes it from a normal finish.
        pytest.param("stopped", "stopped", id="stopped"),
        # A turn that ends with the session still open is reported per turn.
        pytest.param(WorkflowStatusEnum.IDLE, "idle", id="idle"),
    ],
)
async def test_track_workflow_completion_fires_tool_loop_session_summary(
    gitlab_workflow,
    internal_event_client,
    workflow_id,
    workflow_type,
    status,
    expected_ending,
):
    """Test that duo_workflow_tool_loop_session_summary fires when tools were used."""
    gitlab_workflow._internal_event_client = internal_event_client

    init_tool_loop_counters()
    record_tool_calls(
        [
            ("run_command", {"cmd": "git fetch"}, "fatal"),
            ("run_command", {"cmd": "git fetch"}, "fatal"),
            ("read_file", {"path": "a.py"}, "body"),
        ]
    )

    await gitlab_workflow._track_workflow_completion(status)

    summary_calls = [
        c
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"] == EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value
    ]
    assert len(summary_calls) == 1

    additional_props = summary_calls[0][1]["additional_properties"]
    assert additional_props.value == workflow_id
    assert additional_props.extra["workflow_type"] == workflow_type.value
    assert additional_props.extra["total_tool_calls"] == 3
    assert additional_props.extra["unique_tool_calls"] == 2
    assert additional_props.extra["max_consecutive_identical_calls"] == 2
    assert additional_props.extra["max_consecutive_identical_with_result"] == 2
    assert additional_props.extra["session_ending"] == expected_ending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initialise", "calls", "status"),
    [
        pytest.param(True, [], "finished", id="no-tools-ran"),
        # offline mode returns before init, so the counters are never installed
        pytest.param(False, [], "finished", id="counters-never-initialised"),
        # counters reset on each resume, so firing on pause reports partial figures
        pytest.param(
            True,
            [("grep", {"q": "x"}, "hit")],
            WorkflowStatusEnum.INPUT_REQUIRED,
            id="pause-input-required",
        ),
        pytest.param(
            True,
            [("grep", {"q": "x"}, "hit")],
            WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
            id="pause-plan-approval-required",
        ),
    ],
)
async def test_track_workflow_completion_skips_tool_loop_summary(
    gitlab_workflow,
    internal_event_client,
    initialise,
    calls,
    status,
):
    gitlab_workflow._internal_event_client = internal_event_client

    if initialise:
        init_tool_loop_counters()
        record_tool_calls(calls)
    else:
        tool_loop_stats.set(None)

    await gitlab_workflow._track_workflow_completion(status)

    event_names = [
        c[1]["event_name"] for c in internal_event_client.track_event.call_args_list
    ]
    assert EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value not in event_names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        pytest.param("failed", id="failed"),
        # A non-resumable exception can leave Rails on a status that is not itself
        # terminal (the DROP PATCH can race or fail); the exception is what makes
        # the session over, so it must still be summarised.
        pytest.param("running", id="running"),
        pytest.param(WorkflowStatusEnum.INPUT_REQUIRED, id="input-required"),
    ],
)
async def test_track_workflow_completion_fires_summaries_when_exception_ended_session(
    gitlab_workflow,
    internal_event_client,
    workflow_id,
    status,
):
    """`exc_type` opens the summary gate on its own: a non-resumable exception ends the session no matter which status
    Rails is left on, and only these paths can report a tool loop that died of recursion or a stuck agent."""
    from lib.context.orbit import orbit_tool_call_count, total_tool_call_count

    gitlab_workflow._internal_event_client = internal_event_client

    orbit_tool_call_count.set(2)
    total_tool_call_count.set(5)
    init_tool_loop_counters()
    record_tool_calls([("run_command", {"cmd": "git fetch"}, "fatal")] * 2)

    await gitlab_workflow._track_workflow_completion(
        status, GraphRecursionError, GraphRecursionError("recursion limit exceeded")
    )

    summary_calls = {
        c[1]["event_name"]: c[1]["additional_properties"]
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"]
        in (
            EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value,
            EventEnum.ORBIT_DAP_SESSION_SUMMARY.value,
        )
    }
    assert set(summary_calls) == {
        EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value,
        EventEnum.ORBIT_DAP_SESSION_SUMMARY.value,
    }

    tool_loop_props = summary_calls[EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value]
    assert tool_loop_props.value == workflow_id
    assert tool_loop_props.extra["total_tool_calls"] == 2
    assert tool_loop_props.extra["session_ending"] == "failure"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_type", "exc_value", "rails_status", "expected_ending"),
    [
        pytest.param(
            GraphRecursionError,
            GraphRecursionError("recursion limit of 600 exceeded"),
            "failed",
            "failure",
            id="recursion-limit",
        ),
        pytest.param(
            RuntimeError,
            RuntimeError("agent stuck"),
            "failed",
            "failure",
            id="generic-failure",
        ),
        # A user stop persists STOP to Rails, so the status the summary is gated
        # on comes back terminal *and* an exception is in flight -- the case that
        # used to emit the summary twice.
        pytest.param(
            asyncio.CancelledError,
            asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
            "stopped",
            "stopped",
            id="user-stop",
        ),
        pytest.param(
            asyncio.CancelledError,
            asyncio.CancelledError(),
            "failed",
            "aborted",
            id="task-abort",
        ),
        pytest.param(
            SessionAlreadyStopped,
            SessionAlreadyStopped(WorkflowStatusEventEnum.REQUIRE_INPUT, {}),
            "stopped",
            "stopped",
            id="stopped-in-gitlab",
        ),
    ],
)
async def test_aexit_fires_tool_loop_summary_once_on_terminal_failures(
    gitlab_workflow,
    internal_event_client,
    workflow_id,
    exc_type,
    exc_value,
    rails_status,
    expected_ending,
):
    """The endings a tool loop actually produces must be reported exactly once.

    A recursion-limit death or a stuck agent lands on a non-terminal Rails status, so gating the summary on that status
    alone made the sessions this metric exists to measure the only ones it could not see. The exception info is instead
    threaded into `_track_workflow_completion`, which both widens the gate and keeps the emission single: the earlier
    `__aexit__`-side call doubled up whenever the status was terminal too (user stop).
    """
    await _admitted(gitlab_workflow)
    gitlab_workflow._internal_event_client = internal_event_client
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = rails_status
    gitlab_workflow._status_handler = status_handler

    init_tool_loop_counters()
    record_tool_calls([("run_command", {"cmd": "git fetch"}, "fatal")] * 3)

    await gitlab_workflow.__aexit__(exc_type, exc_value, None)

    summary_calls = [
        c
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"] == EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value
    ]
    assert len(summary_calls) == 1

    props = summary_calls[0][1]["additional_properties"]
    assert props.value == workflow_id
    assert props.extra["total_tool_calls"] == 3
    assert props.extra["max_consecutive_identical_calls"] == 3
    assert props.extra["session_ending"] == expected_ending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_type", "exc_value"),
    [
        pytest.param(
            asyncio.CancelledError,
            asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
            id="infra-stop",
        ),
        pytest.param(
            InvalidRequestException,
            InvalidRequestException("empty goal"),
            id="invalid-request",
        ),
    ],
)
async def test_aexit_skips_tool_loop_summary_when_session_stays_resumable(
    gitlab_workflow,
    internal_event_client,
    exc_type,
    exc_value,
):
    """These endings leave the session running/resumable for a client reconnect.

    The counters reset on resume, so emitting here would report a fragment of the session and count the same work twice
    once the client comes back.
    """
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()

    init_tool_loop_counters()
    record_tool_calls([("grep", {"q": "x"}, "hit")])

    with patch.object(gitlab_workflow, "_reconcile_session_status", AsyncMock()):
        await gitlab_workflow.__aexit__(exc_type, exc_value, None)

    event_names = [
        c[1]["event_name"] for c in internal_event_client.track_event.call_args_list
    ]
    assert EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value not in event_names


@pytest.mark.asyncio
async def test_aexit_fires_tool_loop_summary_exactly_once_on_clean_exit(
    gitlab_workflow,
    internal_event_client,
):
    """The clean path emits via _track_workflow_completion; __aexit__ must not double up."""
    await _admitted(gitlab_workflow)
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._internal_event_client = internal_event_client

    init_tool_loop_counters()
    record_tool_calls([("grep", {"q": "x"}, "hit")])

    await gitlab_workflow.__aexit__(None, None, None)

    summary_calls = [
        c
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"] == EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value
    ]
    assert len(summary_calls) == 1
    assert summary_calls[0][1]["additional_properties"].extra["session_ending"] == (
        "success"
    )


@pytest.mark.asyncio
async def test_aexit_fires_tool_loop_summary_once_despite_teardown_error(
    gitlab_workflow,
    internal_event_client,
):
    """A completed workflow with a teardown error still finishes, and still reports once."""
    status_handler = AsyncMock()
    status_handler.get_workflow_status.return_value = "finished"
    gitlab_workflow._status_handler = status_handler
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._deferred_statuses = {
        WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH
    }

    init_tool_loop_counters()
    record_tool_calls([("grep", {"q": "x"}, "hit")])

    await gitlab_workflow.__aexit__(RuntimeError, RuntimeError("stream closed"), None)

    summary_calls = [
        c
        for c in internal_event_client.track_event.call_args_list
        if c[1]["event_name"] == EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY.value
    ]
    assert len(summary_calls) == 1


# ---------------------------------------------------------------------------
# _handle_completion called after every workflow exit (including exceptions)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_type", "exc_value"),
    [
        pytest.param(
            RuntimeError,
            RuntimeError("something went wrong"),
            id="generic-failure",
        ),
        pytest.param(
            asyncio.CancelledError,
            asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
            id="user-stop",
        ),
        pytest.param(
            asyncio.CancelledError,
            asyncio.CancelledError("task aborted"),
            id="task-abort",
        ),
    ],
)
async def test_aexit_calls_handle_completion_after_terminal_exception(
    gitlab_workflow,
    exc_type,
    exc_value,
):
    """_handle_completion must be called even when __aexit__ receives a terminal exception (DROP or STOP path), so that
    billing and tracking always fire on workflow exit regardless of how the session ended."""
    await _admitted(gitlab_workflow)
    gitlab_workflow._status_handler = AsyncMock()

    with patch.object(
        gitlab_workflow,
        "_handle_completion",
        new_callable=AsyncMock,
    ) as mock_completion:
        await gitlab_workflow.__aexit__(exc_type, exc_value, None)

    mock_completion.assert_awaited_once()


@pytest.mark.asyncio
async def test_aexit_does_not_call_handle_completion_for_infra_stop(
    gitlab_workflow,
):
    """Infrastructure-initiated stops return early before reaching _handle_completion — the session stays running for
    reconnect."""
    gitlab_workflow._status_handler = AsyncMock()

    with patch.object(
        gitlab_workflow,
        "_handle_completion",
        new_callable=AsyncMock,
    ) as mock_completion:
        await gitlab_workflow.__aexit__(
            asyncio.CancelledError,
            asyncio.CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
            None,
        )

    mock_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_aexit_does_not_call_handle_completion_for_invalid_request(
    gitlab_workflow,
):
    """InvalidRequestException returns early (session stays resumable) so _handle_completion must not be called."""
    gitlab_workflow._status_handler = AsyncMock()

    with (
        patch.object(gitlab_workflow, "_reconcile_session_status", AsyncMock()),
        patch.object(
            gitlab_workflow,
            "_handle_completion",
            new_callable=AsyncMock,
        ) as mock_completion,
    ):
        await gitlab_workflow.__aexit__(
            InvalidRequestException,
            InvalidRequestException("empty goal"),
            None,
        )

    mock_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_aexit_does_not_call_track_workflow_completion_in_offline_mode(
    gitlab_workflow,
):
    """In offline mode (USE_MEMSAVER set) _track_workflow_completion must never be called, even when an exception
    occurred."""
    gitlab_workflow._offline_mode = True
    gitlab_workflow._status_handler = AsyncMock()

    with patch.object(
        gitlab_workflow,
        "_track_workflow_completion",
        new_callable=AsyncMock,
    ) as mock_completion:
        await gitlab_workflow.__aexit__(
            RuntimeError, RuntimeError("offline failure"), None
        )

    mock_completion.assert_not_awaited()


# ---------------------------------------------------------------------------
# Incremental checkpoint tests (phase 1 shadow writes — gitlab#596714)
# ---------------------------------------------------------------------------


def test_dict_of_list_delta_appends_only():
    prev = {"a": ["x"], "b": ["y", "z"]}
    current = {"a": ["x", "x2"], "b": ["y", "z"], "c": ["new"]}
    delta = _dict_of_list_delta(prev, current)
    assert delta is not None
    assert delta.values == {"a": ["x2"], "c": ["new"]}
    assert delta.is_append is True


def test_dict_of_list_delta_shrink_stores_full():
    prev = {"a": ["x", "y"]}
    current = {"a": ["x"]}
    delta = _dict_of_list_delta(prev, current)
    assert delta is not None
    assert delta.values == {"a": ["x"]}
    assert delta.is_append is False


def test_dict_of_list_delta_non_list_always_stored():
    prev = {"a": "old"}
    current = {"a": "new", "b": 42}
    delta = _dict_of_list_delta(prev, current)
    assert delta is not None
    assert delta.values == {"a": "new", "b": 42}
    assert delta.is_append is True


def test_dict_of_list_delta_unchanged_returns_none():
    prev = {"a": ["x", "y"]}
    current = {"a": ["x", "y"]}
    assert _dict_of_list_delta(prev, current) is None


def test_dict_of_list_delta_dropped_key_stores_full():
    """A removed key must produce a full replacement.

    The read side only writes the keys the delta carries, so a per-key delta cannot express a removal and the reader
    would keep the dropped key forever.
    """
    prev = {"id": "1", "message": "hi", "correlation_id": "abc"}
    current = {"id": "2", "message": "hi"}

    delta = _dict_of_list_delta(prev, current)

    assert delta is not None
    assert delta.values == current
    assert delta.is_append is False


def test_dict_of_list_delta_dropped_key_stores_full_for_dict_of_lists():
    """The dropped-key replacement also covers list-valued keys, whose per-key append could not remove them either."""
    prev = {"planner": ["a"], "executor": ["b"]}
    current = {"planner": ["a", "c"]}

    delta = _dict_of_list_delta(prev, current)

    assert delta is not None
    assert delta.values == current
    assert delta.is_append is False


def test_serialize_channel_blobs_only_changed_channels():
    checkpoint = {
        "id": "ckpt1",
        "channel_values": {
            "messages": ["a", "b"],
            "status": "running",
        },
    }
    new_versions = ChannelVersions({"messages": "2.0"})

    blobs, _ = _serialize_channel_blobs(checkpoint, new_versions, {})

    assert len(blobs) == 1
    assert blobs[0]["channel"] == "messages"
    assert blobs[0]["version"] == "2.0"
    assert blobs[0]["write_type"] == "json"
    assert base64.b64decode(blobs[0]["data"])


def test_serialize_channel_blobs_includes_scalar_channels():
    """Every changed channel is blobbed, whatever its type.

    Under write-incremental-only there is no full checkpoint row, so a dropped scalar is lost on reconstruction. This
    matters most for `branch:to:*`, LangGraph's run queue, whose absence makes a resumed graph see zero armed tasks.
    """

    checkpoint = {
        "id": "ckpt1",
        "channel_values": {
            "messages": ["a", "b"],
            "status": "running",
            "goal": "fix the bug",
            "branch:to:build_context": None,
        },
    }
    new_versions = ChannelVersions(
        {
            "messages": "2.0",
            "status": "1.0",
            "goal": "1.0",
            "branch:to:build_context": "1.0",
        }
    )

    blobs, rewritten = _serialize_channel_blobs(checkpoint, new_versions, {})

    by_channel = {b["channel"]: b for b in blobs}
    assert set(by_channel) == {
        "messages",
        "status",
        "goal",
        "branch:to:build_context",
    }
    assert not rewritten

    for blob in blobs:
        assert blob["write_type"] == "json"

    assert _decode_blob(by_channel["goal"]) == "fix the bug"
    assert _decode_blob(by_channel["branch:to:build_context"]) is None


def test_serialize_channel_blobs_status_always_compaction_and_no_thread_bump():
    """Status blobs must carry step_action='compaction' and must not be reported as rewritten.

    status is a scalar channel so it bypasses the list/dict delta branches entirely. This means it always serialises as
    a full replacement (step_action='compaction') and never appears in the rewritten set.
    """
    checkpoint = {
        "id": "ckpt1",
        "channel_values": {
            "status": "running",
        },
    }
    new_versions = ChannelVersions({"status": "2.0"})
    prev_channel_values = {"status": "waiting"}

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert len(blobs) == 1
    status_blob = blobs[0]
    assert status_blob["channel"] == "status"
    # Scalar path always produces a full replacement, never a delta
    assert status_blob["step_action"] == "compaction"
    assert not rewritten


def test_serialize_channel_blobs_list_delta():
    checkpoint = {
        "id": "ckpt2",
        "channel_values": {"messages": ["a", "b", "c"]},
    }
    new_versions = ChannelVersions({"messages": "3.0"})
    prev_channel_values = {"messages": ["a", "b"]}

    blobs, _ = _serialize_channel_blobs(checkpoint, new_versions, prev_channel_values)

    assert len(blobs) == 1
    val = _decode_blob(blobs[0])
    assert val == ["c"]


def test_serialize_channel_blobs_skips_unknown_channels():
    checkpoint = {"id": "ckpt3", "channel_values": {}}
    new_versions = ChannelVersions({"nonexistent": "1.0"})

    blobs, _ = _serialize_channel_blobs(checkpoint, new_versions, {})

    assert not blobs


def test_serialize_channel_blobs_list_unchanged_skips():
    checkpoint = {
        "id": "ckpt_unchanged",
        "channel_values": {"messages": ["a", "b"]},
    }
    new_versions = ChannelVersions({"messages": "2.0"})
    prev_channel_values = {"messages": ["a", "b"]}

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert not blobs
    assert not rewritten


def test_serialize_channel_blobs_list_shrink_stores_full():
    checkpoint = {
        "id": "ckpt5",
        "channel_values": {"messages": ["a"]},
    }
    new_versions = ChannelVersions({"messages": "4.0"})
    prev_channel_values = {"messages": ["a", "b", "c"]}

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert rewritten == {"messages"}
    assert len(blobs) == 1
    val = _decode_blob(blobs[0])
    assert val == ["a"]


def test_serialize_channel_blobs_dict_channel_delta():
    checkpoint = {
        "id": "ckpt4",
        "channel_values": {
            "conversation_history": {
                "planner": ["msg1", "msg2", "msg3"],
                "executor": ["a"],
            }
        },
    }
    new_versions = ChannelVersions({"conversation_history": "2.0"})
    prev_channel_values = {
        "conversation_history": {
            "planner": ["msg1", "msg2"],
            "executor": ["a"],
        }
    }

    blobs, _ = _serialize_channel_blobs(checkpoint, new_versions, prev_channel_values)

    assert len(blobs) == 1
    assert blobs[0]["channel"] == "conversation_history"
    delta = _decode_blob(blobs[0])
    assert delta == {"planner": ["msg3"]}


def test_serialize_channel_blobs_dict_unchanged_skips_blob():
    values = {"conversation_history": {"planner": ["msg1"], "executor": ["a"]}}
    checkpoint = {"id": "ckpt6", "channel_values": values}
    new_versions = ChannelVersions({"conversation_history": "2.0"})

    blobs, _ = _serialize_channel_blobs(checkpoint, new_versions, dict(values))

    assert not blobs


def test_serialize_channel_blobs_compaction_stores_full_value():
    prev_channel_values = {
        "conversation_history": {"planner": ["msg1", "msg2", "msg3", "msg4", "msg5"]}
    }
    checkpoint = {
        "id": "ckpt7",
        "channel_values": {"conversation_history": {"planner": ["summary", "msg5"]}},
    }
    new_versions = ChannelVersions({"conversation_history": "3.0"})

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert rewritten == {"conversation_history"}
    assert len(blobs) == 1
    assert blobs[0]["step_action"] == "compaction"
    val = _decode_blob(blobs[0])
    assert val == {"planner": ["summary", "msg5"]}


def test_serialize_channel_blobs_dict_same_length_rewrite_is_compaction():
    prev_channel_values = {"conversation_history": {"planner": ["msg1", "msg2"]}}
    checkpoint = {
        "id": "ckpt9",
        "channel_values": {
            "conversation_history": {"planner": ["summary_a", "summary_b"]}
        },
    }
    new_versions = ChannelVersions({"conversation_history": "3.0"})

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert rewritten == {"conversation_history"}
    assert len(blobs) == 1
    assert blobs[0]["step_action"] == "compaction"


def test_serialize_channel_blobs_dict_channel_dropped_key_stores_full():
    """A dict channel that replaces its value wholesale with fewer keys sends the full value.

    `last_human_input` holds an events-API payload, so consecutive events can carry different keys. A per-key delta
    cannot say "this key is gone", so the reader would keep the stale key.
    """

    prev_channel_values = {
        "last_human_input": {"id": "1", "message": "go", "correlation_id": "abc"}
    }
    checkpoint = {
        "id": "ckpt10",
        "channel_values": {"last_human_input": {"id": "2", "message": "go"}},
    }
    new_versions = ChannelVersions({"last_human_input": "2.0"})

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, prev_channel_values
    )

    assert len(blobs) == 1
    assert blobs[0]["step_action"] == "compaction"
    assert rewritten == {"last_human_input"}
    assert _decode_blob(blobs[0]) == {
        "id": "2",
        "message": "go",
    }


def test_serialize_channel_blobs_force_rewrite_bypasses_delta():
    checkpoint = {
        "id": "ckpt_force",
        "channel_values": {"messages": ["a", "b", "c"]},
    }
    new_versions = ChannelVersions({"messages": "2.0"})
    prev_channel_values = {"messages": ["a", "b"]}

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint,
        new_versions,
        prev_channel_values,
        force_rewrite=True,
    )

    assert not rewritten
    assert len(blobs) == 1
    assert blobs[0]["step_action"] == "compaction"
    val = _decode_blob(blobs[0])
    assert val == ["a", "b", "c"]


def test_serialize_channel_blobs_conversation_sends_delta():
    checkpoint = {
        "id": "ckpt8",
        "channel_values": {"messages": ["a", "b", "c"]},
    }
    new_versions = ChannelVersions({"messages": "3.0"})

    blobs, rewritten = _serialize_channel_blobs(
        checkpoint, new_versions, {"messages": ["a", "b"]}
    )

    assert not rewritten
    assert len(blobs) == 1
    assert blobs[0]["step_action"] == "conversation"
    val = _decode_blob(blobs[0])
    assert val == ["c"]


def test_serialize_all_channels_full_reseeds_every_channel():
    """Group-start snapshot: every channel is re-seeded as a full 'compaction' blob, scalars included, with versions
    taken from the checkpoint."""

    checkpoint = {
        "channel_values": {
            "messages": ["a", "b"],
            "conversation_history": {"planner": [1, 2]},
            "status": "Execution",
            "plan_step": 3,
            "branch:to:build_context": None,
        },
        "channel_versions": {
            "messages": "2",
            "conversation_history": "1",
            "status": "1",
            "plan_step": "1",
            "branch:to:build_context": "1",
        },
    }

    blobs = _serialize_all_channels_full(checkpoint)

    by_channel = {b["channel"]: b for b in blobs}
    assert set(by_channel) == {
        "messages",
        "conversation_history",
        "status",
        "plan_step",
        "branch:to:build_context",
    }
    assert all(b["step_action"] == "compaction" for b in blobs)
    assert by_channel["messages"]["version"] == "2"
    assert _decode_blob(by_channel["messages"]) == ["a", "b"]
    assert _decode_blob(by_channel["plan_step"]) == 3


def test_serialize_all_channels_full_version_defaults_to_empty_when_absent():
    """A channel present in channel_values but missing from channel_versions falls back to an empty version string
    rather than raising or dropping the channel."""
    checkpoint = {
        "channel_values": {"messages": ["a"]},
        "channel_versions": {},
    }

    blobs = _serialize_all_channels_full(checkpoint)

    assert len(blobs) == 1
    assert blobs[0]["channel"] == "messages"
    assert blobs[0]["version"] == ""


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_sends_full_checkpoint_and_channel_blobs(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Phase 1 (shadow): aput sends the full compressed checkpoint alongside channel_blobs.

    Rails stores both; reads still use the embedded channel_values.
    """
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["messages"] = ["msg1", "msg2"]
    checkpoint["channel_values"]["status"] = WorkflowStatusEnum.EXECUTION
    checkpoint["channel_versions"] = {
        "conversation_history": "1.0",
        "messages": "2.1",
        "status": "1.0",
    }

    new_versions = ChannelVersions({"messages": "2.1"})
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(config, checkpoint, checkpoint_metadata, new_versions)

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    # Full checkpoint must still be present (Phase 1 — backward compatible reads)
    assert post_call_body["compressed_checkpoint"] == compress_checkpoint(checkpoint)
    # Rails derives the membership from the embedded channel_values in this mode.
    assert "channel_keys" not in post_call_body

    # First checkpoint starts a self-contained group (issue 605653): every
    # reconstructable channel is re-seeded as a full compaction snapshot, not just
    # the channel in new_versions.
    blobs = post_call_body["channel_blobs"]
    by_channel = {b["channel"]: b for b in blobs}
    assert set(by_channel) == {"conversation_history", "messages", "status"}
    assert all(b["step_action"] == "compaction" for b in blobs)
    assert by_channel["messages"]["version"] == "2.1"


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_sends_checkpoint_skeleton_when_instance_keeps_headers_only(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    incremental_checkpoints_only_capable,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Phase 2: Rails persists only the header, so the payload drops channel_values.

    The blobs are the sole source of state; the skeleton is what the header stores.
    """
    await _admitted(gitlab_workflow)
    gitlab_workflow._logger = Mock()
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["messages"] = ["msg1", "msg2"]
    checkpoint["channel_versions"] = {"messages": "2.1"}

    new_versions = ChannelVersions({"messages": "2.1"})
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(config, checkpoint, checkpoint_metadata, new_versions)

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert "compressed_checkpoint" not in post_call_body
    assert post_call_body["checkpoint"] == {
        "id": checkpoint["id"],
        "channel_versions": {"messages": "2.1"},
    }
    assert post_call_body["thread_ts"] == checkpoint["id"]
    assert post_call_body["parent_ts"] == "parent-checkpoint"
    assert set(post_call_body["channel_keys"]) == {"conversation_history", "messages"}
    assert {b["channel"] for b in post_call_body["channel_blobs"]} == {
        "conversation_history",
        "messages",
    }
    assert (
        "?checkpoint_strategy=incremental_only"
        in http_client.apost.call_args[1]["path"]
    )
    assert (
        _checkpoint_saved_kwargs(gitlab_workflow._logger)["checkpoint_strategy"]
        == "incremental_only"
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_channel_keys_hold_live_membership_not_versions_or_blobs(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    incremental_checkpoints_only_capable,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """channel_keys carries the live membership so Rails can filter the blob fold.

    Blobs are append-only and cannot express a deleted channel. Neither of the other
    two fields describes membership: channel_versions keeps a consumed channel after
    its value is gone, and a step blobs only the channels that changed.
    """
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    first = checkpoint_data[0]["checkpoint"]
    first["channel_values"]["messages"] = ["msg1"]
    first["channel_values"]["status"] = WorkflowStatusEnum.EXECUTION
    first["channel_versions"] = {
        "conversation_history": "1.0",
        "messages": "1.0",
        "status": "1.0",
    }

    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        first,
        checkpoint_metadata,
        ChannelVersions(dict(first["channel_versions"])),
    )

    history = deepcopy(first["channel_values"]["conversation_history"])
    history["planner"].append({"type": "AIMessage", "content": "and again"})
    # "messages" is consumed and dropped, "status" stays live and unchanged, and
    # only conversation_history changes.
    second = {
        "id": "5679",
        "channel_values": {
            "conversation_history": history,
            "status": WorkflowStatusEnum.EXECUTION,
        },
        "channel_versions": {
            "conversation_history": "2.0",
            "messages": "1.0",
            "status": "1.0",
        },
    }

    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": first["id"]}},
        second,
        checkpoint_metadata,
        ChannelVersions({"conversation_history": "2.0"}),
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert set(post_call_body["channel_keys"]) == {"conversation_history", "status"}
    # The dropped channel keeps its version, and the unchanged live channel has no
    # blob this step, so neither field describes the membership.
    assert "messages" in post_call_body["checkpoint"]["channel_versions"]
    assert {b["channel"] for b in post_call_body["channel_blobs"]} == {
        "conversation_history"
    }


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_keeps_full_checkpoint_when_workflow_is_not_incremental(
    _mock_duo_workflow_metrics,
    incremental_checkpoints_only_capable,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """The capability alone changes nothing: a workflow with no blobs would lose its state."""
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions()
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])

    assert post_call_body["compressed_checkpoint"] == compress_checkpoint(checkpoint)
    assert "checkpoint" not in post_call_body
    assert "?checkpoint_strategy=full" in http_client.apost.call_args[1]["path"]


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_accumulates_list_deltas_across_calls(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Aput tracks previous channel values between calls so each blob contains only the items appended since the
    previous checkpoint."""
    await _admitted(gitlab_workflow)

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    checkpoint = checkpoint_data[0]["checkpoint"]

    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["messages"] = ["a", "b"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "1.0"}),
    )
    # First checkpoint starts a self-contained group, so messages is a full snapshot.
    body1 = json.loads(http_client.apost.call_args[1]["body"])
    messages1 = next(b for b in body1["channel_blobs"] if b["channel"] == "messages")
    val1 = _decode_blob(messages1)
    assert val1 == ["a", "b"]

    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["messages"] = ["a", "b", "c", "d"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "2.0"}),
    )
    # Not a new group: only the appended tail is sent.
    body2 = json.loads(http_client.apost.call_args[1]["body"])
    messages2 = next(b for b in body2["channel_blobs"] if b["channel"] == "messages")
    val2 = _decode_blob(messages2)
    assert val2 == ["c", "d"]


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_increments_thread_id_on_compaction(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """thread_id stays 0 for conversation steps and increments to 1 at a compaction."""
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    # Normal conversation step — thread_id stays 0
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "a"}, {"id": "b"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "1.0"}),
    )
    assert json.loads(http_client.apost.call_args[1]["body"])["current_thread"] == 0

    # Compaction step: list shrank — thread_id increments to 1
    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "summary"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "2.0"}),
    )
    assert json.loads(http_client.apost.call_args[1]["body"])["current_thread"] == 1

    # Subsequent conversation step — thread_id stays 1
    checkpoint["id"] = "ckpt-3"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "summary"}, {"id": "new_msg"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-2"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "3.0"}),
    )
    assert json.loads(http_client.apost.call_args[1]["body"])["current_thread"] == 1


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_compaction_reseeds_all_channels_as_full_snapshot(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A compaction starts a self-contained group: EVERY channel is re-seeded as a full
    'compaction' snapshot, even a channel that did not change in the compacting step, so
    the new group reconstructs without the previous group or the checkpoint header
    (issue 605653)."""
    await _admitted(gitlab_workflow)

    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    # Group 0: both channels seeded.
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "a"}, {"id": "b"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "1.0", "conversation_history": "1.0"}),
    )

    # Compaction: ui_chat_log shrinks; conversation_history is unchanged this step.
    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "summary"}]
    checkpoint["channel_versions"] = {
        "ui_chat_log": "2.0",
        "conversation_history": "1.0",
    }
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "2.0"}),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 1
    by_channel = {b["channel"]: b for b in body["channel_blobs"]}
    # Both channels re-seeded, not just the one that compacted.
    assert set(by_channel) == {"ui_chat_log", "conversation_history"}
    assert all(b["step_action"] == "compaction" for b in body["channel_blobs"])
    assert _decode_blob(by_channel["ui_chat_log"]) == [{"id": "summary"}]
    # The unchanged channel carries its full value, not an empty delta.
    ch_val = _decode_blob(by_channel["conversation_history"])
    assert len(ch_val["planner"]) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "before", "after"),
    [
        pytest.param("tool_call_approval_requested", ["call-1"], ["call-2"], id="list"),
        pytest.param(
            "plan",
            {"steps": [{"id": "1", "status": "Not Started"}]},
            {"steps": [{"id": "1", "status": "Completed"}]},
            id="dict",
        ),
    ],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_non_history_rewrite_stays_in_group(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    channel,
    before,
    after,
):
    """A rewrite outside the history channels sends only that channel's compaction blob and keeps current_thread."""
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"][channel] = before
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"conversation_history": "1.0", channel: "1.0"}),
    )

    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"][channel] = after
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({channel: "2.0"}),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 0
    assert [(b["channel"], b["step_action"]) for b in body["channel_blobs"]] == [
        (channel, "compaction")
    ]
    assert _decode_blob(body["channel_blobs"][0]) == after


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_approval_step_keeps_history_deltas(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A second approval prompt rewrites tool_call_approval_requested in the same step that appends to the history.

    The history channels keep their deltas, so readers that skip later dict snapshots still see the appended message.
    """
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    channels = (
        "conversation_history",
        "ui_chat_log",
        "tool_call_approval_requested",
        "status",
    )

    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"].update(
        {
            "conversation_history": {"chat": ["human", "ai-call-1"]},
            "ui_chat_log": [{"id": "a"}],
            "tool_call_approval_requested": ["call-1"],
            "status": "TOOL_CALL_APPROVAL_REQUIRED",
        }
    )
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions(dict.fromkeys(channels, "1.0")),
    )

    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"].update(
        {
            "conversation_history": {"chat": ["human", "ai-call-1", "ai-call-2"]},
            "ui_chat_log": [{"id": "a"}, {"id": "b"}],
            "tool_call_approval_requested": ["call-2"],
            "status": "RUNNING",
        }
    )
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions(dict.fromkeys(channels, "2.0")),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 0
    assert {
        b["channel"]: (b["step_action"], _decode_blob(b)) for b in body["channel_blobs"]
    } == {
        "conversation_history": ("conversation", {"chat": ["ai-call-2"]}),
        "ui_chat_log": ("conversation", [{"id": "b"}]),
        "tool_call_approval_requested": ("compaction", ["call-2"]),
        "status": ("compaction", "RUNNING"),
    }


_CHAT_LOG_E1 = {"message_id": "e1"}
_CHAT_LOG_E2 = {"message_id": "e2"}
_CHAT_LOG_SUMMARY = {"message_id": "summary"}


async def _chat_log_blobs_at_group_start(
    gitlab_workflow: GitLabWorkflow,
    http_client: AsyncMock,
    checkpoint: Checkpoint,
    checkpoint_metadata: CheckpointMetadata,
    parent_id: str,
    chat_log: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Save a first checkpoint, then a group start where ``conversation_history`` compacts.

    Returns the ui_chat_log blobs of each save, in payload order.
    """
    await _admitted(gitlab_workflow)

    def chat_log_blobs() -> list[dict[str, Any]]:
        body = json.loads(http_client.apost.call_args[1]["body"])
        return [b for b in body["channel_blobs"] if b["channel"] == "ui_chat_log"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["conversation_history"] = {"chat": ["a", "b"]}
    checkpoint["channel_values"]["ui_chat_log"] = [_CHAT_LOG_E1]
    checkpoint["channel_versions"] = {
        "conversation_history": "1.0",
        "ui_chat_log": "1.0",
    }
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"conversation_history": "1.0", "ui_chat_log": "1.0"}),
    )
    first_blobs = chat_log_blobs()

    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["conversation_history"] = {"chat": ["summary"]}
    checkpoint["channel_values"]["ui_chat_log"] = chat_log
    checkpoint["channel_versions"] = {
        "conversation_history": "2.0",
        "ui_chat_log": "2.0",
    }
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": parent_id}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"conversation_history": "2.0", "ui_chat_log": "2.0"}),
    )
    return first_blobs, chat_log_blobs()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_group_start_keeps_chat_log_delta(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """When another channel compacts, the group start also sends the ui_chat_log entries its step appended, as a
    conversation blob after the snapshot with the snapshot's version."""
    first_blobs, blobs = await _chat_log_blobs_at_group_start(
        gitlab_workflow,
        http_client,
        checkpoint_data[0]["checkpoint"],
        checkpoint_metadata,
        parent_id="ckpt-1",
        chat_log=[_CHAT_LOG_E1, _CHAT_LOG_E2],
    )

    # The first checkpoint has no previous log to diff against.
    assert [b["step_action"] for b in first_blobs] == ["compaction"]
    # The delta comes after the snapshot, so readers of the newest blob decode it.
    assert [b["step_action"] for b in blobs] == ["compaction", "conversation"]
    snapshot, delta = blobs
    assert _decode_blob(snapshot) == [_CHAT_LOG_E1, _CHAT_LOG_E2]
    assert _decode_blob(delta) == [_CHAT_LOG_E2]
    assert snapshot["version"] == "2.0"
    assert delta["version"] == "2.0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_id", "chat_log"),
    [
        pytest.param("ckpt-1", [_CHAT_LOG_SUMMARY], id="chat_log_compacts"),
        pytest.param("ckpt-unknown", [_CHAT_LOG_E1, _CHAT_LOG_E2], id="stale_cache"),
    ],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_group_start_without_chat_log_delta(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    parent_id,
    chat_log,
):
    """A group start sends no ui_chat_log delta when the chat log itself compacted or the cached baseline is stale."""
    _, blobs = await _chat_log_blobs_at_group_start(
        gitlab_workflow,
        http_client,
        checkpoint_data[0]["checkpoint"],
        checkpoint_metadata,
        parent_id=parent_id,
        chat_log=chat_log,
    )

    assert [b["step_action"] for b in blobs] == ["compaction"]
    assert _decode_blob(blobs[0]) == chat_log
    assert blobs[0]["version"] == "2.0"


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_resets_cache_on_stale_checkpoint_id(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """When parent checkpoint_id doesn't match the cached id, cache is reset and a warning is logged."""
    await _admitted(gitlab_workflow)

    checkpoint = checkpoint_data[0]["checkpoint"]
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    # First call — seeds the cache with ckpt-1 as prev
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["messages"] = ["a", "b"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "1.0"}),
    )

    # Second call — skips ckpt-1 (simulates a missed checkpoint) by passing a wrong parent
    checkpoint["id"] = "ckpt-3"
    checkpoint["channel_values"]["messages"] = ["a", "b", "c"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-unknown"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "2.0"}),
    )

    # Stale cache starts a new self-contained group: the full list is stored for
    # messages (no delta), not just ["c"].
    body = json.loads(http_client.apost.call_args[1]["body"])
    messages = next(b for b in body["channel_blobs"] if b["channel"] == "messages")
    val = _decode_blob(messages)
    assert val == ["a", "b", "c"]
    assert messages["step_action"] == "compaction"
    # Thread must be bumped so Rails starts reconstruction from this checkpoint
    assert body["current_thread"] == 1


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_raises_on_failed_post(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A rejected checkpoint POST raises so LangGraph stops instead of building on an unsaved checkpoint."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(
        status_code=413, body={"message": "Payload too large"}
    )

    with pytest.raises(CheckpointSaveError, match="Failed to save checkpoint"):
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": None}},
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,body,expected_level",
    [
        (0, {}, "warning"),
        (401, {"error": "invalid_token"}, "warning"),
        (403, {"message": "403 Forbidden - Your account has been blocked."}, "warning"),
        (404, {"message": "404 Not found"}, "warning"),
        (400, {"message": "400 Bad request - PG::UntranslatableCharacter"}, "error"),
        (413, {"message": "Payload too large"}, "error"),
        (500, {}, "error"),
    ],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_post_log_level(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    status_code,
    body,
    expected_level,
):
    """Failures caused by the user's or session's state, or a status 0 that kept the executor from getting a response,
    are warnings; failures that point at our payload or at GitLab stay errors."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(
        status_code=status_code, body=body
    )

    with capture_logs() as cap_logs:
        with pytest.raises(CheckpointSaveError):
            await gitlab_workflow.aput(
                {"configurable": {"checkpoint_id": None}},
                checkpoint_data[0]["checkpoint"],
                checkpoint_metadata,
                ChannelVersions(),
            )

    failure_logs = [
        log for log in cap_logs if log["event"] == "Failed to save checkpoint"
    ]
    assert len(failure_logs) == 1
    assert failure_logs[0]["log_level"] == expected_level
    assert failure_logs[0]["status_code"] == status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,access_denied",
    [(401, True), (403, True), (404, False), (429, False), (500, False), (503, False)],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_post_access_denied_only_on_401_and_403(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    status_code,
    access_denied,
):
    """Only a lost-access refusal raises CheckpointAccessDeniedError, which ends a fan-out; anything else may be
    transient and stays a plain CheckpointSaveError."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(
        status_code=status_code, body={"message": f"{status_code}"}
    )

    with pytest.raises(CheckpointSaveError) as raised:
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": None}},
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    assert isinstance(raised.value, CheckpointAccessDeniedError) is access_denied


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_saves_checkpoint_as_idempotent_request(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Saving a checkpoint is safe to repeat, so the client may retry it after a short network failure (issue 3553)."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint_data[0]["checkpoint"],
        checkpoint_metadata,
        ChannelVersions(),
    )

    assert http_client.apost.call_args.kwargs["idempotent"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected_reason",
    [
        (
            ToolExceptionWithResponse(
                "HTTP action error: request to https://gitlab.com/api/v4/x?private=1 failed, reason: read ECONNRESET",
                server_error="request to https://gitlab.com/api/v4/x?private=1 failed, reason: read ECONNRESET",
            ),
            "request to https://gitlab.com/api/v4/x failed, reason: read ECONNRESET",
        ),
        (
            ToolExceptionWithResponse(
                "HTTP action error: Command was interrupted by the user",
                server_error="Command was interrupted by the user",
            ),
            "Command was interrupted by the user",
        ),
    ],
    ids=["network failure", "cancelled"],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_client_request_raises_checkpoint_save_error_with_reason(
    mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    error,
    expected_reason,
):
    """When the executor reports that the request failed, after any retries, the save fails with the reason instead of
    an empty body, counted as status 0 and logged as a warning, with any query string left out."""
    await _admitted(gitlab_workflow)
    http_client.apost.side_effect = error

    with capture_logs() as cap_logs:
        with pytest.raises(CheckpointSaveError) as raised:
            await gitlab_workflow.aput(
                {"configurable": {"checkpoint_id": None}},
                checkpoint_data[0]["checkpoint"],
                checkpoint_metadata,
                ChannelVersions(),
            )

    assert str(raised.value).startswith("Failed to save checkpoint: ")
    assert str(raised.value).endswith(expected_reason)
    assert "private" not in str(raised.value)
    assert not isinstance(raised.value, CheckpointAccessDeniedError)
    failure_logs = [
        log for log in cap_logs if log["event"] == "Failed to save checkpoint"
    ]
    assert len(failure_logs) == 1
    assert failure_logs[0]["log_level"] == "warning"
    assert failure_logs[0]["client_error"] == expected_reason
    mock_duo_workflow_metrics.count_checkpoints.assert_called_once_with(
        endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints",
        status_code=0,
        method="POST",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,body,expected_message",
    [
        (
            0,
            {},
            "Failed to save checkpoint: the executor got no response from GitLab (status 0)",
        ),
        (500, {"message": "500"}, "Failed to save checkpoint: {'message': '500'}"),
    ],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_post_message(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    status_code,
    body,
    expected_message,
):
    """A status 0 response has an empty body, so the message says what happened instead of showing `{}`."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(
        status_code=status_code, body=body
    )

    with pytest.raises(CheckpointSaveError) as raised:
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": None}},
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    assert str(raised.value) == expected_message


# ---------------------------------------------------------------------------
# A checkpoint save through the real executor HTTP client (issue 3553)
# ---------------------------------------------------------------------------

# How the Node executor reports a dropped connection, and an unknown host, under node-fetch.
EXECUTOR_ECONNRESET = (
    "request to https://gitlab.com/api/v4/x failed, reason: read ECONNRESET"
)
EXECUTOR_ENOTFOUND = (
    "request to https://gitlab.example.com/api/v4/x failed, reason: getaddrinfo ENOTFOUND "
    "gitlab.example.com"
)


def _executor_reply(status_code: int, error: str = "") -> contract_pb2.ActionResponse:
    """An executor's reply to a runHTTPRequest action.

    Status 0 with the reason in ``error`` is how an executor reports that it got no response from GitLab.
    """
    response = contract_pb2.ActionResponse()
    response.httpResponse.statusCode = status_code
    response.httpResponse.body = "{}" if status_code else ""
    response.httpResponse.error = error
    return response


@pytest.fixture(name="executor_replies")
def executor_replies_fixture():
    """The executor's replies, in order, as this mock's side effect.

    Each call receives the action DWS sent.
    """
    return AsyncMock()


@pytest.fixture(name="executor_http_client")
def executor_http_client_fixture(executor_replies):
    """The real executor HTTP client, with the executor on the other end of the stream faked and no backoff waits."""
    client = ExecutorGitLabHttpClient(Outbox())

    async def answer(action):
        return contract_pb2.ClientEvent(actionResponse=await executor_replies(action))

    with (
        patch.object(
            client.outbox, "put_action_and_wait_for_response", side_effect=answer
        ),
        patch("asyncio.sleep", new=AsyncMock(return_value=None)),
    ):
        yield client


@pytest_asyncio.fixture(name="save_checkpoint_through_executor")
async def save_checkpoint_through_executor_fixture(
    executor_http_client,
    executor_replies,
    workflow_id,
    workflow_type,
    workflow_config,
    checkpoint_data,
    checkpoint_metadata,
):
    """Save a checkpoint from an admitted run; the executor accepts the entry's status event, then forgets it."""
    workflow = GitLabWorkflow(
        executor_http_client, workflow_id, workflow_type, workflow_config
    )
    executor_replies.return_value = _executor_reply(200)
    await _admitted(workflow)
    executor_replies.reset_mock(return_value=True)

    async def save():
        with patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics"
        ):
            await workflow.aput(
                {"configurable": {"checkpoint_id": None}},
                checkpoint_data[0]["checkpoint"],
                checkpoint_metadata,
                ChannelVersions(),
            )

    return save


def _checkpoint_posts(executor_replies) -> int:
    return sum(
        1
        for call_ in executor_replies.call_args_list
        if call_.args[0].runHTTPRequest.method == "POST"
        and "/checkpoints" in call_.args[0].runHTTPRequest.path
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", ["", EXECUTOR_ECONNRESET], ids=["no reason", "ECONNRESET"]
)
async def test_checkpoint_save_through_executor_is_retried_after_status_0(
    executor_replies, save_checkpoint_through_executor, error
):
    """One status 0 reply, then GitLab is reachable again: the save is sent again and succeeds."""
    executor_replies.side_effect = [
        _executor_reply(0, error),
        _executor_reply(200),
    ]

    await save_checkpoint_through_executor()

    assert _checkpoint_posts(executor_replies) == 2


@pytest.mark.asyncio
async def test_checkpoint_save_through_executor_with_permanent_reason_fails_at_once(
    executor_replies, save_checkpoint_through_executor
):
    """An unknown host is not a failure a retry can fix: the save fails at once, as a CheckpointSaveError."""
    executor_replies.side_effect = [
        _executor_reply(0, EXECUTOR_ENOTFOUND),
        _executor_reply(200),
    ]

    with pytest.raises(CheckpointSaveError, match="ENOTFOUND"):
        await save_checkpoint_through_executor()

    assert _checkpoint_posts(executor_replies) == 1


@pytest.mark.asyncio
async def test_plain_post_through_executor_with_status_0_is_not_sent_again(
    executor_http_client, executor_replies
):
    """A POST not marked idempotent might already have reached GitLab, so it is not sent again."""
    executor_replies.side_effect = [
        _executor_reply(0, EXECUTOR_ECONNRESET),
        _executor_reply(200),
    ]

    with pytest.raises(ToolExceptionWithResponse):
        await executor_http_client.apost(path="/api/v4/projects/1/issues", body="{}")

    executor_replies.assert_called_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_post_does_not_advance_delta_baseline(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """The delta baseline moves only for checkpoints the server accepted; a failed POST must not make later blobs deltas
    against a checkpoint that was never saved (issue 627533)."""
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["messages"] = ["a", "b"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "1.0"}),
    )

    http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["messages"] = ["a", "b", "c"]
    with pytest.raises(CheckpointSaveError, match="Failed to save checkpoint"):
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": "ckpt-1"}},
            checkpoint,
            checkpoint_metadata,
            ChannelVersions({"messages": "2.0"}),
        )

    state = _incremental_state(gitlab_workflow)
    assert state.prev_checkpoint_id == "ckpt-1"
    assert state.prev_channel_values["messages"] == ["a", "b"]


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_failed_post_at_group_boundary_keeps_state(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A failed POST on a compaction (group start) must not bump current_thread or reset the delta baseline; both move
    only with checkpoints the server accepted."""
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "a"}, {"id": "b"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "1.0"}),
    )

    # Compaction step (ui_chat_log shrinks) — the POST is rejected.
    http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["ui_chat_log"] = [{"id": "summary"}]
    with pytest.raises(CheckpointSaveError, match="Failed to save checkpoint"):
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": "ckpt-1"}},
            checkpoint,
            checkpoint_metadata,
            ChannelVersions({"ui_chat_log": "2.0"}),
        )

    # The attempted group start went to the wire with the bumped thread id...
    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 1
    # ...but the cached state still matches the last accepted checkpoint.
    state = _incremental_state(gitlab_workflow)
    assert state.current_thread == 0
    assert state.prev_checkpoint_id == "ckpt-1"
    assert state.prev_channel_values["ui_chat_log"] == [{"id": "a"}, {"id": "b"}]


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_after_failed_post_reanchors_via_stale_cache_guard(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A write parented on an unsaved checkpoint mismatches the un-advanced baseline, trips the stale-cache guard, and
    re-anchors the chain as a full-rewrite group."""
    await _admitted(gitlab_workflow)

    checkpoint = checkpoint_data[0]["checkpoint"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ckpt-1"
    checkpoint["channel_values"]["messages"] = ["a", "b"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "1.0"}),
    )

    http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
    checkpoint["id"] = "ckpt-2"
    checkpoint["channel_values"]["messages"] = ["a", "b", "c"]
    with pytest.raises(CheckpointSaveError):
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": "ckpt-1"}},
            checkpoint,
            checkpoint_metadata,
            ChannelVersions({"messages": "2.0"}),
        )

    # A later write parented on the unsaved ckpt-2 (e.g. an error-checkpoint
    # write from the failure handler) must not delta against it.
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ckpt-3"
    checkpoint["channel_values"]["messages"] = ["a", "b", "c", "d"]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ckpt-2"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "3.0"}),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 1
    messages = next(b for b in body["channel_blobs"] if b["channel"] == "messages")
    assert messages["step_action"] == "compaction"
    val = _decode_blob(messages)
    assert val == ["a", "b", "c", "d"]


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_after_a_failed_post_writes_every_channel_and_not_only_the_changed_ones(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """A delta lost with a failed save is in the next save, even when that save changes another channel only.

    ADR-003 section 4 lets a due mailbox message ride the next ``loop`` save after a failed one. That is safe only
    because this save holds the state the failed one carried, so this guards the ack as well as the delta chain.
    """
    await _admitted(gitlab_workflow)
    checkpoint = checkpoint_data[0]["checkpoint"]
    values = checkpoint["channel_values"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ch0"
    values["conversation_history"] = {"agent": ["the user's message"]}
    values["ui_chat_log"] = [{"id": "user"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": None}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"conversation_history": "1", "ui_chat_log": "1"}),
    )

    http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
    checkpoint["id"] = "ch1"
    values["conversation_history"] = {"agent": ["the user's message", "the answer"]}
    with pytest.raises(CheckpointSaveError):
        await gitlab_workflow.aput(
            {"configurable": {"checkpoint_id": "ch0"}},
            checkpoint,
            checkpoint_metadata,
            ChannelVersions({"conversation_history": "2"}),
        )

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpoint["id"] = "ch2"
    values["ui_chat_log"] = [{"id": "user"}, {"id": "answer"}]
    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "ch1"}},
        checkpoint,
        checkpoint_metadata,
        ChannelVersions({"ui_chat_log": "2"}),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    history = next(
        b for b in body["channel_blobs"] if b["channel"] == "conversation_history"
    )
    assert history["step_action"] == "compaction"
    assert _decode_blob(history) == {"agent": ["the user's message", "the answer"]}


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_omits_channel_blobs_when_incremental_disabled(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
):
    """Rails instances that don't declare incremental_checkpoints must not receive channel_blobs."""
    await _admitted(gitlab_workflow)
    config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
    checkpoint = checkpoint_data[0]["checkpoint"]
    checkpoint["channel_values"]["messages"] = ["msg1", "msg2"]

    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    await gitlab_workflow.aput(
        config, checkpoint, checkpoint_metadata, ChannelVersions({"messages": "1.0"})
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])
    assert "compressed_checkpoint" in post_call_body
    assert "channel_blobs" not in post_call_body


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_hydrates_current_thread_from_response(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """On resume, current_thread must be restored from the server so subsequent aput emits the same thread."""
    compressed_checkpoint_data[0]["current_thread"] = 3
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data[0]
    )

    config = {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}
    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert _incremental_state(gitlab_workflow).current_thread == 3
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "5678"
    assert (
        "conversation_history"
        in _incremental_state(gitlab_workflow).prev_channel_values
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_hydrates_current_thread_on_latest_fetch_path(
    _mock_duo_workflow_metrics,
    http_client,
    workflow_id,
    workflow_type,
    compressed_checkpoint_data,
):
    """Hydration must also fire on the latest-fetch path (no checkpoint_id; first_checkpoint set)."""
    workflow_config = {
        "first_checkpoint": {},
        "latest_checkpoint": None,
        "workflow_status": "created",
        "agent_privileges_names": ["read_repository"],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": True,
        "incremental_checkpoints_enabled": True,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    compressed_checkpoint_data[0]["current_thread"] = 7
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data
    )

    config = {"configurable": {"thread_id": workflow_id}}
    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert "per_page=1" in http_client.aget.call_args[1]["path"]
    assert _incremental_state(gitlab_workflow).current_thread == 7
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "5678"
    assert (
        "conversation_history"
        in _incremental_state(gitlab_workflow).prev_channel_values
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_hydration_tolerates_missing_current_thread(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """Older Rails versions don't return current_thread; hydration must still seed prev_* without raising."""
    assert "current_thread" not in compressed_checkpoint_data[0]
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data[0]
    )

    config = {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}
    await gitlab_workflow.aget_tuple(config)

    assert _incremental_state(gitlab_workflow).current_thread == 0
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "5678"


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_hydration_tolerates_malformed_current_thread(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """Malformed current_thread values must not raise; default is kept and hydration of other fields continues."""
    compressed_checkpoint_data[0]["current_thread"] = "not-a-number"
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data[0]
    )

    config = {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}
    await gitlab_workflow.aget_tuple(config)

    assert _incremental_state(gitlab_workflow).current_thread == 0
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "5678"


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_skips_hydration_when_incremental_disabled(
    _mock_duo_workflow_metrics,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    compressed_checkpoint_data[0]["current_thread"] = 5
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data
    )

    config = {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}
    await gitlab_workflow.aget_tuple(config)

    assert _incremental_state(gitlab_workflow).current_thread == 0
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id is None


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aput_after_hydration_chains_delta_without_stale_cache_reset(
    _mock_duo_workflow_metrics,
    incremental_enabled,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
    checkpoint_metadata,
):
    """End-to-end: simulate a restart by hydrating then writing — must reuse server thread, no current_thread bump."""
    await _admitted(gitlab_workflow)

    compressed_checkpoint_data[0]["current_thread"] = 2
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data[0]
    )
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    config = {"configurable": {"thread_id": "1234", "checkpoint_id": "5678"}}
    fetched = await gitlab_workflow.aget_tuple(config)
    assert fetched is not None

    next_checkpoint = {
        "id": "ckpt-next",
        "channel_values": dict(fetched.checkpoint["channel_values"]),
    }
    next_checkpoint["channel_values"]["messages"] = ["new"]

    await gitlab_workflow.aput(
        {"configurable": {"checkpoint_id": "5678"}},
        next_checkpoint,
        checkpoint_metadata,
        ChannelVersions({"messages": "1.0"}),
    )

    body = json.loads(http_client.apost.call_args[1]["body"])
    assert body["current_thread"] == 2
    assert len(body["channel_blobs"]) == 1
    blob = body["channel_blobs"][0]
    assert blob["channel"] == "messages"
    assert blob["step_action"] == "compaction"
    val = _decode_blob(blob)
    assert val == ["new"]


# A GraphQL-format checkpoint dict as cached in WorkflowConfig["latest_checkpoint"].
_GQL_LATEST_CHECKPOINT = {
    "threadTs": "gql-ckpt",
    "parentTs": None,
    "checkpoint": json.dumps({"id": "gql-ckpt", "channel_values": {"x": [1]}}),
    "metadata": "{}",
    "currentThread": 4,
}


def test_decode_graphql_checkpoint_is_side_effect_free(gitlab_workflow):
    """Decoding a checkpoint must never touch the incremental write cache.

    Regression guard for the decode/hydration coupling: a caller decoding an arbitrary checkpoint (e.g. the
    pre-rollback tip during stop-recovery) must not repoint the delta baseline — a wrong baseline whose id happens to
    match the next aput's parent would silently emit wrong deltas / a rewound current_thread. Hydration is owned
    exclusively by the ``aget_tuple`` fetch paths.
    """
    gitlab_workflow._workflow_config["incremental_checkpoints_enabled"] = True
    # Seed the cache with sentinels so the assertion is "unchanged", not merely "still default".
    _incremental_state(gitlab_workflow).prev_checkpoint_id = "sentinel-ckpt"
    _incremental_state(gitlab_workflow).prev_channel_values = {"sentinel": True}
    _incremental_state(gitlab_workflow).current_thread = 9

    result = gitlab_workflow.decode_graphql_checkpoint(dict(_GQL_LATEST_CHECKPOINT))

    assert result is not None
    assert result.checkpoint["channel_values"] == {"x": [1]}
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "sentinel-ckpt"
    assert _incremental_state(gitlab_workflow).prev_channel_values == {"sentinel": True}
    assert _incremental_state(gitlab_workflow).current_thread == 9


@pytest.mark.asyncio
async def test_aget_tuple_hydrates_from_cached_latest_checkpoint(
    http_client,
    workflow_id,
    workflow_type,
    workflow_config,
):
    """Hydration must fire on the cached-latest-checkpoint path (no checkpoint_id; latest_checkpoint in config).

    Decoding itself is side-effect free (see test_decode_graphql_checkpoint_is_side_effect_free), so this path — where the
    decoded checkpoint IS the resume baseline — hydrates explicitly, with no HTTP fetch.
    """
    workflow_config["incremental_checkpoints_enabled"] = True
    workflow_config["latest_checkpoint"] = dict(_GQL_LATEST_CHECKPOINT)
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    result = await gitlab_workflow.aget_tuple(
        {"configurable": {"thread_id": workflow_id}}
    )

    assert result is not None
    http_client.aget.assert_not_called()  # served from the session-start cache
    assert _incremental_state(gitlab_workflow).current_thread == 4
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id == "gql-ckpt"
    assert _incremental_state(gitlab_workflow).prev_channel_values == {"x": [1]}


def _make_gl_checkpoint(thread_ts, status):
    """Build a compressed GitLab checkpoint dict whose channel_values carry the given status.

    Deliberately unannotated: ``compress_checkpoint`` expects langgraph's full Checkpoint TypedDict, whose remaining
    keys are irrelevant here — the same partial-dict convention other checkpoint-building helpers in this file use.
    """
    return {
        "thread_ts": thread_ts,
        "parent_ts": None,
        "compressed_checkpoint": compress_checkpoint(
            {"id": thread_ts, "channel_values": {"status": status}}
        ),
        "metadata": {},
    }


def _paginated_checkpoints_aget(pages: list[list[dict]]):
    """Return an aget double serving `pages` (newest-first) with GitLab REST pagination headers.

    Also returns the list of query-param dicts recorded per request, so tests can assert exactly which pages were
    fetched (and that no extra requests happened).
    """
    requested_params: list[dict] = []

    async def mock_aget(path, **_kwargs):
        query = {k: v[0] for k, v in parse_qs(urlparse(path).query).items()}
        requested_params.append(query)
        page_index = int(query["page"]) - 1
        if page_index >= len(pages):
            return GitLabHttpResponse(status_code=404, body=[], headers={})
        headers = {}
        if page_index + 1 < len(pages):
            headers["X-Next-Page"] = str(page_index + 2)
        return GitLabHttpResponse(
            status_code=200, body=pages[page_index], headers=headers
        )

    return mock_aget, requested_params


@pytest.fixture(name="paginated_checkpoint_pages")
def paginated_checkpoint_pages_fixture() -> list[list[dict]]:
    """Two pages of checkpoints, newest-first, with the only INPUT_REQUIRED boundary on page one."""
    return [
        [
            _make_gl_checkpoint("cp-4", WorkflowStatusEnum.EXECUTION),
            _make_gl_checkpoint("cp-3", WorkflowStatusEnum.INPUT_REQUIRED),
        ],
        [
            _make_gl_checkpoint("cp-2", WorkflowStatusEnum.PLANNING),
            _make_gl_checkpoint("cp-1", WorkflowStatusEnum.NOT_STARTED),
        ],
    ]


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_stops_without_fetching_further_pages(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    page_iterator = gitlab_workflow._iter_checkpoint_pages()
    first_page = await anext(page_iterator)
    await page_iterator.aclose()

    assert [cp["thread_ts"] for cp in first_page] == ["cp-4", "cp-3"]
    assert len(requested_params) == 1, (
        "X-Next-Page must only be followed if the consumer keeps iterating"
    )
    assert requested_params[0]["page"] == "1"


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_follows_next_page_header(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    collected = [
        cp["thread_ts"]
        async for page in gitlab_workflow._iter_checkpoint_pages(per_page=2)
        for cp in page
    ]

    assert collected == ["cp-4", "cp-3", "cp-2", "cp-1"]
    # Pages are requested in sequence via page/per_page params, stopping when
    # X-Next-Page is absent.
    assert [params["page"] for params in requested_params] == ["1", "2"]
    assert all(params["per_page"] == "2" for params in requested_params)
    assert all(params["accept_compressed"] == "true" for params in requested_params)
    assert all("channels[]" not in params for params in requested_params)


@pytest.mark.asyncio
async def test_checkpoints_reversed_applies_predicate(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, _ = _paginated_checkpoints_aget(paginated_checkpoint_pages)
    http_client.aget = mock_aget

    matched = [
        checkpoint_tuple
        async for checkpoint_tuple in gitlab_workflow.checkpoints_reversed(
            matches=lambda cv: (
                cv.get("status")
                in (WorkflowStatusEnum.INPUT_REQUIRED, WorkflowStatusEnum.NOT_STARTED)
            )
        )
    ]

    assert [
        checkpoint_tuple.config["configurable"]["checkpoint_id"]
        for checkpoint_tuple in matched
    ] == ["cp-3", "cp-1"]
    assert all(isinstance(t, CheckpointTuple) for t in matched)


@pytest.mark.asyncio
async def test_checkpoints_reversed_no_predicate_yields_all(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, _ = _paginated_checkpoints_aget(paginated_checkpoint_pages)
    http_client.aget = mock_aget

    results = [
        checkpoint_tuple
        async for checkpoint_tuple in gitlab_workflow.checkpoints_reversed()
    ]

    assert [
        checkpoint_tuple.config["configurable"]["checkpoint_id"]
        for checkpoint_tuple in results
    ] == ["cp-4", "cp-3", "cp-2", "cp-1"]


@pytest.mark.asyncio
async def test_checkpoints_reversed_stops_after_first_match_no_extra_requests(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """Early-exit (as _resolve_stop_recovery does) must not request pages beyond the match."""
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    checkpoint_iterator = gitlab_workflow.checkpoints_reversed(
        matches=lambda cv: cv.get("status") == WorkflowStatusEnum.INPUT_REQUIRED
    )
    boundary = await anext(checkpoint_iterator)
    await checkpoint_iterator.aclose()

    assert boundary.config["configurable"]["checkpoint_id"] == "cp-3"
    assert len(requested_params) == 1, (
        "no HTTP requests may be issued beyond the page containing the match"
    )


@pytest.mark.asyncio
async def test_checkpoints_reversed_requests_only_the_given_channels(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    results = [
        checkpoint_tuple
        async for checkpoint_tuple in gitlab_workflow.checkpoints_reversed(
            channels=["status"]
        )
    ]

    assert len(results) == 4
    assert [params["channels[]"] for params in requested_params] == [
        "status",
        "status",
    ]


@pytest.mark.asyncio
async def test_fetch_checkpoint_reads_by_thread_ts_without_touching_write_cache(
    incremental_enabled, gitlab_workflow, http_client, workflow_id
):
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=_make_gl_checkpoint("cp-1", WorkflowStatusEnum.INPUT_REQUIRED),
    )

    result = await gitlab_workflow.fetch_checkpoint("cp-1")

    assert result is not None
    assert result.config["configurable"] == {
        "thread_id": workflow_id,
        "checkpoint_id": "cp-1",
        "checkpoint_ns": TOP_LEVEL_CHECKPOINT_NS,
    }
    assert result.checkpoint["channel_values"] == {
        "status": WorkflowStatusEnum.INPUT_REQUIRED
    }
    assert "by_thread_ts?thread_ts=cp-1" in http_client.aget.call_args[1]["path"]
    assert _incremental_state(gitlab_workflow).prev_checkpoint_id is None
    assert _incremental_state(gitlab_workflow).prev_channel_values == {}


@pytest.mark.asyncio
async def test_fetch_checkpoint_returns_none_on_404(
    incremental_enabled, gitlab_workflow, http_client
):
    http_client.aget.return_value = GitLabHttpResponse(status_code=404, body={})

    assert await gitlab_workflow.fetch_checkpoint("cp-1") is None


@pytest.mark.asyncio
async def test_aget_tuple_finds_checkpoint_outside_first_page(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """A requested checkpoint that exists but sits on a later page must still be found.

    Regression test for gitlab-lsp#2775: the unpaginated fetch only searched the newest page, so resuming from an older
    boundary checkpoint returned None and LangGraph silently fell back to an empty checkpoint, losing all prior state.
    """
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-1"}
    }
    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert result.config["configurable"]["checkpoint_id"] == "cp-1"
    assert result.checkpoint["channel_values"]["status"] == (
        WorkflowStatusEnum.NOT_STARTED
    )
    assert [params["page"] for params in requested_params] == ["1", "2"]


@pytest.mark.asyncio
async def test_aget_tuple_stops_paginating_once_checkpoint_is_found(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """A match on the first page must not trigger requests for later pages."""
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-3"}
    }
    result = await gitlab_workflow.aget_tuple(config)

    assert result is not None
    assert result.config["configurable"]["checkpoint_id"] == "cp-3"
    assert len(requested_params) == 1, (
        "no HTTP requests may be issued beyond the page containing the match"
    )


@pytest.mark.asyncio
async def test_aget_tuple_returns_none_when_checkpoint_id_is_absent_from_all_pages(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-0-does-not-exist"}
    }

    assert await gitlab_workflow.aget_tuple(config) is None
    assert [params["page"] for params in requested_params] == ["1", "2"]


@pytest.mark.asyncio
async def test_aget_tuple_stops_paginating_once_a_page_is_older_than_the_checkpoint_id(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """Pages come newest first, so an ID newer than a page's oldest checkpoint is on no later page."""
    mock_aget, requested_params = _paginated_checkpoints_aget(
        paginated_checkpoint_pages
    )
    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-35-does-not-exist"}
    }

    assert await gitlab_workflow.aget_tuple(config) is None
    assert [params["page"] for params in requested_params] == ["1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_page", [1, 2])
async def test_aget_tuple_raises_when_a_checkpoint_page_fetch_fails(
    gitlab_workflow, http_client, paginated_checkpoint_pages, failing_page
):
    """A failed fetch must not be reported as "checkpoint absent".

    Returning None would send LangGraph down the empty-checkpoint path that gitlab-lsp#2775 is about, losing the
    session's state because of a transient HTTP error. Matches _fetch_most_recent_checkpoint's contract.
    """
    call_count = 0

    async def mock_aget(path, **_kwargs):  # pylint: disable=unused-argument
        nonlocal call_count
        call_count += 1
        if call_count == failing_page:
            return GitLabHttpResponse(
                status_code=500, body={"message": "boom"}, headers={}
            )
        return GitLabHttpResponse(
            status_code=200,
            body=paginated_checkpoint_pages[call_count - 1],
            headers={"X-Next-Page": "2"},
        )

    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-1"}
    }

    with pytest.raises(Exception, match="Failed to fetch checkpoints"):
        await gitlab_workflow.aget_tuple(config)

    assert call_count == failing_page


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_stops_on_error_mid_pagination(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """An HTTP error on page 2 must stop iteration after yielding page 1; no further requests are made."""
    call_count = 0

    async def mock_aget(path, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return GitLabHttpResponse(
                status_code=200,
                body=paginated_checkpoint_pages[0],
                headers={"X-Next-Page": "2"},
            )
        return GitLabHttpResponse(status_code=500, body=None, headers={})

    http_client.aget = mock_aget

    pages = [page async for page in gitlab_workflow._iter_checkpoint_pages()]

    assert len(pages) == 1
    assert [cp["thread_ts"] for cp in pages[0]] == ["cp-4", "cp-3"]
    assert call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,body",
    [
        (404, [{"thread_ts": "cp-1"}]),
        (200, None),
        (200, []),
    ],
    ids=["non_success_status", "no_body", "empty_body"],
)
async def test_iter_checkpoint_pages_stops_on_failed_or_empty_response(
    gitlab_workflow, http_client, status_code, body
):
    """_iter_checkpoint_pages must stop iteration when the response is not successful or has no body."""

    async def mock_aget(path, **_kwargs):
        return GitLabHttpResponse(status_code=status_code, body=body, headers={})

    http_client.aget = mock_aget

    pages = [page async for page in gitlab_workflow._iter_checkpoint_pages()]

    assert pages == [], (
        "no pages should be yielded when the response is not successful or has no body"
    )


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_shrinks_per_page_on_size_limit_error(
    gitlab_workflow, http_client
):
    """A Workhorse response-size-limit ToolException (the action response can't fit in a single gRPC message; see
    `ActionResponseBodyLimit` in workhorse's duoworkflow package) must trigger a retry of the same page with a smaller
    per_page, rather than propagating and aborting the whole checkpoint walk."""
    requested_per_page: list[str] = []

    async def mock_aget(path, **_kwargs):
        query = {k: v[0] for k, v in parse_qs(urlparse(path).query).items()}
        requested_per_page.append(query["per_page"])
        if query["per_page"] != "1":
            raise ToolException(
                "HTTP action error: response body exceeded size limit (4190208 bytes)"
            )
        return GitLabHttpResponse(
            status_code=200,
            body=[_make_gl_checkpoint("cp-1", WorkflowStatusEnum.NOT_STARTED)],
            headers={},
        )

    http_client.aget = mock_aget

    pages = [page async for page in gitlab_workflow._iter_checkpoint_pages(per_page=8)]

    assert len(pages) == 1
    assert [cp["thread_ts"] for cp in pages[0]] == ["cp-1"]
    assert requested_per_page == [
        "8",
        "4",
        "2",
        "1",
    ], "per_page must halve on each size-limit failure until the request succeeds"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "per_page,checkpoint_count,expected_requests",
    [
        (4, 6, [("1", "4"), ("2", "4"), ("3", "2")]),
        # 5 halves to 2, so the retried page starts one checkpoint before the ones not yet yielded.
        (5, 8, [("1", "5"), ("2", "5"), ("3", "2"), ("4", "2")]),
    ],
    ids=["aligned_offset", "unaligned_offset"],
)
async def test_iter_checkpoint_pages_does_not_repeat_checkpoints_after_shrink(
    gitlab_workflow, http_client, per_page, checkpoint_count, expected_requests
):
    """A shrink after the first page must resume after the checkpoints already yielded: retrying the same page number
    at a smaller page size would start earlier in the list and yield some checkpoints twice."""
    checkpoints = [
        _make_gl_checkpoint(f"cp-{index}", WorkflowStatusEnum.EXECUTION)
        for index in reversed(range(checkpoint_count))
    ]
    requests: list[tuple[str, str]] = []

    async def mock_aget(path, **_kwargs):
        query = {k: v[0] for k, v in parse_qs(urlparse(path).query).items()}
        requests.append((query["page"], query["per_page"]))
        page, size = int(query["page"]), int(query["per_page"])
        if page > 1 and size > 2:
            raise ToolException(
                "HTTP action error: response body exceeded size limit (4190208 bytes)"
            )
        start = (page - 1) * size
        headers = (
            {"X-Next-Page": str(page + 1)} if start + size < checkpoint_count else {}
        )
        return GitLabHttpResponse(
            status_code=200, body=checkpoints[start : start + size], headers=headers
        )

    http_client.aget = mock_aget

    collected = [
        cp["thread_ts"]
        async for page in gitlab_workflow._iter_checkpoint_pages(per_page=per_page)
        for cp in page
    ]

    assert collected == [cp["thread_ts"] for cp in checkpoints]
    assert requests == expected_requests


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_gives_up_when_shrinking_cant_help(
    gitlab_workflow, http_client
):
    """When even per_page=1 still exceeds the response size limit, iteration must end gracefully (yielding nothing)
    instead of propagating the ToolException, matching the default (non-raising) behavior of other unrecoverable page
    fetch failures."""

    async def mock_aget(path, **_kwargs):
        raise ToolException(
            "HTTP action error: response body exceeded size limit (4190208 bytes)"
        )

    http_client.aget = mock_aget

    pages = [page async for page in gitlab_workflow._iter_checkpoint_pages(per_page=2)]

    assert pages == []


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_raises_when_shrinking_cant_help_and_raise_on_error(
    gitlab_workflow, http_client
):
    """With raise_on_error=True, a size-limit failure that can't be resolved by shrinking per_page must raise instead of
    silently ending the walk, matching raise_on_error's contract for any other unrecoverable page fetch failure."""

    async def mock_aget(path, **_kwargs):
        raise ToolException(
            "HTTP action error: response body exceeded size limit (4190208 bytes)"
        )

    http_client.aget = mock_aget

    with pytest.raises(Exception, match="Failed to fetch checkpoints"):
        async for _ in gitlab_workflow._iter_checkpoint_pages(
            per_page=2, raise_on_error=True
        ):
            pass


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_stops_on_non_size_limit_tool_exception(
    gitlab_workflow, http_client
):
    """A ToolException unrelated to the response size limit must not trigger the shrink-and-retry behavior; it should
    stop the iteration the same way other unrecoverable failures do."""

    async def mock_aget(path, **_kwargs):
        raise ToolException("HTTP action error: request timed out")

    http_client.aget = mock_aget

    pages = [page async for page in gitlab_workflow._iter_checkpoint_pages(per_page=8)]

    assert pages == []


@pytest.mark.asyncio
async def test_iter_checkpoint_pages_raises_on_non_size_limit_tool_exception_and_raise_on_error(
    gitlab_workflow, http_client
):
    """With raise_on_error=True, a ToolException unrelated to the response size limit must raise instead of silently
    ending the walk, matching raise_on_error's contract for any other unrecoverable page fetch failure — the same
    contract already covered for the size-limit-exhausted case above."""

    async def mock_aget(path, **_kwargs):
        raise ToolException("HTTP action error: request timed out")

    http_client.aget = mock_aget

    with pytest.raises(Exception, match="Failed to fetch checkpoints"):
        async for _ in gitlab_workflow._iter_checkpoint_pages(
            per_page=8, raise_on_error=True
        ):
            pass


@pytest.mark.asyncio
async def test_checkpoints_reversed_skips_malformed_checkpoint_and_continues(
    gitlab_workflow, http_client
):
    """A malformed checkpoint (uncompress_checkpoint raises ValueError) must be skipped and logged; iteration must
    continue to yield the remaining valid checkpoints rather than aborting."""
    valid_cp = _make_gl_checkpoint("cp-valid", WorkflowStatusEnum.EXECUTION)
    malformed_cp = {
        "thread_ts": "cp-malformed",
        "parent_ts": None,
        # Invalid base64/zlib data — uncompress_checkpoint will raise ValueError.
        "compressed_checkpoint": "!!!not-valid-base64!!!",
        "metadata": {},
    }
    pages = [[malformed_cp, valid_cp]]
    mock_aget, _ = _paginated_checkpoints_aget(pages)
    http_client.aget = mock_aget

    with patch(
        "duo_workflow_service.checkpointer.gitlab_workflow.log_exception"
    ) as mock_log_exception:
        results = [
            checkpoint_tuple
            async for checkpoint_tuple in gitlab_workflow.checkpoints_reversed()
        ]

    assert [
        checkpoint_tuple.config["configurable"]["checkpoint_id"]
        for checkpoint_tuple in results
    ] == ["cp-valid"], "only the valid checkpoint should be yielded"
    mock_log_exception.assert_called_once()
    _, kwargs = mock_log_exception.call_args
    assert kwargs.get("extra", {}).get("context") == "Skipping malformed checkpoint"


@pytest.mark.asyncio
async def test_get_initial_status_event_stopped_returns_stop_recovery(
    http_client, workflow_id, workflow_type
):
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "latest_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.STOPPED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    status_event, event_property = await gitlab_workflow._get_initial_status_event(
        {"configurable": {}}
    )

    assert status_event == WorkflowStatusEventEnum.STOP_RECOVERY
    assert event_property == EventPropertyEnum.WORKFLOW_RESUME_BY_USER
    # Pure detection: no checkpoint/HTTP access at all.
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_event,expected_rails_event",
    [
        (WorkflowStatusEventEnum.STOP_RECOVERY, WorkflowStatusEventEnum.RETRY),
        (WorkflowStatusEventEnum.RESUME, WorkflowStatusEventEnum.RESUME),
    ],
    ids=["stop_recovery_translated_to_retry", "regular_event_passed_through"],
)
async def test_update_workflow_status_translates_stop_recovery_to_retry(
    gitlab_workflow, workflow_id, status_event, expected_rails_event
):
    gitlab_workflow._status_handler = AsyncMock()

    await gitlab_workflow._update_workflow_status(status_event)

    gitlab_workflow._status_handler.update_workflow_status.assert_called_once_with(
        workflow_id, expected_rails_event
    )


def test_last_status_event_defaults_to_none(gitlab_workflow):
    assert gitlab_workflow._last_status_event is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_event",
    [
        WorkflowStatusEventEnum.START,
        WorkflowStatusEventEnum.RESUME,
        WorkflowStatusEventEnum.FINISH,
        WorkflowStatusEventEnum.DROP,
        WorkflowStatusEventEnum.STOP,
        WorkflowStatusEventEnum.STOP_RECOVERY,
    ],
    ids=["start", "resume", "finish", "drop", "stop", "stop_recovery"],
)
async def test_update_workflow_status_caches_last_status_event(
    gitlab_workflow, status_event
):
    gitlab_workflow._status_handler = AsyncMock()

    await gitlab_workflow._update_workflow_status(status_event)

    # The internal status event is cached untranslated (e.g. STOP_RECOVERY, not
    # the RETRY it is translated to for Rails).
    assert gitlab_workflow._last_status_event == status_event


@pytest.mark.asyncio
async def test_update_workflow_status_caches_status_in_offline_mode(
    gitlab_workflow,
):
    gitlab_workflow._offline_mode = True
    gitlab_workflow._status_handler = AsyncMock()

    await gitlab_workflow._update_workflow_status(WorkflowStatusEventEnum.PAUSE)

    gitlab_workflow._status_handler.update_workflow_status.assert_not_called()
    assert gitlab_workflow._last_status_event == WorkflowStatusEventEnum.PAUSE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "declared_capabilities,expected_rails_event",
    [
        ({"idle_status_event"}, WorkflowStatusEventEnum.IDLE),
        (set(), WorkflowStatusEventEnum.REQUIRE_INPUT),
        ({"idle_status"}, WorkflowStatusEventEnum.REQUIRE_INPUT),
    ],
    ids=[
        "instance_accepting_idle_gets_idle",
        "older_instance_gets_require_input",
        "client_capability_alone_gets_require_input",
    ],
)
async def test_update_workflow_status_projects_idle_per_instance(
    gitlab_workflow, workflow_id, declared_capabilities, expected_rails_event
):
    """Rails only receives the `idle` status event when the instance advertises it accepts it."""
    gitlab_workflow._status_handler = AsyncMock()
    capabilities_token = client_capabilities.set(declared_capabilities)
    version_token = gitlab_version.set("19.6.0")
    try:
        await gitlab_workflow._update_workflow_status(WorkflowStatusEventEnum.IDLE)
    finally:
        client_capabilities.reset(capabilities_token)
        gitlab_version.reset(version_token)

    gitlab_workflow._status_handler.update_workflow_status.assert_called_once_with(
        workflow_id, expected_rails_event
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status", [WorkflowStatusEnum.INPUT_REQUIRED, WorkflowStatusEnum.IDLE]
)
async def test_track_workflow_completion_tracks_pause_awaiting_input(
    gitlab_workflow, internal_event_client: Mock, status
):
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._billing_event_service = Mock()

    await gitlab_workflow._track_workflow_completion(status)

    internal_event_client.track_event.assert_called_once()
    call_kwargs = internal_event_client.track_event.call_args[1]
    assert call_kwargs["event_name"] == EventEnum.WORKFLOW_PAUSE.value
    additional_props = call_kwargs["additional_properties"]
    assert additional_props.label == EventLabelEnum.WORKFLOW_PAUSE_LABEL.value
    assert (
        additional_props.property
        == EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_INPUT.value
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,body",
    [
        (404, []),
        (200, None),
        (200, []),
    ],
    ids=["non_success", "no_body", "empty_body"],
)
async def test_checkpoints_reversed_yields_nothing_on_failed_or_empty_response(
    gitlab_workflow, http_client, status_code, body
):
    """checkpoints_reversed must yield nothing when the underlying HTTP response is non-success or empty."""

    async def mock_aget(path, **_kwargs):
        return GitLabHttpResponse(status_code=status_code, body=body, headers={})

    http_client.aget = mock_aget

    results = [t async for t in gitlab_workflow.checkpoints_reversed()]

    assert results == []


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_context_manager_stop_recovery(
    mock_duo_workflow_metrics,
    http_client_for_retry,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """A stopped workflow enters as STOP_RECOVERY: Rails receives the wire-valid `retry` event and the session is
    tracked with the same labels the old catch-all RETRY branch used."""
    workflow_config: dict[str, Any] = {
        "first_checkpoint": {"checkpoint": "{}"},
        "latest_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.STOPPED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client_for_retry,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    async with gitlab_workflow as workflow:
        assert isinstance(workflow, GitLabWorkflow)
        assert workflow.initial_status_event == WorkflowStatusEventEnum.STOP_RECOVERY

    # Rails only ever sees `retry` — never the DWS-internal `stop_recovery`.
    http_client_for_retry.apatch.assert_called_once_with(
        path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}",
        body=json.dumps({"status_event": WorkflowStatusEventEnum.RETRY.value}),
        parse_json=True,
    )

    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_RETRY.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_RESUME_LABEL.value,
                    property=EventPropertyEnum.WORKFLOW_RESUME_BY_USER.value,
                    value=workflow_id,
                ),
                category=workflow_type,
            ),
        ]
    )
    mock_duo_workflow_metrics.count_agent_platform_session_retry.assert_called_once_with(
        flow_type=workflow_type.value,
    )


@pytest.mark.asyncio
async def test_get_initial_status_event_finished_raises(
    http_client, workflow_id, workflow_type
):
    """A finished session must never fall through to the catch-all `retry`, which Rails rejects with a 400."""
    workflow_config = {
        "first_checkpoint": {"checkpoint": "{}"},
        "latest_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.FINISHED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
    )

    with pytest.raises(WorkflowAlreadyFinishedException):
        await gitlab_workflow._get_initial_status_event({"configurable": {}})


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_context_manager_already_finished(
    mock_duo_workflow_metrics,
    http_client_for_retry,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """Entering with a finished session sends no status event at all: no `retry` (Rails would reject it) and no `drop`
    (that would downgrade a completed session to failed)."""
    workflow_config: dict[str, Any] = {
        "first_checkpoint": {"checkpoint": "{}"},
        "latest_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.FINISHED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    gitlab_workflow = GitLabWorkflow(
        http_client_for_retry,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    with pytest.raises(WorkflowAlreadyFinishedException):
        async with gitlab_workflow:
            pass

    http_client_for_retry.apatch.assert_not_called()
    internal_event_client.track_event.assert_not_called()
    mock_duo_workflow_metrics.count_agent_platform_session_reject.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.log_exception")
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_workflow_context_manager_already_stopped(
    mock_duo_workflow_metrics,
    mock_log_exception,
    http_client,
    workflow_id,
    workflow_type,
    internal_event_client: Mock,
):
    """A stopped session whose `retry` Rails rejects ends the run: no `drop`, no rejection tracked, nothing logged as an
    error."""
    workflow_config: dict[str, Any] = {
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": WorkflowStatusEnum.STOPPED,
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "mcp_enabled": False,
        "allow_agent_to_request_user": True,
        "archived": False,
        "stalled": False,
    }
    http_client.apatch.return_value = GitLabHttpResponse(
        status_code=400,
        body={"message": "Can not retry workflow that has status stopped"},
    )
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body={"id": workflow_id, "status": "stopped"}
    )
    gitlab_workflow = GitLabWorkflow(
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,  # type: ignore[arg-type]
    )
    gitlab_workflow._internal_event_client = internal_event_client

    with pytest.raises(SessionAlreadyStopped):
        async with gitlab_workflow:
            pytest.fail("Context manager body should not execute")

    http_client.apatch.assert_called_once()
    assert json.loads(http_client.apatch.call_args.kwargs["body"]) == {
        "status_event": WorkflowStatusEventEnum.RETRY.value
    }
    internal_event_client.track_event.assert_not_called()
    mock_duo_workflow_metrics.count_agent_platform_session_reject.assert_not_called()
    mock_log_exception.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_statuses",
    [{}, {WorkflowStatusEventEnum.FINISH: _DEFERRED_FINISH}],
)
async def test_aexit_session_stopped_mid_run_ends_as_stopped(
    gitlab_workflow, deferred_statuses
):
    """A status event Rails rejects mid-run because it stopped the session ends the session as stopped, not dropped, and
    the exception propagates so the server can end the RPC."""
    await _admitted(gitlab_workflow)
    gitlab_workflow._deferred_statuses = dict(deferred_statuses)
    error = SessionAlreadyStopped(WorkflowStatusEventEnum.REQUIRE_INPUT, {})

    with (
        patch.object(gitlab_workflow, "_handle_workflow_exception") as mock_exception,
        patch.object(gitlab_workflow, "_handle_completion") as mock_handle_completion,
    ):
        suppressed = await gitlab_workflow.__aexit__(type(error), error, None)

    assert not suppressed
    mock_exception.assert_not_called()
    mock_handle_completion.assert_awaited_once_with(
        type(error),
        error,
        reraise_errors=False,
        exit_status_event=WorkflowStatusEventEnum.STOP,
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.log_exception")
async def test_update_workflow_status_safely_skips_a_stopped_session(
    mock_log_exception, gitlab_workflow
):
    status_handler = AsyncMock()
    status_handler.update_workflow_status.side_effect = SessionAlreadyStopped(
        WorkflowStatusEventEnum.DROP, {}
    )
    gitlab_workflow._status_handler = status_handler

    assert (
        await gitlab_workflow._update_workflow_status_safely(
            WorkflowStatusEventEnum.DROP
        )
        is False
    )
    mock_log_exception.assert_not_called()


@pytest.mark.asyncio
async def test_aget_tuple_returns_none_for_an_absent_pin(
    gitlab_workflow, http_client, paginated_checkpoint_pages
):
    """Every explicit pin (stop-recovery boundary, LangGraph replay, a client resume checkpoint) keeps the absent-means-
    None contract; a checkpoint the client asked to resume at is validated in the workflow layer instead."""
    call_count = 0

    async def mock_aget(path, **_kwargs):  # pylint: disable=unused-argument
        nonlocal call_count
        call_count += 1
        return GitLabHttpResponse(
            status_code=200,
            body=paginated_checkpoint_pages[call_count - 1],
            headers={"X-Next-Page": "2" if call_count == 1 else ""},
        )

    http_client.aget = mock_aget

    config: CustomRunnableConfig = {
        "configurable": {"thread_id": "1234", "checkpoint_id": "cp-99"}
    }

    assert await gitlab_workflow.aget_tuple(config) is None


# (see _NESTED_CHECKPOINT_NS at the top of the file) `GitLabWorkflow` serves both
# the top-level lineage and every nested one.
def _in_lineage(gl_checkpoints, checkpoint_ns):
    """Stamp fetched rows with the lineage a `checkpoint_ns`-aware GitLab reports.

    `_fetch_most_recent_checkpoint` verifies the lineage of what came back, so a nested lookup is only satisfied by rows
    that say which lineage they belong to.
    """
    return [
        {**gl_checkpoint, "checkpoint_ns": checkpoint_ns}
        for gl_checkpoint in gl_checkpoints
    ]


def _query_params(path: str) -> dict[str, str]:
    return {
        k: v[0]
        for k, v in parse_qs(urlparse(path).query, keep_blank_values=True).items()
    }


@pytest.fixture(name="resumable_workflow_config")
def resumable_workflow_config_fixture(workflow_config):
    """A workflow that already has checkpoints, so aget_tuple reaches the REST fetch path."""
    workflow_config["first_checkpoint"] = {}
    workflow_config["incremental_checkpoints_enabled"] = True
    return workflow_config


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "checkpoint_ns,expected_param",
    [
        (None, TOP_LEVEL_CHECKPOINT_NS),
        (TOP_LEVEL_CHECKPOINT_NS, TOP_LEVEL_CHECKPOINT_NS),
        (_NESTED_CHECKPOINT_NS, _NESTED_CHECKPOINT_NS),
    ],
    ids=["absent", "top_level", "nested"],
)
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_scopes_rest_fetch_to_checkpoint_ns(
    _mock_duo_workflow_metrics,
    resumable_workflow_config,  # pylint: disable=unused-argument  # configures gitlab_workflow
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
    checkpoint_ns,
    expected_param,
):
    """The lookup must always name the lineage it wants, blank included: omitting the parameter asks for the newest
    checkpoint across *every* lineage."""
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=_in_lineage(compressed_checkpoint_data, expected_param)
    )
    configurable: dict[str, Any] = {"thread_id": "1234"}
    if checkpoint_ns is not None:
        configurable["checkpoint_ns"] = checkpoint_ns

    result = await gitlab_workflow.aget_tuple({"configurable": configurable})

    assert result is not None
    params = _query_params(http_client.aget.call_args[1]["path"])
    assert params["checkpoint_ns"] == expected_param
    assert params["per_page"] == "1"


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_for_nested_ns_bypasses_cached_top_level_checkpoint(
    _mock_duo_workflow_metrics,
    resumable_workflow_config,
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """The session-start `latest_checkpoint` cache only describes the top-level lineage; serving it to a nested lookup
    would seed the subagent's run with the parent's state."""
    resumable_workflow_config["latest_checkpoint"] = dict(_GQL_LATEST_CHECKPOINT)
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=_in_lineage(compressed_checkpoint_data, _NESTED_CHECKPOINT_NS),
    )

    result = await gitlab_workflow.aget_tuple(
        {"configurable": {"thread_id": "1234", "checkpoint_ns": _NESTED_CHECKPOINT_NS}}
    )

    assert result is not None
    assert result.checkpoint["id"] == "5678", (
        "must not be the cached top-level checkpoint"
    )
    params = _query_params(http_client.aget.call_args[1]["path"])
    assert params["checkpoint_ns"] == _NESTED_CHECKPOINT_NS


@pytest.mark.asyncio
async def test_aget_tuple_for_nested_ns_skips_fetch_when_flow_has_no_checkpoints(
    gitlab_workflow, http_client
):
    """Nested lineages only ever branch off an already-checkpointed flow, so an empty flow needs no request for them
    either."""
    result = await gitlab_workflow.aget_tuple(
        {"configurable": {"thread_id": "1234", "checkpoint_ns": _NESTED_CHECKPOINT_NS}}
    )

    assert result is None
    http_client.aget.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_reports_checkpoint_ns_on_returned_tuple(
    _mock_duo_workflow_metrics,
    resumable_workflow_config,  # pylint: disable=unused-argument  # configures gitlab_workflow
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """Both configs carry the namespace the tuple was resolved for — a parent checkpoint always belongs to the same
    lineage as its child, and LangGraph's ``patch_checkpoint_map`` requires the field for any checkpoint with
    parents."""
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=_in_lineage(compressed_checkpoint_data, _NESTED_CHECKPOINT_NS),
    )

    result = await gitlab_workflow.aget_tuple(
        {"configurable": {"thread_id": "1234", "checkpoint_ns": _NESTED_CHECKPOINT_NS}}
    )

    assert result is not None
    assert result.config["configurable"]["checkpoint_ns"] == _NESTED_CHECKPOINT_NS
    assert result.parent_config is not None
    assert (
        result.parent_config["configurable"]["checkpoint_ns"] == _NESTED_CHECKPOINT_NS
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_hydrates_the_requested_lineage_not_the_rows_own(
    _mock_duo_workflow_metrics,
    resumable_workflow_config,  # pylint: disable=unused-argument  # configures gitlab_workflow
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """The lineage hydrated is the one that was *requested*, never the one the row reports.

    ``aput`` looks the baseline up by the config's ``checkpoint_ns``, so it has to be filed under the same key as the
    tuple returned here. The two only differ on GitLab < 19.3, which omits the field from its rows, as mocked here.
    Naming a ``thread_ts`` needs no lineage check of its own either way: it identifies one checkpoint in the whole
    flow, so unlike "the most recent one" it cannot be answered by the wrong lineage.
    """
    assert "checkpoint_ns" not in compressed_checkpoint_data[0]
    named_checkpoint = {**compressed_checkpoint_data[0], "current_thread": 3}

    async def mock_aget(path, **_kwargs):
        # Stubbed per endpoint rather than as "whatever call this path makes today":
        # which read serves a named checkpoint is gated on the instance's capabilities
        # (`by_thread_ts` when it stores blobs, a paged list walk otherwise), and the
        # lineage this hydrates is the same question either way.
        if "by_thread_ts" in path:
            return GitLabHttpResponse(status_code=200, body=named_checkpoint)
        return GitLabHttpResponse(status_code=200, body=[named_checkpoint])

    http_client.aget = mock_aget

    await gitlab_workflow.aget_tuple(
        {
            "configurable": {
                "thread_id": "1234",
                "checkpoint_id": "5678",
                "checkpoint_ns": _NESTED_CHECKPOINT_NS,
            }
        }
    )

    nested = _incremental_state(gitlab_workflow, _NESTED_CHECKPOINT_NS)
    assert nested.prev_checkpoint_id == "5678"
    assert nested.current_thread == 3
    assert "conversation_history" in nested.prev_channel_values

    top_level = _incremental_state(gitlab_workflow)
    assert top_level.prev_checkpoint_id is None
    assert top_level.current_thread == 0
    assert top_level.prev_channel_values == {}


@pytest.mark.asyncio
@patch("duo_workflow_service.checkpointer.gitlab_workflow.duo_workflow_metrics")
async def test_aget_tuple_discards_a_most_recent_checkpoint_from_another_lineage(
    _mock_duo_workflow_metrics,
    resumable_workflow_config,  # pylint: disable=unused-argument  # configures gitlab_workflow
    gitlab_workflow,
    http_client,
    compressed_checkpoint_data,
):
    """GitLab < 19.3 ignores the ``checkpoint_ns`` filter, so "newest in this lineage" can come back as another
    lineage's checkpoint.

    Resuming a nested subgraph from the parent's state is the bleed this scoping prevents, so the row is refused and
    neither baseline is hydrated from it.
    """
    assert "checkpoint_ns" not in compressed_checkpoint_data[0]
    compressed_checkpoint_data[0]["current_thread"] = 3
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=compressed_checkpoint_data
    )

    result = await gitlab_workflow.aget_tuple(
        {"configurable": {"thread_id": "1234", "checkpoint_ns": _NESTED_CHECKPOINT_NS}}
    )

    assert result is None
    for state in (
        _incremental_state(gitlab_workflow, _NESTED_CHECKPOINT_NS),
        _incremental_state(gitlab_workflow),
    ):
        assert state.prev_checkpoint_id is None
        assert state.current_thread == 0
        assert state.prev_channel_values == {}


def test_nested_delta_baselines_are_trimmed_but_the_top_level_one_is_not(
    gitlab_workflow,
):
    """Nested baselines each hold a copy of their lineage's channel values, so they cannot accumulate for the life of
    the session.

    Only the cache is dropped: ``current_thread`` survives and advances, so the next write opens a new group rather
    than reopening the one the dropped values belonged to.
    """
    top_level = _incremental_state(gitlab_workflow)
    top_level.prev_checkpoint_id = "top-level"
    top_level.prev_channel_values = {"conversation_history": ["kept"]}

    oldest = _incremental_state(gitlab_workflow, "delegation:oldest")
    oldest.prev_checkpoint_id = "oldest"
    oldest.prev_channel_values = {"conversation_history": ["dropped"]}
    oldest.current_thread = 3

    for index in range(MAX_NESTED_INCREMENTAL_BASELINES):
        state = _incremental_state(gitlab_workflow, f"delegation:{index}")
        state.prev_checkpoint_id = f"checkpoint-{index}"
        state.prev_channel_values = {"conversation_history": [index]}

    assert oldest.prev_channel_values == {}
    assert oldest.prev_checkpoint_id is None
    assert oldest.current_thread == 4, "a trimmed lineage must not reopen its old group"

    assert top_level.prev_checkpoint_id == "top-level"
    assert top_level.prev_channel_values == {"conversation_history": ["kept"]}

    newest = _incremental_state(
        gitlab_workflow, f"delegation:{MAX_NESTED_INCREMENTAL_BASELINES - 1}"
    )
    assert newest.prev_checkpoint_id == (
        f"checkpoint-{MAX_NESTED_INCREMENTAL_BASELINES - 1}"
    )


def test_trimming_an_already_trimmed_baseline_is_a_no_op(gitlab_workflow):
    """A baseline with nothing cached is skipped, so passing over it again neither logs nor advances its group.

    Without the skip, every later insert would re-trim the same tombstones: `current_thread` would drift upwards for
    lineages that never wrote anything, and each pass would log a trim that reclaimed nothing.
    """
    oldest = _incremental_state(gitlab_workflow, "delegation:oldest")
    oldest.prev_checkpoint_id = "oldest"
    oldest.prev_channel_values = {"conversation_history": ["dropped"]}
    oldest.current_thread = 3

    # Fills the bound, so `delegation:oldest` is trimmed once.
    for index in range(MAX_NESTED_INCREMENTAL_BASELINES):
        _incremental_state(
            gitlab_workflow, f"delegation:{index}"
        ).prev_checkpoint_id = f"checkpoint-{index}"
    assert oldest.current_thread == 4

    # One more insert puts the now-empty `delegation:oldest` in the overflow window again.
    with patch.object(gitlab_workflow._logger, "info") as mock_info:
        _incremental_state(gitlab_workflow, "delegation:new")

    assert oldest.current_thread == 4, "a tombstoned baseline must not be trimmed twice"
    trimmed = [
        call.kwargs["checkpoint_ns"]
        for call in mock_info.call_args_list
        if call.args and call.args[0].startswith("Trimming")
    ]
    assert trimmed == ["delegation:0"]


def test_using_a_nested_baseline_keeps_it_from_being_trimmed_first(gitlab_workflow):
    """Trimming is least-recently-*used*: a lineage still being written to outlives one that has gone quiet."""
    for index in range(MAX_NESTED_INCREMENTAL_BASELINES):
        _incremental_state(
            gitlab_workflow, f"delegation:{index}"
        ).prev_checkpoint_id = f"checkpoint-{index}"

    revisited = _incremental_state(gitlab_workflow, "delegation:0")
    _incremental_state(gitlab_workflow, "delegation:new")

    assert revisited.prev_checkpoint_id == "checkpoint-0"
    assert (
        _incremental_state(gitlab_workflow, "delegation:1").prev_checkpoint_id is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "checkpoint_ns,expected_payload_ns",
    [
        (None, None),
        (TOP_LEVEL_CHECKPOINT_NS, None),
        (_NESTED_CHECKPOINT_NS, _NESTED_CHECKPOINT_NS),
    ],
    ids=["absent", "top_level_omitted", "nested_sent"],
)
async def test_aput_sends_checkpoint_ns_only_for_nested_lineages(
    gitlab_workflow,
    http_client,
    checkpoint_data,
    checkpoint_metadata,
    checkpoint_ns,
    expected_payload_ns,
):
    """Rails treats a blank checkpoint_ns as the top-level lineage, so omitting it keeps the common path's payload
    identical to what pre-checkpoint_ns instances accept."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    configurable: dict[str, Any] = {"checkpoint_id": "parent-checkpoint"}
    if checkpoint_ns is not None:
        configurable["checkpoint_ns"] = checkpoint_ns

    result = await gitlab_workflow.aput(
        {"configurable": configurable},
        checkpoint_data[0]["checkpoint"],
        checkpoint_metadata,
        ChannelVersions(),
    )

    post_call_body = json.loads(http_client.apost.call_args[1]["body"])
    assert post_call_body.get("checkpoint_ns") == expected_payload_ns
    assert result["configurable"]["checkpoint_ns"] == (
        checkpoint_ns or TOP_LEVEL_CHECKPOINT_NS
    )


@pytest.mark.asyncio
async def test_aput_keeps_delta_cache_separate_per_checkpoint_ns(
    incremental_enabled,  # pylint: disable=unused-argument  # configures gitlab_workflow
    gitlab_workflow,
    http_client,
    checkpoint_metadata,
):
    """Interleaved writes from two lineages each delta against their own previous checkpoint; deltaing against each
    other would look like a stale cache and force a full rewrite on every switch."""
    await _admitted(gitlab_workflow)
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

    async def put(checkpoint_id, parent_id, checkpoint_ns, messages):
        await gitlab_workflow.aput(
            {
                "configurable": {
                    "checkpoint_id": parent_id,
                    "checkpoint_ns": checkpoint_ns,
                }
            },
            {"id": checkpoint_id, "channel_values": {"messages": messages}},
            checkpoint_metadata,
            ChannelVersions({"messages": "1.0"}),
        )
        return json.loads(http_client.apost.call_args[1]["body"])

    await put("top-1", None, TOP_LEVEL_CHECKPOINT_NS, ["a"])
    await put("nested-1", None, _NESTED_CHECKPOINT_NS, ["x"])
    with patch.object(gitlab_workflow._logger, "warning") as mock_warning:
        top_2 = await put("top-2", "top-1", TOP_LEVEL_CHECKPOINT_NS, ["a", "b"])
        nested_2 = await put("nested-2", "nested-1", _NESTED_CHECKPOINT_NS, ["x", "y"])

    mock_warning.assert_not_called()
    # Both stay on their own lineage's first thread: no stale-cache-driven bump.
    assert top_2["current_thread"] == 0
    assert nested_2["current_thread"] == 0
    assert _incremental_state(gitlab_workflow).prev_channel_values == {
        "messages": ["a", "b"]
    }
    assert _incremental_state(
        gitlab_workflow, _NESTED_CHECKPOINT_NS
    ).prev_channel_values == {"messages": ["x", "y"]}


@pytest.mark.asyncio
async def test_alist_reports_each_checkpoints_own_checkpoint_ns(
    gitlab_workflow, http_client
):
    """`alist` is deliberately unfiltered — every lineage mixed together — so each tuple reports its own namespace."""
    checkpoints = [
        {
            **_make_gl_checkpoint("cp-nested", WorkflowStatusEnum.EXECUTION),
            "checkpoint_ns": _NESTED_CHECKPOINT_NS,
        },
        # Rails stores the top-level lineage as NULL, and instances that predate
        # checkpoint_ns omit the field entirely.
        {
            **_make_gl_checkpoint("cp-null", WorkflowStatusEnum.EXECUTION),
            "checkpoint_ns": None,
        },
        _make_gl_checkpoint("cp-absent", WorkflowStatusEnum.EXECUTION),
    ]
    http_client.aget.return_value = GitLabHttpResponse(
        status_code=200, body=checkpoints
    )

    results = [checkpoint async for checkpoint in gitlab_workflow.alist(None)]

    assert [tuple_.config["configurable"]["checkpoint_ns"] for tuple_ in results] == [
        _NESTED_CHECKPOINT_NS,
        TOP_LEVEL_CHECKPOINT_NS,
        TOP_LEVEL_CHECKPOINT_NS,
    ]


@pytest.mark.asyncio
async def test_checkpoints_reversed_reports_each_checkpoints_own_checkpoint_ns(
    gitlab_workflow, http_client
):
    nested = {
        **_make_gl_checkpoint("cp-nested", WorkflowStatusEnum.EXECUTION),
        "checkpoint_ns": _NESTED_CHECKPOINT_NS,
    }
    top_level = _make_gl_checkpoint("cp-top", WorkflowStatusEnum.EXECUTION)
    mock_aget, _ = _paginated_checkpoints_aget([[nested, top_level]])
    http_client.aget = mock_aget

    results = [tuple_ async for tuple_ in gitlab_workflow.checkpoints_reversed()]

    assert [tuple_.config["configurable"]["checkpoint_ns"] for tuple_ in results] == [
        _NESTED_CHECKPOINT_NS,
        TOP_LEVEL_CHECKPOINT_NS,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        WorkflowStatusEnum.COMPLETED,
        WorkflowStatusEnum.ERROR,
        WorkflowStatusEnum.CANCELLED,
    ],
    ids=["completed", "error", "cancelled"],
)
async def test_aput_writes_ignores_session_ending_status_from_a_nested_lineage(
    gitlab_workflow, http_client, workflow_id, status
):
    """A nested run writes the same top-level `status` channel as the flow, so its terminal node would otherwise end the
    session the user is still in — with subagents delegated in parallel, the first one to finish would."""
    await _admitted(gitlab_workflow)
    http_client.apatch.reset_mock()  # The entry's status event, not this write's.
    config: RunnableConfig = {
        "configurable": {
            "checkpoint_id": "test-id",
            "thread_id": workflow_id,
            "checkpoint_ns": _NESTED_CHECKPOINT_NS,
        }
    }
    writes: Sequence[tuple[str, Any]] = [("status", status)]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    http_client.apatch.assert_not_called()
    assert WorkflowStatusEventEnum.FINISH not in gitlab_workflow._deferred_statuses


@pytest.mark.asyncio
async def test_aput_writes_reports_a_blocked_session_from_a_nested_lineage(
    gitlab_workflow, http_client, workflow_id
):
    """Being blocked awaiting the user is a fact about the whole session, whichever lineage discovered it: suppressing
    it would hang the flow instead of prompting.

    Like every status it is deferred until the backing checkpoint saves.
    """
    await _admitted(gitlab_workflow)
    http_client.apatch.reset_mock()  # The entry's status event, not this write's.
    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
    config: RunnableConfig = {
        "configurable": {
            "checkpoint_id": "test-id",
            "thread_id": workflow_id,
            "checkpoint_ns": _NESTED_CHECKPOINT_NS,
        }
    }
    writes: Sequence[tuple[str, Any]] = [("status", WorkflowStatusEnum.PAUSED)]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    http_client.apatch.assert_not_called()
    assert gitlab_workflow._deferred_statuses.get(WorkflowStatusEventEnum.PAUSE) == (
        _FlushPoint.ON_NEXT_CHECKPOINT,
        "test-id",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,expected_event",
    [
        (WorkflowStatusEnum.INPUT_REQUIRED, WorkflowStatusEventEnum.REQUIRE_INPUT),
        (
            WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
            WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
        ),
        (
            WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
            WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
        ),
        (WorkflowStatusEnum.IDLE, WorkflowStatusEventEnum.IDLE),
    ],
    ids=["input_required", "tool_call_approval", "plan_approval", "idle"],
)
async def test_aput_writes_defers_an_awaiting_status_from_a_nested_lineage(
    gitlab_workflow, http_client, workflow_id, status, expected_event
):
    """A nested lineage's awaiting status is not suppressed, but like the top level it waits for the checkpoint carrying
    the request to be saved."""
    await _admitted(gitlab_workflow)
    http_client.apatch.reset_mock()  # The entry's status event, not this write's.
    config: RunnableConfig = {
        "configurable": {
            "checkpoint_id": "test-id",
            "thread_id": workflow_id,
            "checkpoint_ns": _NESTED_CHECKPOINT_NS,
        }
    }
    writes: Sequence[tuple[str, Any]] = [("status", status)]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    http_client.apatch.assert_not_called()
    assert gitlab_workflow._deferred_statuses.get(expected_event) == (
        _FlushPoint.ON_NEXT_CHECKPOINT,
        "test-id",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configurable_ns",
    [{}, {"checkpoint_ns": TOP_LEVEL_CHECKPOINT_NS}],
    ids=["absent", "blank"],
)
async def test_aput_writes_ends_the_session_for_the_top_level_lineage(
    gitlab_workflow, workflow_id, configurable_ns
):
    """The flow's own lineage is the blank namespace, and older callers omit it entirely; both still end the session."""
    await _admitted(gitlab_workflow)
    config: RunnableConfig = {
        "configurable": {
            "checkpoint_id": "test-id",
            "thread_id": workflow_id,
            **configurable_ns,
        }
    }
    writes: Sequence[tuple[str, Any]] = [("status", WorkflowStatusEnum.COMPLETED)]

    await gitlab_workflow.aput_writes(config, writes, "task_id")

    assert gitlab_workflow._deferred_statuses.get(WorkflowStatusEventEnum.FINISH) == (
        _FlushPoint.ON_COMPLETION,
        "test-id",
    )


@pytest.mark.asyncio
async def test_latest_checkpoint_status_ignores_nested_lineages(gitlab_workflow):
    """Reconciliation asks about the flow's status, so only the top-level lineage's cached `status` may answer it.

    Guards against a later refactor reading "any entry" and reconciling Rails to a subagent's status.
    """
    _incremental_state(gitlab_workflow, _NESTED_CHECKPOINT_NS).prev_channel_values = {
        "status": WorkflowStatusEnum.COMPLETED
    }

    with patch.object(
        gitlab_workflow, "_fetch_most_recent_checkpoint", AsyncMock(return_value=None)
    ) as mock_fetch:
        assert await gitlab_workflow._get_latest_checkpoint_status() is None

    # Falls through to the API rather than answering from the nested entry.
    mock_fetch.assert_awaited_once_with()


class TestLatestInterrupts:
    """GitLab only adds writes, so the stored rows are read as LangGraph keeps them."""

    @pytest.mark.parametrize(
        ("stored", "kept"),
        [
            (
                [
                    (1, "a", "__interrupt__", ("q1",)),
                    (2, "b", "__interrupt__", ("q2",)),
                ],
                [("a", "__interrupt__", ("q1",)), ("b", "__interrupt__", ("q2",))],
            ),
            (
                [
                    (1, "a", "__interrupt__", ("q1",)),
                    (3, "a", "__interrupt__", ("q2",)),
                ],
                [("a", "__interrupt__", ("q2",))],
            ),
            (
                [
                    (3, "a", "__interrupt__", ("q2",)),
                    (1, "a", "__interrupt__", ("q1",)),
                ],
                [("a", "__interrupt__", ("q2",))],
            ),
            (
                [
                    (1, "a", "__interrupt__", ("q1",)),
                    (2, "b", "__interrupt__", ("q2",)),
                    (3, "b", "__interrupt__", ()),
                ],
                [("a", "__interrupt__", ("q1",))],
            ),
            (
                [
                    (1, "a", "__interrupt__", ("q1",)),
                    (2, "a", "__interrupt__", ()),
                    (3, "a", "__interrupt__", ("q2",)),
                ],
                [("a", "__interrupt__", ("q2",))],
            ),
            (
                [
                    (1, "a", "__interrupt__", ("q1",)),
                    (2, "a", "__resume__", ["one"]),
                    (3, "a", "__interrupt__", ("q2",)),
                    (4, "a", "__resume__", ["one", "two"]),
                ],
                [
                    ("a", "__resume__", ["one"]),
                    ("a", "__interrupt__", ("q2",)),
                    ("a", "__resume__", ["one", "two"]),
                ],
            ),
            (
                [
                    (0, "a", "__interrupt__", ("q1",)),
                    (0, "a", "__interrupt__", ("q2",)),
                ],
                [("a", "__interrupt__", ("q1",)), ("a", "__interrupt__", ("q2",))],
            ),
            ([], []),
        ],
        ids=[
            "one interrupt for each task",
            "a task that paused again keeps its latest interrupt",
            "whatever order the rows come back in",
            "a task that finished after it paused has none",
            "a task that pauses after it was stored as finished waits again",
            "writes on other channels stay as they are",
            "rows without an ID are all kept",
            "no rows",
        ],
    )
    def test_each_task_keeps_its_latest_interrupt_until_it_finishes(self, stored, kept):
        assert _latest_interrupts(stored) == kept


class _PausedStepState(TypedDict, total=False):
    call: str
    asked: int
    trail: Annotated[list[str], operator.add]


class _RequestsOnOneGraph:
    """One graph, compiled on a fresh saver for each request, as each request to DWS is."""

    _CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}

    def __init__(self, graph: StateGraph, savers: SaverFactory) -> None:
        self._graph = graph
        self._savers = savers

    async def request(self, graph_input: Any) -> dict[str, Any]:
        compiled = self._graph.compile(checkpointer=await self._savers())
        return await compiled.ainvoke(graph_input, self._CONFIG)

    async def waiting(self) -> dict[str, str]:
        """The ID of each interrupt that still waits, by the question it asks."""
        compiled = self._graph.compile(checkpointer=await self._savers())
        snapshot = await compiled.aget_state(self._CONFIG)
        return {pending.value: pending.id for pending in snapshot.interrupts}


def _subagents_that_ask(
    savers: SaverFactory,
    calls: Sequence[str] = ("call-a", "call-b"),
    asks_last: Optional[str] = None,
) -> _RequestsOnOneGraph:
    """Prepare -> one dispatch per call, in one step -> collect.

    Each dispatch runs a subgraph that asks once. The call named in `asks_last` asks after the others had time to
    run.
    """

    async def gate(state: _PausedStepState) -> _PausedStepState:
        if state["call"] == asks_last:
            await asyncio.sleep(0.05)
        answer = interrupt(f"question of {state['call']}")
        if answer == "fail":
            raise RuntimeError("The subagent failed")
        return {"trail": [f"{state['call']}: {answer}"]}

    async def tools(state: _PausedStepState) -> _PausedStepState:
        return {"trail": [f"{state['call']}: tool ran"]}

    subgraph = StateGraph(_PausedStepState)
    subgraph.add_node("gate", gate)
    subgraph.add_node("tools", tools)
    subgraph.add_edge(START, "gate")
    subgraph.add_edge("gate", "tools")
    subgraph.add_edge("tools", END)
    subagent = subgraph.compile()

    async def prepare(state: _PausedStepState) -> Command:
        return Command(goto=[Send("reviewer", {"call": call}) for call in calls])

    async def dispatch(
        state: _PausedStepState, config: RunnableConfig
    ) -> _PausedStepState:
        result = await subagent.ainvoke(state, config=config)
        return {"trail": result["trail"]}

    async def collect(state: _PausedStepState) -> _PausedStepState:
        return {"trail": ["collected"]}

    graph = StateGraph(_PausedStepState)
    graph.add_node("prepare", prepare, destinations=("reviewer",))
    graph.add_node("reviewer", dispatch)
    graph.add_node("collect", collect)
    graph.add_edge(START, "prepare")
    graph.add_edge("reviewer", "collect")
    graph.add_edge("collect", END)
    return _RequestsOnOneGraph(graph, savers)


def _one_subagent_that_asks_twice(savers: SaverFactory) -> _RequestsOnOneGraph:
    """One dispatch whose subagent asks, and asks again, so its task pauses twice in one step."""

    async def gate(state: _PausedStepState) -> _PausedStepState:
        asked = state.get("asked", 0) + 1
        answer = interrupt(f"question {asked}")
        return {"asked": asked, "trail": [f"question {asked}: {answer}"]}

    subgraph = StateGraph(_PausedStepState)
    subgraph.add_node("gate", gate)
    subgraph.add_edge(START, "gate")
    subgraph.add_conditional_edges(
        "gate", lambda state: "gate" if state["asked"] < 2 else END
    )
    subagent = subgraph.compile()

    async def dispatch(
        state: _PausedStepState, config: RunnableConfig
    ) -> _PausedStepState:
        result = await subagent.ainvoke({}, config=config)
        return {"trail": result["trail"]}

    graph = StateGraph(_PausedStepState)
    graph.add_node("reviewer", dispatch)
    graph.add_edge(START, "reviewer")
    graph.add_edge("reviewer", END)
    return _RequestsOnOneGraph(graph, savers)


class TestAPausedStepOverSeveralRequests:
    """A step that pauses keeps its interrupts in GitLab until every task of it finished."""

    @pytest.fixture(
        params=[memory_savers, gitlab_savers], ids=["InMemorySaver", "GitLabWorkflow"]
    )
    def savers(self, request: pytest.FixtureRequest) -> SaverFactory:
        return request.param()

    @pytest.mark.asyncio
    async def test_a_task_that_was_answered_is_no_longer_listed(
        self, savers: SaverFactory
    ):
        flow = _subagents_that_ask(savers)
        await flow.request({})
        asked = await flow.waiting()

        await flow.request(Command(resume={asked["question of call-b"]: "approve"}))

        assert await flow.waiting() == {
            "question of call-a": asked["question of call-a"]
        }

    @pytest.mark.asyncio
    async def test_a_task_that_failed_after_its_answer_is_still_listed(
        self, savers: SaverFactory
    ):
        flow = _subagents_that_ask(savers)
        await flow.request({})
        asked = await flow.waiting()

        with pytest.raises(RuntimeError, match="The subagent failed"):
            await flow.request(Command(resume={asked["question of call-b"]: "fail"}))

        # A retry asks again, so the question it failed on still waits.
        assert await flow.waiting() == asked

    @pytest.mark.asyncio
    async def test_a_task_that_paused_again_is_listed_once(self, savers: SaverFactory):
        flow = _subagents_that_ask(savers)
        await flow.request({})
        asked = await flow.waiting()

        await flow.request(None)
        await flow.request(None)

        assert await flow.waiting() == asked

    @pytest.mark.asyncio
    async def test_tasks_answered_one_request_at_a_time_each_run_once(
        self, savers: SaverFactory
    ):
        flow = _subagents_that_ask(savers)
        await flow.request({})
        asked = await flow.waiting()

        await flow.request(Command(resume={asked["question of call-b"]: "approve"}))
        result = await flow.request(
            Command(resume={asked["question of call-a"]: "reject"})
        )

        assert result["trail"] == [
            "call-a: reject",
            "call-a: tool ran",
            "call-b: approve",
            "call-b: tool ran",
            "collected",
        ]

    @pytest.mark.asyncio
    async def test_more_tasks_answered_in_one_request_than_gitlab_takes_in_one_batch(
        self, savers: SaverFactory
    ):
        calls = [
            f"call-{number}" for number in range(InMemoryRails.MAX_WRITES_PER_BATCH + 2)
        ]
        flow = _subagents_that_ask(savers, calls, asks_last=calls[-1])
        await flow.request({})
        asked = await flow.waiting()
        answered = {asked[f"question of {call}"]: "approve" for call in calls[:-1]}

        await flow.request(Command(resume=answered))

        assert set(await flow.waiting()) == {f"question of {calls[-1]}"}

    @pytest.mark.asyncio
    async def test_a_task_that_finished_is_stored_as_an_interrupt_with_nothing_in_it(
        self,
    ):
        rails = InMemoryRails()
        flow = _subagents_that_ask(gitlab_savers(rails))
        await flow.request({})
        asked = await flow.waiting()

        await flow.request(Command(resume={asked["question of call-b"]: "approve"}))

        # The channel and the shape are ones every gateway reads, so one from before this reads the row as no change.
        has_an_interrupt = [has_one for _task, has_one in rails.stored_interrupts()]
        assert has_an_interrupt.count(False) == 1
        assert has_an_interrupt[-1] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rails_class", [InMemoryRails, GraphQLTipRails])
    async def test_a_task_that_pauses_twice_in_one_step_resumes(
        self, rails_class: type[InMemoryRails]
    ):
        flow = _one_subagent_that_asks_twice(gitlab_savers(rails_class()))
        await flow.request({})
        await flow.request(Command(resume="approve"))

        result = await flow.request(Command(resume="approve"))

        assert result["trail"] == ["question 1: approve", "question 2: approve"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rails_class", [InMemoryRails, GraphQLTipRails])
    async def test_a_step_that_finishes_stores_no_row_for_its_finished_task(
        self, rails_class: type[InMemoryRails]
    ):
        rails = rails_class()
        flow = _one_subagent_that_asks_twice(gitlab_savers(rails))
        await flow.request({})
        await flow.request(Command(resume="approve"))
        await flow.request(Command(resume="approve"))

        # A row for each pause, at the nested run and at its dispatch, and none for a task that finished.
        assert [has_one for _task, has_one in rails.stored_interrupts()] == [True] * 4


class _TwoStepState(TypedDict, total=False):
    trail: Annotated[list[str], operator.add]
    fail: bool
    ask: bool


def _two_steps() -> StateGraph:
    """A graph of two steps, whose second step fails or asks when the state says so."""

    async def first(state: _TwoStepState) -> _TwoStepState:
        return {"trail": ["first"]}

    async def second(state: _TwoStepState) -> _TwoStepState:
        if state.get("fail"):
            raise RuntimeError("The second step failed")
        if state.get("ask"):
            interrupt("a question")
        return {"trail": ["second"]}

    graph = StateGraph(_TwoStepState)
    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    return graph


class TestTheLatestCheckpointOfARunThatSaved:
    """Once a run saved a checkpoint, that one is the latest, and not the tip the run started from."""

    _CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}

    @staticmethod
    def _save(
        checkpoint_ns: str = TOP_LEVEL_CHECKPOINT_NS, **channel_values: Any
    ) -> tuple[RunnableConfig, Checkpoint, CheckpointMetadata, ChannelVersions]:
        """A save of a new checkpoint, as LangGraph hands it to the saver."""
        return (
            {"configurable": {"thread_id": "1", "checkpoint_ns": checkpoint_ns}},
            {**empty_checkpoint(), "channel_values": channel_values},
            {"source": "loop", "step": 0, "parents": {}},
            {},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails_class",
        [InMemoryRails, GraphQLTipRails],
        ids=["tip read over REST", "tip from the workflow config"],
    )
    @pytest.mark.parametrize(
        "runs_before", [0, 1], ids=["the first run", "a later run"]
    )
    async def test_a_state_update_after_a_failed_run_builds_on_the_runs_last_checkpoint(
        self, rails_class: type[InMemoryRails], runs_before: int
    ):
        rails = rails_class()
        graph = _two_steps()
        for _ in range(runs_before):
            await graph.compile(checkpointer=await gitlab_savers(rails)()).ainvoke(
                {"trail": []}, self._CONFIG
            )
        failed = graph.compile(checkpointer=await gitlab_savers(rails)())
        with pytest.raises(RuntimeError, match="The second step failed"):
            await failed.ainvoke({"fail": True}, self._CONFIG)
        last_of_the_run = rails.stored()[-1]

        # What a failed run does to store its error entry.
        await failed.aupdate_state(self._CONFIG, {"trail": ["error entry"]})

        update = rails.stored()[-1]
        assert update["metadata"]["source"] == "update"
        assert update["parent_ts"] == last_of_the_run["thread_ts"]
        assert update["checkpoint"]["channel_values"]["trail"] == [
            *["first", "second"] * runs_before,
            "first",
            "error entry",
        ]

    @pytest.mark.asyncio
    async def test_the_latest_is_the_newest_checkpoint_whichever_save_finishes_last(
        self,
    ):
        saver = await gitlab_savers(InMemoryRails())()
        older, newer = self._save(trail=["older"]), self._save(trail=["newer"])
        await saver.aput(*newer)
        await saver.aput(*older)

        latest = await saver.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == newer[1]["id"]

    @pytest.mark.asyncio
    async def test_a_save_that_gitlab_refused_is_not_the_latest(self):
        rails = InMemoryRails()
        saver = await gitlab_savers(rails)()
        stored = self._save(trail=["stored"])
        await saver.aput(*stored)
        with (
            patch.object(
                rails,
                "apost",
                AsyncMock(return_value=GitLabHttpResponse(status_code=500, body={})),
            ),
            pytest.raises(CheckpointSaveError),
        ):
            await saver.aput(*self._save(trail=["refused"]))

        latest = await saver.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == stored[1]["id"]

    @pytest.mark.asyncio
    async def test_a_checkpoint_of_a_nested_run_is_not_the_latest_of_the_flow(self):
        saver = await gitlab_savers(InMemoryRails())()
        of_the_flow = self._save(trail=["flow"])
        await saver.aput(*of_the_flow)

        await saver.aput(*self._save(_NESTED_CHECKPOINT_NS, trail=["nested"]))

        latest = await saver.aget_tuple(self._CONFIG)
        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == of_the_flow[1]["id"]
        assert latest.checkpoint["channel_values"] == {"trail": ["flow"]}

    @pytest.mark.asyncio
    async def test_a_nested_run_that_saved_first_leaves_the_flow_with_no_latest_checkpoint(
        self,
    ):
        saver = await gitlab_savers()()

        await saver.aput(*self._save(_NESTED_CHECKPOINT_NS, trail=["nested"]))

        assert await saver.aget_tuple(self._CONFIG) is None

    @pytest.mark.asyncio
    async def test_a_nested_run_is_not_answered_with_the_checkpoint_the_flow_saved(
        self,
    ):
        saver = await gitlab_savers()()
        await saver.aput(*self._save(trail=["flow"]))

        latest_of_the_nested_run = await saver.aget_tuple(
            {"configurable": {"thread_id": "1", "checkpoint_ns": _NESTED_CHECKPOINT_NS}}
        )

        assert latest_of_the_nested_run is None

    @pytest.mark.asyncio
    async def test_the_latest_checkpoint_comes_with_the_interrupt_the_run_stored_for_it(
        self,
    ):
        paused = _two_steps().compile(
            checkpointer=await gitlab_savers(InMemoryRails())()
        )
        await paused.ainvoke({"ask": True}, self._CONFIG)

        snapshot = await paused.aget_state(self._CONFIG)

        assert [pending.value for pending in snapshot.interrupts] == ["a question"]

    @pytest.mark.asyncio
    async def test_the_latest_checkpoint_is_the_one_gitlab_stored_and_not_the_object_that_was_saved(
        self,
    ):
        saver = await gitlab_savers(InMemoryRails())()
        save = self._save(trail=["stored"])
        await saver.aput(*save)

        # A graph goes on with the values it handed to the saver.
        save[1]["channel_values"]["trail"].append("changed after the save")

        latest = await saver.aget_tuple(self._CONFIG)
        assert latest is not None
        assert latest.checkpoint["channel_values"] == {"trail": ["stored"]}

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_the_latest_is_read_by_thread_ts(
        self,
        incremental_enabled,
        gitlab_workflow,
        http_client,
        checkpoint_data,
        checkpoint_metadata,
        compressed_checkpoint_data,
    ):
        """Every new session has incremental checkpoints, so this is the read that GitLab.com serves."""
        await _admitted(gitlab_workflow)
        checkpoint = checkpoint_data[0]["checkpoint"]
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        await gitlab_workflow.aput(self._CONFIG, checkpoint, checkpoint_metadata, {})
        http_client.aget.return_value = GitLabHttpResponse(
            status_code=200, body=compressed_checkpoint_data[0]
        )

        latest = await gitlab_workflow.aget_tuple(self._CONFIG)

        http_client.aget.assert_called_once()
        assert (
            f"by_thread_ts?thread_ts={checkpoint['id']}"
            in http_client.aget.call_args[1]["path"]
        )
        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == checkpoint["id"]

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_a_saved_latest_that_is_not_found_raises(
        self,
        incremental_enabled,
        gitlab_workflow,
        http_client,
        checkpoint_data,
        checkpoint_metadata,
    ):
        await _admitted(gitlab_workflow)
        checkpoint = checkpoint_data[0]["checkpoint"]
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        await gitlab_workflow.aput(self._CONFIG, checkpoint, checkpoint_metadata, {})
        http_client.aget.return_value = GitLabHttpResponse(status_code=404, body={})

        with pytest.raises(CheckpointFetchError, match="saved last was not found"):
            await gitlab_workflow.aget_tuple(self._CONFIG)

    async def _a_save_that_names_a_row_and_gets_no_answer(
        self, gitlab_workflow: GitLabWorkflow, http_client: Mock, checkpoint: Checkpoint
    ) -> None:
        """A loop save that names a row, whose POST fails, so GitLab may or may not hold it."""
        await _admitted(gitlab_workflow)
        parent_id = empty_checkpoint()["id"]
        parent: RunnableConfig = {
            "configurable": {
                "thread_id": "1",
                "checkpoint_ns": TOP_LEVEL_CHECKPOINT_NS,
                "checkpoint_id": parent_id,
            }
        }
        gitlab_workflow.report_consumed_rows(
            lambda task_id: ["row-a"] if task_id == "task-1" else []
        )
        await gitlab_workflow.aput_writes(parent, [("trail", ["first"])], "task-1")
        http_client.apost.return_value = GitLabHttpResponse(status_code=500, body={})
        with pytest.raises(CheckpointSaveError):
            await gitlab_workflow.aput(
                parent, checkpoint, {"source": "loop", "step": 1, "parents": {}}, {}
            )

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_a_save_with_no_answer_that_gitlab_holds_is_the_latest(
        self,
        incremental_enabled,
        gitlab_workflow,
        http_client,
        checkpoint_data,
        compressed_checkpoint_data,
    ):
        unconfirmed = checkpoint_data[0]["checkpoint"]
        await self._a_save_that_names_a_row_and_gets_no_answer(
            gitlab_workflow, http_client, unconfirmed
        )
        http_client.aget.return_value = GitLabHttpResponse(
            status_code=200, body=compressed_checkpoint_data[0]
        )

        latest = await gitlab_workflow.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == unconfirmed["id"]
        # The checkpoint that was looked up is the one returned, it is not read a second time.
        http_client.aget.assert_called_once()
        assert (
            f"by_thread_ts?thread_ts={unconfirmed['id']}"
            in http_client.aget.call_args[1]["path"]
        )

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_a_save_with_no_answer_that_gitlab_lacks_falls_back_to_the_saved_one(
        self,
        incremental_enabled,
        gitlab_workflow,
        http_client,
        checkpoint_data,
        checkpoint_metadata,
        compressed_checkpoint_data,
    ):
        await _admitted(gitlab_workflow)
        saved = checkpoint_data[0]["checkpoint"]
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        await gitlab_workflow.aput(self._CONFIG, saved, checkpoint_metadata, {})
        unconfirmed = empty_checkpoint()
        await self._a_save_that_names_a_row_and_gets_no_answer(
            gitlab_workflow, http_client, unconfirmed
        )
        http_client.aget.side_effect = [
            GitLabHttpResponse(status_code=404, body={}),
            GitLabHttpResponse(status_code=200, body=compressed_checkpoint_data[0]),
        ]

        latest = await gitlab_workflow.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == saved["id"]
        assert [
            parse_qs(urlparse(call[1]["path"]).query)["thread_ts"][0]
            for call in http_client.aget.call_args_list
        ] == [
            unconfirmed["id"],
            saved["id"],
        ]

    @pytest.mark.asyncio
    async def test_a_save_with_no_answer_that_gitlab_lacks_is_looked_for_on_the_newest_page_only(
        self, gitlab_workflow, http_client, checkpoint_metadata
    ):
        await _admitted(gitlab_workflow)
        saved = empty_checkpoint()
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        await gitlab_workflow.aput(self._CONFIG, saved, checkpoint_metadata, {})
        await self._a_save_that_names_a_row_and_gets_no_answer(
            gitlab_workflow, http_client, empty_checkpoint()
        )
        # GitLab refused the save with no answer, so the newest page starts with the saved one.
        older = [f"0000000{n}-0000-0000-0000-000000000000" for n in range(4, 0, -1)]
        mock_aget, requested_params = _paginated_checkpoints_aget(
            [
                [
                    _make_gl_checkpoint(saved["id"], WorkflowStatusEnum.EXECUTION),
                    _make_gl_checkpoint(older[0], WorkflowStatusEnum.EXECUTION),
                ],
                [
                    _make_gl_checkpoint(ts, WorkflowStatusEnum.EXECUTION)
                    for ts in older[1:]
                ],
            ]
        )
        http_client.aget = mock_aget

        latest = await gitlab_workflow.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == saved["id"]
        # One page for the save with no answer, one for the saved one.
        assert [params["page"] for params in requested_params] == ["1", "1"]

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_a_newer_stored_save_replaces_an_older_save_with_no_answer(
        self, incremental_enabled, gitlab_workflow, http_client, checkpoint_data
    ):
        await _admitted(gitlab_workflow)
        older = empty_checkpoint()
        await self._a_save_that_names_a_row_and_gets_no_answer(
            gitlab_workflow, http_client, older
        )
        newer = empty_checkpoint()
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        # A save that names no row, such as a state update, stored after the one that got no answer.
        await gitlab_workflow.aput(
            self._CONFIG, newer, {"source": "update", "step": 2, "parents": {}}, {}
        )
        stored = {checkpoint["id"]: checkpoint for checkpoint in (older, newer)}

        async def by_thread_ts(path: str, **_: Any) -> GitLabHttpResponse:
            thread_ts = parse_qs(urlparse(path).query)["thread_ts"][0]
            body = {
                **{k: v for k, v in checkpoint_data[0].items() if k != "checkpoint"},
                "thread_ts": thread_ts,
                "compressed_checkpoint": compress_checkpoint(stored[thread_ts]),
            }
            return GitLabHttpResponse(status_code=200, body=body)

        http_client.aget.side_effect = by_thread_ts

        latest = await gitlab_workflow.aget_tuple(self._CONFIG)

        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == newer["id"]

    @pytest.mark.asyncio
    async def test_with_incremental_checkpoints_a_failed_read_of_a_save_with_no_answer_raises(
        self, incremental_enabled, gitlab_workflow, http_client, checkpoint_data
    ):
        await self._a_save_that_names_a_row_and_gets_no_answer(
            gitlab_workflow, http_client, checkpoint_data[0]["checkpoint"]
        )
        http_client.aget.return_value = GitLabHttpResponse(status_code=500, body={})

        with pytest.raises(CheckpointFetchError):
            await gitlab_workflow.aget_tuple(self._CONFIG)

    @pytest.mark.asyncio
    async def test_a_saved_latest_that_the_listing_does_not_have_raises(
        self, gitlab_workflow, http_client, checkpoint_data, checkpoint_metadata
    ):
        await _admitted(gitlab_workflow)
        checkpoint = checkpoint_data[0]["checkpoint"]
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
        await gitlab_workflow.aput(self._CONFIG, checkpoint, checkpoint_metadata, {})
        http_client.aget.return_value = GitLabHttpResponse(status_code=200, body=[])

        with pytest.raises(CheckpointFetchError, match="saved last was not found"):
            await gitlab_workflow.aget_tuple(self._CONFIG)


_MESSAGE = "MARKER-a-message-from-the-mailbox"
# The saves of one run of `_claims_and_renders`: 1 the input, 2 the step that starts the claimer, 3 the first
# checkpoint that holds what the claimer rendered, then one for each step after it.
_CARRYING_SAVE = 3


class _MailboxState(TypedDict, total=False):
    conversation_history: Annotated[list[str], operator.add]
    notes: Annotated[list[str], operator.add]


async def _claimer(_state: _MailboxState, runtime: Runtime[RunInbox]) -> _MailboxState:
    """What an agent does with the run's inbox: it claims, and writes what it claimed into its history."""
    claimed = runtime.context.claim(
        current_task_id(runtime), Claimant(accepts_unaddressed=True)
    )
    return {
        "conversation_history": [
            message.text
            for message in claimed
            if not isinstance(message, InternalDirective)
        ],
        "notes": ["claimer ran"],
    }


async def _finishes(_state: _MailboxState) -> _MailboxState:
    return {"notes": ["sibling"]}


async def _fails(_state: _MailboxState) -> _MailboxState:
    raise ValueError("The sibling failed")


async def _pauses(_state: _MailboxState) -> _MailboxState:
    return {"notes": [f"sibling {interrupt('May I?')}"]}


def _claims_and_renders(sibling: Any = None, *, fan_out: bool = False) -> Any:
    """The claimer, with a sibling in the same step when one is given, then two more steps."""

    async def step(_state: _MailboxState) -> _MailboxState:
        return {"notes": ["step"]}

    graph: Any = StateGraph(_MailboxState, context_schema=RunInbox)
    graph.add_node("claimer", _claimer)
    graph.add_node("after", step)
    graph.add_node("last", step)
    if sibling is not None:
        graph.add_node("sibling", sibling)
        # A plain edge and no join: the saver's encoder can't store the set a join keeps.
        graph.add_edge("sibling", "after")
    if fan_out:
        graph.add_conditional_edges(
            START, lambda _state: [Send("claimer", {}), Send("sibling", {})]
        )
    else:
        graph.add_edge(START, "claimer")
        if sibling is not None:
            graph.add_edge(START, "sibling")
    graph.add_edge("claimer", "after")
    graph.add_edge("after", "last")
    graph.add_edge("last", END)
    return graph


def _claims_in_a_nested_run() -> Any:
    """One step that runs a nested graph, whose only node is the claimer."""
    nested: Any = StateGraph(_MailboxState, context_schema=RunInbox)
    nested.add_node("claimer", _claimer)
    nested.add_edge(START, "claimer")
    nested.add_edge("claimer", END)
    subagent = nested.compile()

    async def dispatch(_state: _MailboxState, config: RunnableConfig) -> _MailboxState:
        result = await subagent.ainvoke({"notes": []}, config=config)
        return {"notes": [f"nested run rendered {result['conversation_history']}"]}

    graph: Any = StateGraph(_MailboxState, context_schema=RunInbox)
    graph.add_node("dispatch", dispatch)
    graph.add_edge(START, "dispatch")
    graph.add_edge("dispatch", END)
    return graph


class _RequestsWithAMailbox:
    """One graph on one in-memory GitLab with a mailbox.

    Each request gets a fresh saver and a fresh inbox with the queued messages in it, as each request to DWS does.
    """

    _CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}

    def __init__(self, graph: Any, rails: MailboxRails) -> None:
        self._graph = graph
        self.rails = rails
        self.saver: Any = None
        self.compiled: Any = None

    async def prepare(
        self,
        *,
        report_rows: bool = True,
        on_session_stopped: Optional[Callable[[], None]] = None,
    ) -> RunInbox:
        """Make the saver and the inbox of the next request, and tell the saver which rows each task claimed."""
        self.rails.begin_request()
        self.saver = await gitlab_savers(self.rails, on_session_stopped)()
        self.compiled = self._graph.compile(checkpointer=self.saver)
        inbox = RunInbox()
        for row in self.rails.queued():
            message = inbound_message(
                id=row["correlation_id"],
                content=[{"type": "text", "text": row["message"]}],
                sender=User(),
            )
            assert not isinstance(message, InvalidInput)
            inbox.put(message, row=True)
        if report_rows:
            self.saver.report_consumed_rows(inbox.rows_claimed_by)
        return inbox

    async def request(
        self,
        graph_input: Any,
        *,
        inbox: Optional[RunInbox] = None,
        faults: Optional[dict[int, str]] = None,
        holds: Optional[dict[int, asyncio.Event]] = None,
        **run: Any,
    ) -> dict[str, Any]:
        if inbox is None:
            inbox = await self.prepare()
        self.rails.begin_request(faults, holds)
        return await self.compiled.ainvoke(
            graph_input, self._CONFIG, context=inbox, **run
        )


@pytest.fixture(
    name="mailbox_rails",
    params=[MailboxRails, GraphQLTipMailboxRails],
    ids=["tip read over REST", "tip from the workflow config"],
)
def mailbox_rails_fixture(request: pytest.FixtureRequest) -> MailboxRails:
    return request.param()


class TestASaveNamesTheMailboxMessagesItsCheckpointHolds:
    """The save of the first checkpoint that holds a message names it, and GitLab consumes it with the checkpoint."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "graph",
        [
            _claims_and_renders(),
            _claims_and_renders(_finishes),
            _claims_and_renders(_finishes, fan_out=True),
        ],
        ids=["one task", "a sibling in the same step", "a fan-out"],
    )
    async def test_only_the_first_checkpoint_that_holds_the_message_names_it(
        self, mailbox_rails: MailboxRails, graph: Any
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(graph, mailbox_rails)

        await flow.request({"notes": []})

        assert [save.consumed_message_ids for save in mailbox_rails.saves] == [
            (),
            (),
            (message,),
            (),
            (),
        ]
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_two_messages_that_one_task_claimed_go_with_one_save(
        self, mailbox_rails: MailboxRails
    ):
        first, second = mailbox_rails.queue(_MESSAGE), mailbox_rails.queue("another")
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        await flow.request({"notes": []})

        assert mailbox_rails.consumed_message_ids_sent() == [(200, (first, second))]
        assert mailbox_rails.violations == []

    @pytest.mark.asyncio
    async def test_a_saver_that_was_told_of_no_rows_saves_as_it_always_did(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        on_session_stopped = Mock()
        await flow.request(
            {"notes": []},
            inbox=await flow.prepare(
                report_rows=False, on_session_stopped=on_session_stopped
            ),
        )

        save_bodies = [
            body
            for method, path, body in mailbox_rails.requests
            if method == "POST" and "/checkpoints" in path
        ]
        assert len(save_bodies) == 5
        assert not any("consumed_message_ids" in body for body in save_bodies)
        assert mailbox_rails.status_of(message) == "queued"
        on_session_stopped.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_message_stays_due_until_gitlab_stores_a_save_that_names_it(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        with pytest.raises(CheckpointSaveError):
            await flow.request(
                {"notes": []}, faults={_CARRYING_SAVE: FAIL, _CARRYING_SAVE + 1: FAIL}
            )

        assert mailbox_rails.consumed_message_ids_sent() == [
            (500, (message,)),
            (500, (message,)),
            (200, (message,)),
        ]
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_a_save_that_gitlab_stored_and_whose_reply_was_lost_is_accepted_again(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        with pytest.raises(CheckpointSaveError):
            await flow.request({"notes": []}, faults={_CARRYING_SAVE: LOSE_REPLY})

        # GitLab consumed the message with the first save, and takes the consumed message again from the next one.
        assert mailbox_rails.consumed_message_ids_sent() == [
            (200, (message,)),
            (200, (message,)),
        ]
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_a_save_that_the_http_client_sends_twice_is_accepted_twice(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        await flow.request({"notes": []}, faults={_CARRYING_SAVE: SEND_TWICE})

        assert mailbox_rails.consumed_message_ids_sent() == [
            (200, (message,)),
            (200, (message,)),
        ]
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_a_client_that_raises_keeps_the_message_due(
        self, mailbox_rails: MailboxRails, monkeypatch: pytest.MonkeyPatch
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)
        on_session_stopped = Mock()
        inbox = await flow.prepare(on_session_stopped=on_session_stopped)
        post = mailbox_rails.apost
        calls = 0

        async def times_out_once(path: str, body: Optional[str] = None, **_: Any):
            nonlocal calls
            calls += 1
            if calls == _CARRYING_SAVE:
                raise ExecutorRequestTimeoutError("POST", path, 1.0)
            return await post(path, body)

        monkeypatch.setattr(mailbox_rails, "apost", times_out_once)

        with pytest.raises(ExecutorRequestTimeoutError):
            await flow.request({"notes": []}, inbox=inbox)

        assert mailbox_rails.consumed_message_ids_sent() == [(200, (message,))]
        assert mailbox_rails.status_of(message) == "consumed"
        on_session_stopped.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_status_update_that_fails_after_the_save_does_not_name_the_message_again(
        self, mailbox_rails: MailboxRails, monkeypatch: pytest.MonkeyPatch
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)
        inbox = await flow.prepare()
        monkeypatch.setattr(
            flow.saver,
            "_flush_deferred_statuses",
            AsyncMock(side_effect=RuntimeError("The status PATCH failed.")),
        )

        with pytest.raises(RuntimeError, match="The status PATCH failed"):
            await flow.request({"notes": []}, inbox=inbox)

        assert mailbox_rails.consumed_message_ids_sent() == [(200, (message,))]

    @pytest.mark.asyncio
    async def test_a_claim_in_a_nested_run_goes_with_the_nested_runs_save(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_in_a_nested_run(), mailbox_rails)

        await flow.request({"notes": []})

        [save] = [save for save in mailbox_rails.saves if save.consumed_message_ids]
        assert save.consumed_message_ids == (message,)
        assert save.checkpoint_ns is not None
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_sync_durability_names_the_message_with_the_same_save(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        await flow.request({"notes": []}, durability="sync")

        assert [save.consumed_message_ids for save in mailbox_rails.saves][
            _CARRYING_SAVE - 1
        ] == (message,)
        assert mailbox_rails.violations == []


class TestAStepThatDidNotFinishNamesNoMessage:
    """No loop save is built on a step in which a sibling failed or paused, so the message stays queued.

    The saver keeps no writes of the claimer, which finished, so it runs again in the next request and claims the
    message again. Whether the claimer itself finished is the ledger's rule, tested in `test_mailbox_ledger.py`.
    """

    @pytest.mark.asyncio
    async def test_a_sibling_that_fails_leaves_the_message_queued_for_the_next_request(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        failed = _RequestsWithAMailbox(_claims_and_renders(_fails), mailbox_rails)

        with pytest.raises(ValueError, match="The sibling failed"):
            await failed.request({"notes": []})

        # The claimer finished, and no checkpoint was built on its step.
        assert mailbox_rails.consumed_message_ids_sent() == []
        assert mailbox_rails.status_of(message) == "queued"

        state = await _RequestsWithAMailbox(
            _claims_and_renders(_finishes), mailbox_rails
        ).request(None)

        assert state["conversation_history"] == [_MESSAGE]
        assert mailbox_rails.consumed_message_ids_sent() == [(200, (message,))]
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_a_sibling_that_pauses_leaves_the_message_queued_until_the_step_finishes(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(_pauses), mailbox_rails)

        await flow.request({"notes": []})

        assert mailbox_rails.consumed_message_ids_sent() == []
        assert mailbox_rails.status_of(message) == "queued"

        state = await flow.request(Command(resume="yes"))

        # The claimer ran again on the resume, and its render is in the state once.
        assert state["conversation_history"] == [_MESSAGE]
        assert mailbox_rails.consumed_message_ids_sent() == [(200, (message,))]
        assert mailbox_rails.violations == []
        assert mailbox_rails.lost_messages() == []


class TestWhatTheMailboxLedgerRestsOn:
    """Controls: each one breaks a rule the ledger rests on, and the in-memory GitLab notices."""

    @pytest.mark.asyncio
    async def test_parking_after_an_await_would_miss_the_save(
        self, mailbox_rails: MailboxRails, monkeypatch: pytest.MonkeyPatch
    ):
        mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)
        inbox = await flow.prepare()
        put_writes = flow.saver.aput_writes

        async def yields_first(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0)
            await put_writes(*args, **kwargs)

        monkeypatch.setattr(flow.saver, "aput_writes", yields_first)

        await flow.request({"notes": []}, inbox=inbox)

        # The save of the checkpoint with the render built its body before the message was parked.
        assert [save.consumed_message_ids for save in mailbox_rails.saves][
            _CARRYING_SAVE - 1
        ] == ()
        assert any(
            violation.startswith("late") for violation in mailbox_rails.violations
        )

    @pytest.mark.asyncio
    async def test_exit_durability_would_never_name_the_message(
        self, mailbox_rails: MailboxRails
    ):
        """No flow runs with `durability="exit"` (`AbstractWorkflow._checkpoint_durability`).

        In that mode LangGraph saves one checkpoint when the run ends, before it hands the saver the tasks' writes, so
        the stored checkpoint holds the render and its save names nothing.
        """
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)

        await flow.request({"notes": []}, durability="exit")

        assert mailbox_rails.renders(_MESSAGE) == 1
        assert mailbox_rails.consumed_message_ids_sent() == []
        assert mailbox_rails.status_of(message) == "queued"
        assert any(
            violation.startswith("late") for violation in mailbox_rails.violations
        )


class TestAStateUpdateNamesNoMailboxMessage:
    """A failed run stores its error entry with a state update, which is built on a checkpoint GitLab already has."""

    _RENDER_IS_NEVER_STORED = {
        _CARRYING_SAVE: FAIL,
        _CARRYING_SAVE + 1: FAIL,
        _CARRYING_SAVE + 2: FAIL,
    }

    async def _a_run_whose_render_gitlab_never_stored(
        self, rails: MailboxRails
    ) -> _RequestsWithAMailbox:
        flow = _RequestsWithAMailbox(_claims_and_renders(), rails)
        with pytest.raises(CheckpointSaveError):
            await flow.request({"notes": []}, faults=self._RENDER_IS_NEVER_STORED)
        rails.begin_request()
        return flow

    @pytest.mark.asyncio
    async def test_the_error_entry_of_a_failed_run_leaves_the_message_queued(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = await self._a_run_whose_render_gitlab_never_stored(mailbox_rails)

        await flow.compiled.aupdate_state(flow._CONFIG, {"notes": ["error entry"]})

        update = mailbox_rails.saves[-1]
        assert mailbox_rails.stored()[-1]["metadata"]["source"] == "update"
        assert (update.status_code, update.consumed_message_ids) == (200, ())
        assert mailbox_rails.status_of(message) == "queued"
        assert mailbox_rails.violations == []

        # The message is still queued, so the next request delivers it.
        await _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails).request(None)
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.renders(_MESSAGE) == 1
        assert mailbox_rails.lost_messages() == []

    @pytest.mark.asyncio
    async def test_the_error_entry_builds_on_a_stored_save_whose_answer_was_lost(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)
        with pytest.raises(CheckpointSaveError):
            await flow.request(
                {"notes": []},
                faults={
                    _CARRYING_SAVE: LOSE_REPLY,
                    _CARRYING_SAVE + 1: FAIL,
                    _CARRYING_SAVE + 2: FAIL,
                },
            )
        mailbox_rails.begin_request()

        await flow.compiled.aupdate_state(flow._CONFIG, {"notes": ["error entry"]})

        # GitLab stored the save that consumed the message, so the error entry goes on top of it.
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.stored()[-1]["metadata"]["source"] == "update"
        assert mailbox_rails.lost_messages() == []
        assert mailbox_rails.violations == []

    @pytest.mark.asyncio
    async def test_a_rule_that_names_due_messages_on_every_later_save_would_lose_the_message(
        self, mailbox_rails: MailboxRails, monkeypatch: pytest.MonkeyPatch
    ):
        """A control for "a row stays due on every later save in its namespace", read without the loop condition."""
        due = MailboxLedger.due
        monkeypatch.setattr(
            MailboxLedger,
            "due",
            lambda ledger, checkpoint_ns, parent, _source: due(
                ledger, checkpoint_ns, parent, "loop"
            ),
        )
        message = mailbox_rails.queue(_MESSAGE)
        flow = await self._a_run_whose_render_gitlab_never_stored(mailbox_rails)

        await flow.compiled.aupdate_state(flow._CONFIG, {"notes": ["error entry"]})

        # GitLab consumed the message with a checkpoint that doesn't hold it, so no later request delivers it.
        assert mailbox_rails.status_of(message) == "consumed"
        assert mailbox_rails.renders(_MESSAGE) == 0
        assert any(
            violation.startswith("early") for violation in mailbox_rails.violations
        )
        assert mailbox_rails.lost_messages() == [_MESSAGE]


class TestASaveThatGitLabRefuses:
    """GitLab answers 409 to a save that names a message it handed back, which it does when the session is stopped."""

    async def _a_run_whose_message_was_handed_back(
        self, rails: MailboxRails
    ) -> tuple[str, _RequestsWithAMailbox, list[str]]:
        """Run a request whose message GitLab handed back, stopped the way `server.py` stops a run."""
        message = rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), rails)
        stops: list[str] = []
        run: Optional[asyncio.Future] = None

        def on_session_stopped() -> None:
            stops.append("stop")
            assert run is not None
            run.cancel(AIO_CANCEL_STOP_WORKFLOW_REQUEST)

        inbox = await flow.prepare(on_session_stopped=on_session_stopped)
        # The stop comes after the run listed the message and before the save that names it.
        rails.hand_back(message)
        run = asyncio.ensure_future(flow.request({"notes": []}, inbox=inbox))
        with pytest.raises(CancelledError) as stopped:
            await run
        assert str(stopped.value) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
        return message, flow, stops

    @pytest.mark.asyncio
    async def test_the_refusal_stops_the_run_once_and_nothing_more_of_it_is_stored(
        self, mailbox_rails: MailboxRails
    ):
        message, _, stops = await self._a_run_whose_message_was_handed_back(
            mailbox_rails
        )

        assert stops == ["stop"]
        assert 409 in [save.status_code for save in mailbox_rails.saves]
        assert [stored["metadata"]["step"] for stored in mailbox_rails.stored()] == [
            -1,
            0,
        ]
        assert mailbox_rails.renders(_MESSAGE) == 0
        assert mailbox_rails.status_of(message) == "returned"

    @pytest.mark.asyncio
    async def test_the_refusal_is_logged_as_a_warning(
        self, mailbox_rails: MailboxRails
    ):
        with capture_logs() as cap_logs:
            message, _, _ = await self._a_run_whose_message_was_handed_back(
                mailbox_rails
            )

        [refusal] = [
            log
            for log in cap_logs
            if log["event"].startswith("Checkpoint save refused")
        ]
        assert refusal["log_level"] == "warning"
        assert refusal["consumed_message_ids"] == [message]
        assert refusal["status_code"] == 409
        assert refusal["reason"] == "mailbox_message_handed_back"
        assert not any(log["event"] == "Failed to save checkpoint" for log in cap_logs)

    @pytest.mark.asyncio
    async def test_a_409_to_a_save_that_names_no_message_is_a_failed_save(
        self, mailbox_rails: MailboxRails, monkeypatch: pytest.MonkeyPatch
    ):
        on_session_stopped = Mock()
        saver = cast(
            GitLabWorkflow, await gitlab_savers(mailbox_rails, on_session_stopped)()
        )
        monkeypatch.setattr(
            mailbox_rails,
            "apost",
            AsyncMock(return_value=GitLabHttpResponse(status_code=409, body={})),
        )

        with pytest.raises(CheckpointSaveError) as raised:
            await saver.aput(*TestTheLatestCheckpointOfARunThatSaved._save())

        assert not isinstance(raised.value, CheckpointRefusedError)
        on_session_stopped.assert_not_called()

    @pytest.mark.asyncio
    async def test_with_nothing_to_stop_a_refusal_fails_the_save(
        self, mailbox_rails: MailboxRails
    ):
        message = mailbox_rails.queue(_MESSAGE)
        flow = _RequestsWithAMailbox(_claims_and_renders(), mailbox_rails)
        inbox = await flow.prepare()
        mailbox_rails.hand_back(message)

        with pytest.raises(CheckpointRefusedError):
            await flow.request({"notes": []}, inbox=inbox)
        assert mailbox_rails.renders(_MESSAGE) == 0


_LEAK_REFUSAL = ModelBoundaryRefusal(
    "boundary.model",
    "acme/platform/payments-api",
    12,
    "claude_haiku_5_5",
    "acme/platform/payments-api doesn't allow Claude Haiku 5.5. Choose another model.",
)


def _notifiable_refusal() -> NotifiableException:
    error = NotifiableException(_LEAK_REFUSAL.message)
    error.__cause__ = _LEAK_REFUSAL
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inner",
    [
        pytest.param(_LEAK_REFUSAL, id="refusal"),
        pytest.param(_notifiable_refusal(), id="notified-refusal"),
    ],
)
async def test_a_refusal_during_the_run_tracks_the_rule_and_no_path_or_model(
    gitlab_workflow: GitLabWorkflow, internal_event_client: Mock, inner
):
    """A refusal that ends a run part way is tracked as a failure by its rule: never the level's path nor the model."""
    gitlab_workflow._internal_event_client = internal_event_client
    gitlab_workflow._status_handler = AsyncMock()
    await _admitted(gitlab_workflow)

    await gitlab_workflow.__aexit__(TraceableException, TraceableException(inner), None)

    failures = [
        tracked.kwargs["additional_properties"]
        for tracked in internal_event_client.track_event.call_args_list
        if tracked.kwargs.get("event_name") == EventEnum.WORKFLOW_FINISH_FAILURE.value
    ]
    assert [properties.property for properties in failures] == ["boundary.model"]
    for tracked in internal_event_client.track_event.call_args_list:
        dumped = repr(tracked.kwargs.get("additional_properties"))
        assert "acme" not in dumped
        assert "Claude Haiku" not in dumped


class TestWhatTheTipOfAStoppedTurnHolds:
    """What ``GitLabWorkflow`` keeps of a run that stopped, which the chat engine reads back as the tip.

    ``ChatFlow`` recovers a stopped turn from the tip, and reads the recovery back from its stored state
    (``ChatFlow._recover_turn``, ``classify_tip``).
    """

    _CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}

    @staticmethod
    def _save(
        source: Literal["input", "loop"], **channel_values: Any
    ) -> tuple[RunnableConfig, Checkpoint, CheckpointMetadata, ChannelVersions]:
        """A save of a new top-level checkpoint, as LangGraph hands it to the saver."""
        return (
            {
                "configurable": {
                    "thread_id": "1",
                    "checkpoint_ns": TOP_LEVEL_CHECKPOINT_NS,
                }
            },
            {**empty_checkpoint(), "channel_values": channel_values},
            {"source": source, "step": -1 if source == "input" else 0, "parents": {}},
            {},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails_class",
        [InMemoryRails, GraphQLTipRails],
        ids=["tip read over REST", "tip from the workflow config"],
    )
    async def test_an_input_checkpoint_keeps_the_input_it_queues(
        self, rails_class: type[InMemoryRails]
    ):
        """A turn that stopped before its first node left this at the tip, with the turn's input still queued."""
        rails = rails_class()
        queued = {"status": "execution", "ui_chat_log": ["the stopped message"]}
        await (await gitlab_savers(rails)()).aput(
            *self._save("input", status="idle", __start__=queued)
        )

        tip = await (await gitlab_savers(rails)()).aget_tuple(self._CONFIG)

        assert tip is not None
        assert tip.metadata["source"] == "input"
        assert tip.checkpoint["channel_values"]["__start__"] == queued

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails_class",
        [InMemoryRails, GraphQLTipRails],
        ids=["tip read over REST", "tip from the workflow config"],
    )
    async def test_a_status_write_is_not_stored_with_the_tip(
        self, rails_class: type[InMemoryRails]
    ):
        """A recovery's status is a write until its first step is saved, so the tip still holds the stopped status."""
        rails = rails_class()
        saved = await (await gitlab_savers(rails)()).aput(
            *self._save("loop", status="execution")
        )

        await (await gitlab_savers(rails)()).aput_writes(
            saved, [("status", WorkflowStatusEnum.RECOVERY.value)], "task-1"
        )

        tip = await (await gitlab_savers(rails)()).aget_tuple(self._CONFIG)
        assert tip is not None
        assert not tip.pending_writes
        assert tip.checkpoint["channel_values"]["status"] == "execution"
        assert rails.stored()[-1]["writes"] == []


class _SubagentWaitsState(TypedDict, total=False):
    status: str


_APPROVAL = Question(in_reply_to="ai-1", asker="supervisor/developer#call-1")


def _a_flow_whose_subagent_waits(saver: BaseCheckpointSaver) -> Any:
    """A flow that says it is executing while a nested run of it waits at a gate, which asks through the inbox."""

    async def start(_state: _SubagentWaitsState) -> _SubagentWaitsState:
        return {"status": WorkflowStatusEnum.EXECUTION}

    async def gate(
        _state: _SubagentWaitsState, runtime: Runtime[RunInbox]
    ) -> _SubagentWaitsState:
        answer_or_pause(runtime, _APPROVAL)
        return {}

    subagent: Any = StateGraph(_SubagentWaitsState, context_schema=RunInbox)
    subagent.add_node("gate", gate)
    subagent.add_edge(START, "gate")
    subagent.add_edge("gate", END)

    flow: Any = StateGraph(_SubagentWaitsState, context_schema=RunInbox)
    flow.add_node("start", start)
    flow.add_node("subagent", subagent.compile())
    flow.add_edge(START, "start")
    flow.add_edge("start", "subagent")
    flow.add_edge("subagent", END)
    return flow.compile(checkpointer=saver)


class TestRestoreTheStatusAResumeFound:
    """A resume that leaves a task paused, with no status of its own, leaves the session waiting as it found it."""

    @staticmethod
    async def _found(
        gitlab_workflow: GitLabWorkflow,
        status: str,
        *,
        sent: Sequence[WorkflowStatusEventEnum] = (WorkflowStatusEventEnum.RESUME,),
        paused: bool = True,
    ) -> AsyncMock:
        """A request that found the session in `status`, sent these status events, and has a task paused or not."""
        gitlab_workflow._workflow_config["workflow_status"] = status
        gitlab_workflow._status_handler = AsyncMock()
        for event in sent:
            await gitlab_workflow._update_workflow_status(event)
        gitlab_workflow._paused_tasks["checkpoint-1"].update(
            {"task-1"} if paused else set()
        )
        return gitlab_workflow._status_handler.update_workflow_status

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("found_status", "restored"),
        [
            (
                WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
                WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
            ),
            (
                WorkflowStatusEnum.INPUT_REQUIRED,
                WorkflowStatusEventEnum.REQUIRE_INPUT,
            ),
            (
                WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
                WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
            ),
        ],
    )
    async def test_it_restores_the_waiting_status_the_request_found(
        self, gitlab_workflow, found_status, restored
    ):
        update_status = await self._found(gitlab_workflow, found_status)

        assert await gitlab_workflow._restore_the_status_a_resume_found() is True

        assert [call.args[1] for call in update_status.call_args_list] == [
            WorkflowStatusEventEnum.RESUME,
            restored,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("found_status", "sent", "paused"),
        [
            (
                WorkflowStatusEnum.INPUT_REQUIRED,
                [
                    WorkflowStatusEventEnum.RESUME,
                    WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
                ],
                True,
            ),
            (WorkflowStatusEnum.INPUT_REQUIRED, [WorkflowStatusEventEnum.RETRY], True),
            (
                WorkflowStatusEnum.INPUT_REQUIRED,
                [WorkflowStatusEventEnum.RESUME],
                False,
            ),
            (WorkflowStatusEnum.CREATED, [WorkflowStatusEventEnum.RESUME], True),
            ("running", [WorkflowStatusEventEnum.RESUME], True),
            ("stopped", [WorkflowStatusEventEnum.RESUME], True),
            ("finished", [WorkflowStatusEventEnum.RESUME], True),
            ("failed", [WorkflowStatusEventEnum.RESUME], True),
            ("paused", [WorkflowStatusEventEnum.RESUME], True),
            ("idle", [WorkflowStatusEventEnum.RESUME], True),
        ],
        ids=[
            "the request sent a status of its own after the resume",
            "the request was not a resume",
            "nothing is paused",
            "the session was found created",
            "the session was found running",
            "the session was found stopped",
            "the session was found finished",
            "the session was found failed",
            "the session was found paused",
            "the session was found idle",
        ],
    )
    async def test_it_sends_nothing_otherwise(
        self, gitlab_workflow, found_status, sent, paused
    ):
        update_status = await self._found(
            gitlab_workflow, found_status, sent=sent, paused=paused
        )

        assert await gitlab_workflow._restore_the_status_a_resume_found() is False

        assert [call.args[1] for call in update_status.call_args_list] == sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize("paused_again", [True, False])
    async def test_a_clean_exit_restores_it_only_if_a_step_paused_again_in_the_request(
        self, gitlab_workflow, internal_event_client, paused_again: bool
    ):
        await _admitted(gitlab_workflow)
        gitlab_workflow._internal_event_client = internal_event_client
        update_status = await self._found(
            gitlab_workflow, WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED
        )
        if paused_again:
            gitlab_workflow._steps_with_a_pause.add("checkpoint-1")

        await gitlab_workflow.__aexit__(None, None, None)

        restored = WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL in [
            call.args[1] for call in update_status.call_args_list
        ]
        assert restored == paused_again

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("paused", "status_events"),
        [
            (
                True,
                [WorkflowStatusEventEnum.RESUME, WorkflowStatusEventEnum.REQUIRE_INPUT],
            ),
            (False, [WorkflowStatusEventEnum.RESUME]),
        ],
        ids=["a task is paused", "nothing is paused"],
    )
    async def test_a_refused_request_restores_it_when_the_checkpoint_status_is_running(
        self,
        http_client,
        workflow_id,
        workflow_type,
        internal_event_client: Mock,
        paused: bool,
        status_events,
    ):
        gitlab_workflow, status_handler = _make_workflow_for_reconciliation(
            http_client,
            workflow_id,
            workflow_type,
            checkpoint_status=WorkflowStatusEnum.EXECUTION,
        )
        gitlab_workflow._internal_event_client = internal_event_client
        if paused:
            gitlab_workflow._paused_tasks["checkpoint-1"].add("task-1")

        with pytest.raises(InvalidRequestException):
            async with gitlab_workflow:
                raise InvalidRequestException("The reply answers nothing.")

        assert [
            call.args[1]
            for call in status_handler.update_workflow_status.call_args_list
        ] == status_events

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails_class", [InMemoryRails, GraphQLTipRails], ids=["REST", "GraphQL"]
    )
    async def test_a_reply_refused_once_the_waiting_questions_are_read_restores_it(
        self, rails_class: type[InMemoryRails]
    ):
        """The request learns that a task waits from what GitLab stored, as the entry of a flow with an inbox does.

        GraphQL hands the request the tip without its writes, so only reading the questions shows the paused task.
        """
        config: RunnableConfig = {"configurable": {"thread_id": "1"}}
        rails = rails_class()
        savers = gitlab_savers(rails)
        await _a_flow_whose_subagent_waits(await savers()).ainvoke(
            {}, config, context=RunInbox()
        )
        sent_before = len(rails.status_events)

        later_request = unentered_gitlab_workflow(rails)
        later_request._workflow_config["workflow_status"] = (
            "tool_call_approval_required"
        )
        flow = _a_flow_whose_subagent_waits(later_request)
        with pytest.raises(InvalidRequestException):
            async with later_request:
                assert await waiting_questions(flow, config) == (_APPROVAL,)
                raise InvalidRequestException("The reply answers no waiting question.")

        assert rails.status_events[sent_before:] == [
            "resume",
            "require_tool_call_approval",
        ]


_DROP = WorkflowStatusEventEnum.DROP.value
_STOP = WorkflowStatusEventEnum.STOP.value
# A run that never started is a rejection, so a failure or a cancellation before admission is tracked as one.
_REJECT = EventEnum.WORKFLOW_REJECT.value


class _OneNodeState(TypedDict):
    done: bool


class TestTheEntryStatusIsSentOnceTheRunIsAdmitted:
    """With ``dap_send_entry_status_on_admission``, Rails hears an entry's status event only once the flow admits the
    run (``GitLabWorkflow.admit``).

    An entry the flow refuses, or a run that ends before it is admitted, leaves Rails as it found it.
    """

    @pytest.fixture(autouse=True, name="flag_on")
    def flag_on_fixture(self):
        current_feature_flag_context.set(
            {FeatureFlag.DAP_SEND_ENTRY_STATUS_ON_ADMISSION.value}
        )

    @pytest.fixture(name="stopped_session")
    def stopped_session_fixture(
        self,
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
        internal_event_client,
    ) -> GitLabWorkflow:
        """A session the user stopped, so the entry is a stop-recovery, which Rails records as a ``retry``."""
        workflow_config["workflow_status"] = "stopped"
        workflow_config["first_checkpoint"] = {"checkpoint": "{}"}
        http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
        session = GitLabWorkflow(
            http_client, workflow_id, workflow_type, workflow_config
        )
        session._internal_event_client = internal_event_client
        session._status_handler = AsyncMock()
        return session

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "enabled_flags,sent_on_entry",
        [
            ({FeatureFlag.DAP_SEND_ENTRY_STATUS_ON_ADMISSION.value}, []),
            (set(), [WorkflowStatusEventEnum.RETRY.value]),
        ],
        ids=["sent_on_admission", "sent_on_entry"],
    )
    async def test_the_entry_event_is_sent_and_tracked_once(
        self,
        stopped_session,
        workflow_id,
        internal_event_client,
        enabled_flags,
        sent_on_entry,
    ):
        """Rails hears the entry once: on admission with the flag, and on entry without it, as before the flag."""
        current_feature_flag_context.set(enabled_flags)
        update_status = stopped_session._status_handler.update_workflow_status

        async with stopped_session:
            assert [c.args[1] for c in update_status.await_args_list] == sent_on_entry

            await stopped_session.admit()
            await stopped_session.admit()

            update_status.assert_awaited_once_with(
                workflow_id, WorkflowStatusEventEnum.RETRY.value
            )
            assert [
                c.kwargs["event_name"]
                for c in internal_event_client.track_event.call_args_list
            ] == [EventEnum.WORKFLOW_RETRY.value]

    @staticmethod
    async def _save(session, checkpoint_data, checkpoint_metadata) -> None:
        config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
        await session.aput(
            config,
            checkpoint_data[0]["checkpoint"],
            checkpoint_metadata,
            ChannelVersions(),
        )

    @staticmethod
    async def _write(session) -> None:
        config = {"configurable": {"checkpoint_id": "parent-checkpoint"}}
        await session.aput_writes(
            config, [("status", WorkflowStatusEnum.EXECUTION.value)], "task-1"
        )

    @pytest.mark.asyncio
    async def test_a_run_writes_to_the_session_only_once_it_is_admitted(
        self, stopped_session, http_client, checkpoint_data, checkpoint_metadata
    ):
        """Rails hasn't heard the entry of a run that wasn't admitted, so the run may not move the session's tip."""
        http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})

        async with stopped_session:
            with pytest.raises(RunNotAdmittedError):
                await self._save(stopped_session, checkpoint_data, checkpoint_metadata)
            with pytest.raises(RunNotAdmittedError):
                await self._write(stopped_session)
            http_client.apost.assert_not_awaited()

            await stopped_session.admit()
            await self._save(stopped_session, checkpoint_data, checkpoint_metadata)

        http_client.apost.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_state_update_of_a_run_that_was_never_admitted_stores_nothing(self):
        """A failure handler writes the error through ``aupdate_state``, which LangGraph saves with ``aput``."""
        rails = InMemoryRails()
        config: RunnableConfig = {"configurable": {"thread_id": "1"}}

        def one_node_graph(saver: BaseCheckpointSaver) -> Any:
            graph = StateGraph(_OneNodeState)
            graph.add_node("step", lambda _: {"done": True})
            graph.add_edge(START, "step")
            graph.add_edge("step", END)
            return graph.compile(checkpointer=saver)

        current_feature_flag_context.set(set())
        async with unentered_gitlab_workflow(rails) as saver:
            await one_node_graph(saver).ainvoke({"done": False}, config)
        stored = rails.stored()

        current_feature_flag_context.set(
            {FeatureFlag.DAP_SEND_ENTRY_STATUS_ON_ADMISSION.value}
        )
        async with unentered_gitlab_workflow(rails) as saver:
            with pytest.raises(RunNotAdmittedError):
                await one_node_graph(saver).aupdate_state(config, {"done": False})

        assert rails.stored() == stored

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error,tracked,sent",
        [
            (
                UnsupportedStatusEvent("refused by Rails"),
                [EventEnum.WORKFLOW_REJECT.value],
                [WorkflowStatusEventEnum.RETRY.value],
            ),
            (
                ForbiddenStatusEvent("forbidden by Rails", "retry"),
                [EventEnum.WORKFLOW_REJECT.value],
                [WorkflowStatusEventEnum.RETRY.value],
            ),
            (
                SessionAlreadyStopped(WorkflowStatusEventEnum.RETRY, {}),
                [],
                [WorkflowStatusEventEnum.RETRY.value],
            ),
            (
                RuntimeError("Failed to update workflow with 'retry' status: 503"),
                [_REJECT],
                [WorkflowStatusEventEnum.RETRY.value, _DROP],
            ),
            (
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [_REJECT],
                [WorkflowStatusEventEnum.RETRY.value, _STOP],
            ),
        ],
        ids=[
            "rails_refused_the_transition",
            "rails_forbade_the_transition",
            "rails_already_stopped_the_session",
            "the_send_failed",
            "the_user_stopped_during_the_send",
        ],
    )
    async def test_a_failed_admission_drops_the_session_only_when_rails_may_have_recorded_the_event(
        self, stopped_session, workflow_id, internal_event_client, error, tracked, sent
    ):
        """A Rails refusal is a definite answer, so nothing more is sent.

        Any other failure to send doesn't prove that Rails missed the event, so a best-effort DROP follows, as on entry.
        """
        stopped_session._status_handler.update_workflow_status.side_effect = [
            error,
            None,
        ]

        with pytest.raises(type(error)):
            async with stopped_session:
                await stopped_session.admit()

        assert (
            stopped_session._status_handler.update_workflow_status.await_args_list
            == [call(workflow_id, event) for event in sent]
        )
        assert [
            tracked_call.kwargs["event_name"]
            for tracked_call in internal_event_client.track_event.call_args_list
        ] == tracked

    @staticmethod
    async def _end_before_admission(
        session: GitLabWorkflow, error: Optional[BaseException]
    ) -> None:
        """Enter `session` and end it with `error`, or cleanly with None, before the flow admits the run."""
        if error is None:
            async with session:
                return
        with pytest.raises(type(error)):
            async with session:
                raise error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "workflow_status,error,sent,tracked",
        [
            ("stopped", None, [], []),
            ("stopped", InvalidRequestException("refused"), [], []),
            ("stopped", RuntimeError("compile failed"), [], [_REJECT]),
            (
                "stopped",
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [],
                [_REJECT],
            ),
            ("failed", CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST), [], [_REJECT]),
            ("stopped", CancelledError(), [], [_REJECT]),
            ("input_required", RuntimeError("fetch"), [], [_REJECT]),
            ("created", ValueError("bad JSON"), [_DROP], [_REJECT]),
            ("running", RuntimeError("fetch"), [_DROP], [_REJECT]),
            ("created", InvalidRequestException("refused"), [], []),
            ("running", InvalidRequestException("refused"), [], []),
            (
                "created",
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [_STOP],
                [_REJECT],
            ),
            (
                "running",
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [_STOP],
                [_REJECT],
            ),
            (
                "input_required",
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [_STOP],
                [_REJECT],
            ),
            (
                "idle",
                CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                [_STOP],
                [_REJECT],
            ),
            (
                "input_required",
                CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
                [],
                [_REJECT],
            ),
            (
                "created",
                CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
                [_DROP],
                [_REJECT],
            ),
            (
                "running",
                CancelledError("Client-side streaming has been closed."),
                [_DROP],
                [_REJECT],
            ),
        ],
        ids=[
            "the_run_ended",
            "the_flow_refused_the_entry",
            "the_run_failed",
            "the_user_stopped_the_run",
            "the_user_stopped_a_failed_session",
            "the_run_was_cancelled",
            "a_reply_failed",
            "a_first_entry_failed",
            "a_reconnect_failed",
            "the_flow_refused_a_first_entry",
            "the_flow_refused_a_reconnect",
            "the_user_stopped_a_first_entry",
            "the_user_stopped_a_reconnect",
            "the_user_stopped_a_reply",
            "the_user_stopped_a_new_turn",
            "the_infrastructure_stopped_a_reply",
            "the_infrastructure_stopped_a_first_entry",
            "the_client_left_a_reconnect",
        ],
    )
    async def test_a_run_that_ends_before_it_is_admitted_sends_a_user_stop_and_cleans_up_a_session_that_waits_on_a_run(
        self,
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
        internal_event_client,
        workflow_status,
        error,
        sent,
        tracked,
    ):
        """Nothing ran, so Rails is left as the entry found it: no reconcile, and no status event but two.

        Rails hears about a user stop only if DWS sends it, so a stop is sent from every status Rails takes one from.
        Only a run clears `created` and `running`, so any other failure or cancellation drops a session that Rails
        holds in either. A reconnect isn't guaranteed, so it would otherwise wait for the stuck-session cleanup. Every
        ending but a refused entry is tracked as a rejection.
        """
        workflow_config["workflow_status"] = workflow_status
        workflow_config["first_checkpoint"] = (
            None if workflow_status == "created" else {"checkpoint": "{}"}
        )
        session = GitLabWorkflow(
            http_client, workflow_id, workflow_type, workflow_config
        )
        session._internal_event_client = internal_event_client
        session._status_handler = AsyncMock()

        await self._end_before_admission(session, error)

        assert [
            c.args[1]
            for c in session._status_handler.update_workflow_status.await_args_list
        ] == sent
        session._status_handler.get_workflow_status.assert_not_awaited()
        assert [
            c.kwargs["event_name"]
            for c in internal_event_client.track_event.call_args_list
        ] == tracked

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cancel_message,drop_kwargs",
        [
            (
                AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
                {"drop_reason": BOUNDARY_TOKEN_EXPIRED_DROP_REASON},
            ),
            (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, {}),
        ],
        ids=["the_boundary_token_expired", "the_infrastructure_stopped"],
    )
    async def test_a_drop_on_a_cancellation_before_admission_keeps_the_token_expiry_reason(
        self, stopped_session, workflow_id, cancel_message, drop_kwargs
    ):
        """Rails shows the cause of a drop, so a token that expired before admission names it, as after admission."""
        stopped_session._workflow_config["workflow_status"] = "running"

        await self._end_before_admission(
            stopped_session, CancelledError(cancel_message)
        )

        update = stopped_session._status_handler.update_workflow_status
        update.assert_awaited_once_with(workflow_id, _DROP, **drop_kwargs)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cancel_message,made_a_call,billed",
        [
            (AIO_CANCEL_STOP_WORKFLOW_REQUEST, True, True),
            (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, True, True),
            (AIO_CANCEL_STOP_WORKFLOW_REQUEST, False, False),
            (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, False, False),
            (AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED, True, False),
            ("Client-side streaming has been closed.", True, True),
            ("Client-side streaming has been closed.", False, False),
            (
                f"{AIO_CANCEL_SERVICE_ERROR}: Terminated workflow 1234 execution due to an RuntimeError: boom",
                True,
                False,
            ),
        ],
        ids=[
            "a_user_stop_after_a_call",
            "an_infrastructure_stop_after_a_call",
            "a_user_stop_with_no_call",
            "an_infrastructure_stop_with_no_call",
            "a_token_expiry_after_a_call",
            "a_client_that_left_after_a_call",
            "a_client_that_left_with_no_call",
            "a_gitlab_side_failure_after_a_call",
        ],
    )
    async def test_a_stop_before_admission_bills_the_calls_the_run_already_made(
        self,
        stopped_session,
        billing_event_service,
        billing_event_client,
        mock_user,
        mock_llm_operations,
        cancel_message,
        made_a_call,
        billed,
    ):
        """Model routing makes an LLM call before admission, and a stop or a client that left bills it, as after."""
        current_user.set(mock_user)
        stopped_session._billing_event_service = billing_event_service

        with pytest.raises(CancelledError):
            async with stopped_session:
                # Entering the run reset its operations, so the call routing made is recorded inside it.
                llm_operations.set(mock_llm_operations if made_a_call else [])
                raise CancelledError(cancel_message)

        # record_emitted fires on every billing attempt, so it also catches an empty attempt for a run with no call.
        assert billing_event_client.record_emitted.called is billed
        assert billing_event_client.send_billing_event.called is billed

    @pytest.mark.asyncio
    async def test_a_failure_before_admission_is_a_rejection_that_keeps_its_reason(
        self, stopped_session, workflow_id, internal_event_client
    ):
        """No start was tracked for the run, so it isn't a failure, but the reason stays to investigate a spike."""
        error = RuntimeError("catalog fetch failed")

        await self._end_before_admission(stopped_session, error)

        tracked = internal_event_client.track_event.call_args.kwargs
        assert tracked["event_name"] == _REJECT
        properties = tracked["additional_properties"]
        assert properties.label == EventLabelEnum.WORKFLOW_REJECT_LABEL.value
        assert properties.property == repr(error)
        assert properties.value == workflow_id
        assert properties.extra["error_type"] == "RuntimeError"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error,reason",
        [
            (
                RuntimeError("x" * (PROPERTY_MAX_LENGTH + 100)),
                repr(RuntimeError("x" * (PROPERTY_MAX_LENGTH + 100)))[
                    :PROPERTY_MAX_LENGTH
                ],
            ),
            (
                CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST),
                repr(CancelledError(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST)),
            ),
            (_LEAK_REFUSAL, "boundary.model"),
            (_notifiable_refusal(), "boundary.model"),
        ],
        ids=[
            "a_failure_with_a_long_message",
            "an_infrastructure_stop",
            "a_model_boundary_refusal",
            "a_notified_model_boundary_refusal",
        ],
    )
    async def test_a_rejection_before_admission_keeps_a_reason_safe_to_track(
        self, stopped_session, internal_event_client, error, reason
    ):
        """The reason is truncated, and a model boundary refusal is tracked by its rule alone, as after admission.

        A cancellation keeps its cancel message, which tells a user stop from an infrastructure stop.
        """
        await self._end_before_admission(stopped_session, error)

        properties = internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ]
        assert properties.property == reason
        assert properties.extra["error_type"] == type(error).__name__
        assert "acme" not in repr(properties)
        assert "Claude Haiku" not in repr(properties)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "drop_error",
        [
            SessionAlreadyStopped(WorkflowStatusEventEnum.DROP, "already stopped"),
            RuntimeError("503 from Rails"),
        ],
        ids=["already_stopped", "rails_error"],
    )
    async def test_a_failed_pre_admission_drop_does_not_mask_the_failure(
        self,
        http_client,
        workflow_id,
        workflow_type,
        workflow_config,
        internal_event_client,
        drop_error,
    ):
        """If the best-effort `drop` doesn't land, the run still ends with its own failure."""
        http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
        session = GitLabWorkflow(
            http_client, workflow_id, workflow_type, workflow_config
        )
        session._internal_event_client = internal_event_client
        session._status_handler = AsyncMock()
        session._status_handler.update_workflow_status = AsyncMock(
            side_effect=drop_error
        )

        with pytest.raises(ValueError, match="bad input JSON"):
            async with session:
                raise ValueError("bad input JSON")

        session._status_handler.update_workflow_status.assert_awaited_once_with(
            workflow_id, WorkflowStatusEventEnum.DROP.value
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error,audit_status",
        [
            (None, "success"),
            (InvalidRequestException("refused"), "failure"),
            (CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST), "stopped"),
        ],
    )
    async def test_a_run_that_ends_before_it_is_admitted_closes_its_audit_session(
        self, stopped_session, error, audit_status
    ):
        """The run config opened the audit session, so it is closed whether or not the run was admitted."""
        collector = Mock()
        with patch(
            "duo_workflow_service.checkpointer.gitlab_workflow.get_audit_collector",
            return_value=collector,
        ):
            await self._end_before_admission(stopped_session, error)

        collector.capture.assert_called_once()
        assert collector.capture.call_args.args[0].status == audit_status
