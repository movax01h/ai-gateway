# pylint: disable=too-many-lines
import asyncio
from json import dumps, loads
from unittest.mock import MagicMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from duo_workflow_service.checkpointer.gitlab_workflow import (
    WORKFLOW_STATUS_TO_CHECKPOINT_STATUS,
)
from duo_workflow_service.checkpointer.node_lifecycle import NodeEventLog, NodePhase
from duo_workflow_service.checkpointer.notifier import (
    _OMISSION_MARKER_ID,
    UI_CHAT_LOG_WIRE_BUDGET,
    UserInterface,
    _agent_token_totals,
)
from duo_workflow_service.entities.server_tool_blocks import BLOCKED_WEBSITE_MESSAGE
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    WorkflowStatusEnum,
)
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.workflows.type_definitions import (
    MAX_MESSAGE_SIZE,
    AdditionalContext,
)
from lib.context import client_capabilities, gitlab_version
from tests.duo_workflow_service.ui_chat_log_contract import (
    assert_client_valid_tool_info,
)


@pytest.fixture(name="outbox")
def outbox_fixture() -> MagicMock:
    return MagicMock(spec=Outbox())


@pytest.fixture(name="gl_version_18_7")
def gl_version_18_7_fixture():
    """Set GitLab version to 18.7.0 for client capabilities support."""
    gitlab_version.set("18.7.0")
    yield
    gitlab_version.set(None)


@pytest.fixture(name="checkpoint_notifier")
def checkpoint_notifier_fixture(
    outbox,
    gl_version_18_7,  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
):
    client_capabilities.set({"incremental_streaming", "tool_call_streaming"})
    return UserInterface(outbox=outbox, goal="test_goal")


@pytest.mark.asyncio
async def test_send_event_with_non_values_type(checkpoint_notifier):
    state = {"not_values_state": "state"}
    result = await checkpoint_notifier.send_event("not_values", state, False)
    assert result is None


@pytest.mark.asyncio
async def test_send_event_with_values_type(checkpoint_notifier):
    ui_chat_log = [
        {
            "content": "message",
            "role": "user",
            "status": "success",
            "additional_context": AdditionalContext(
                category="file", content="content", id="1"
            ),
            "message_id": "msg-123",
        }
    ]
    state = {
        "status": WorkflowStatusEnum.COMPLETED,
        "ui_chat_log": ui_chat_log,
        "plan": {"steps": ["step1", "step2"]},
    }
    await checkpoint_notifier.send_event("values", state, False)
    assert checkpoint_notifier.ui_chat_log == ui_chat_log
    assert checkpoint_notifier.ui_chat_log[0]["message_id"] == "msg-123"
    assert checkpoint_notifier.status == WorkflowStatusEnum.COMPLETED
    assert checkpoint_notifier.steps == ["step1", "step2"]
    action = checkpoint_notifier.outbox.put_action.call_args[0][0]

    # Action in outbox is a placeholder. We need to load the full latest checkpoint.
    action.newCheckpoint.CopyFrom(checkpoint_notifier.most_recent_new_checkpoint())

    assert action.newCheckpoint.goal == "test_goal"
    assert action.newCheckpoint.status == "FINISHED"
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {
                        "content": "message",
                        "role": "user",
                        "status": "success",
                        "additional_context": {
                            "category": "file",
                            "id": "1",
                            "content": "content",
                            "metadata": None,
                            "type": "AdditionalContext",
                        },
                        "message_id": "msg-123",
                    }
                ],
                "plan": {"steps": ["step1", "step2"]},
            }
        }
    )
    assert action.newCheckpoint.checkpoint == expected_checkpoint

    # Verify that last_sent_ui_message_id is tracked
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-123"

    # Send a second event with additional messages
    ui_chat_log_updated = ui_chat_log + [
        {
            "content": "second message",
            "role": "user",
            "status": "success",
            "additional_context": None,
            "message_id": "msg-456",
        }
    ]
    state_updated = {
        "status": WorkflowStatusEnum.COMPLETED,
        "ui_chat_log": ui_chat_log_updated,
        "plan": {"steps": ["step1", "step2"]},
    }
    await checkpoint_notifier.send_event("values", state_updated, False)

    # Get the most recent checkpoint
    action_updated = checkpoint_notifier.outbox.put_action.call_args[0][0]
    action_updated.newCheckpoint.CopyFrom(
        checkpoint_notifier.most_recent_new_checkpoint()
    )

    expected_checkpoint_updated = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {
                        "content": "message",
                        "role": "user",
                        "status": "success",
                        "additional_context": {
                            "category": "file",
                            "id": "1",
                            "content": "content",
                            "metadata": None,
                            "type": "AdditionalContext",
                        },
                        "message_id": "msg-123",
                    },
                    {
                        "content": "second message",
                        "role": "user",
                        "status": "success",
                        "additional_context": None,
                        "message_id": "msg-456",
                    },
                ],
                "plan": {"steps": ["step1", "step2"]},
            }
        }
    )
    assert action_updated.newCheckpoint.checkpoint == expected_checkpoint_updated
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-456"


@pytest.mark.asyncio
async def test_send_event_with_missing_plan_steps(checkpoint_notifier):
    state = {
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [
            {
                "content": "message",
                "message_type": MessageTypeEnum.AGENT,
                "message_sub_type": None,
                "timestamp": "2023-01-01T00:00:00+00:00",
                "status": None,
                "correlation_id": None,
                "tool_info": None,
                "additional_context": None,
                "message_id": "agent-msg-id",
            }
        ],
        "plan": {},
    }
    await checkpoint_notifier.send_event("values", state, False)
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {
                        "content": "message",
                        "message_type": MessageTypeEnum.AGENT,
                        "message_sub_type": None,
                        "timestamp": "2023-01-01T00:00:00+00:00",
                        "status": None,
                        "correlation_id": None,
                        "tool_info": None,
                        "additional_context": None,
                        "message_id": "agent-msg-id",
                    }
                ],
                "plan": {"steps": []},
            }
        }
    )
    action = checkpoint_notifier.outbox.put_action.call_args[0][0]

    # Action in outbox is a placeholder. We need to load the full latest checkpoint.
    action.newCheckpoint.CopyFrom(checkpoint_notifier.most_recent_new_checkpoint())

    assert action.newCheckpoint.checkpoint == expected_checkpoint

    # Verify empty ui_chat_log returns empty list on subsequent calls
    state_empty = {
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "plan": {},
    }
    await checkpoint_notifier.send_event("values", state_empty, False)
    action_empty = checkpoint_notifier.outbox.put_action.call_args[0][0]
    action_empty.newCheckpoint.CopyFrom(
        checkpoint_notifier.most_recent_new_checkpoint()
    )

    expected_checkpoint_empty = dumps(
        {
            "channel_values": {
                "ui_chat_log": [],
                "plan": {"steps": []},
            }
        }
    )
    assert action_empty.newCheckpoint.checkpoint == expected_checkpoint_empty


def test_workflow_status_mapping():
    expected_mapping = {
        WorkflowStatusEnum.EXECUTION: "RUNNING",
        # Rails and the client see a running session: neither has a status for a turn being recovered.
        WorkflowStatusEnum.RECOVERY: "RUNNING",
        WorkflowStatusEnum.ERROR: "FAILED",
        WorkflowStatusEnum.INPUT_REQUIRED: "INPUT_REQUIRED",
        WorkflowStatusEnum.IDLE: "IDLE",
        WorkflowStatusEnum.PLANNING: "RUNNING",
        WorkflowStatusEnum.PAUSED: "PAUSED",
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED: "PLAN_APPROVAL_REQUIRED",
        WorkflowStatusEnum.NOT_STARTED: "CREATED",
        WorkflowStatusEnum.COMPLETED: "FINISHED",
        WorkflowStatusEnum.CANCELLED: "STOPPED",
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED: "TOOL_CALL_APPROVAL_REQUIRED",
        WorkflowStatusEnum.APPROVAL_ERROR: "RUNNING",
    }

    for workflow_status, checkpoint_status in expected_mapping.items():
        assert (
            WORKFLOW_STATUS_TO_CHECKPOINT_STATUS[workflow_status] == checkpoint_status
        )

    assert len(WORKFLOW_STATUS_TO_CHECKPOINT_STATUS) == len(expected_mapping)


@pytest.mark.asyncio
async def test_init_sets_attributes(outbox):
    notifier = UserInterface(outbox=outbox, goal="custom_goal")
    assert notifier.outbox == outbox
    assert notifier.goal == "custom_goal"
    assert notifier.ui_chat_log == []
    assert notifier.status == WorkflowStatusEnum.NOT_STARTED
    assert notifier.steps == []
    assert notifier.latest_ai_message is None


@pytest.mark.parametrize(
    (
        "received_messages",
        "expected_messages",
    ),
    [
        (
            [
                AIMessageChunk(id="agent-msg-id", content="New message"),
            ],
            [
                {
                    "message_id": "agent-msg-id",
                    "status": None,
                    "correlation_id": None,
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "content": "New message",
                    "tool_info": None,
                    "additional_context": None,
                    "component_name": None,
                }
            ],
        ),
        (
            [
                AIMessageChunk(
                    id="agent-msg-id",
                    content=[{"text": "Nested content", "type": "text"}],
                ),
            ],
            [
                {
                    "message_id": "agent-msg-id",
                    "status": None,
                    "correlation_id": None,
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "content": "Nested content",
                    "tool_info": None,
                    "additional_context": None,
                    "component_name": None,
                }
            ],
        ),
        (
            [
                AIMessageChunk(id="different-msg-id", content="Different content"),
                AIMessageChunk(id="agent-msg-id", content="New content"),
            ],
            [
                {
                    "message_id": "different-msg-id",
                    "status": None,
                    "correlation_id": None,
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "content": "Different content",
                    "tool_info": None,
                    "additional_context": None,
                    "component_name": None,
                },
                {
                    "message_id": "agent-msg-id",
                    "status": None,
                    "correlation_id": None,
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "content": "New content",
                    "tool_info": None,
                    "additional_context": None,
                    "component_name": None,
                },
            ],
        ),
        (
            [
                AIMessageChunk(id="agent-msg-id", content="Existing "),
                AIMessageChunk(id="agent-msg-id", content="content"),
            ],
            [
                {
                    "message_id": "agent-msg-id",
                    "status": None,
                    "correlation_id": None,
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "content": "Existing content",
                    "tool_info": None,
                    "additional_context": None,
                    "component_name": None,
                },
            ],
        ),
        (
            [
                AIMessage(id="agent-msg-id", content="Existing "),
                AIMessage(id="agent-msg-id", content="content"),
            ],
            [],
        ),
    ],
)
@pytest.mark.asyncio
async def test_send_event_messages_stream(
    checkpoint_notifier,
    received_messages,
    expected_messages,
):
    with patch("duo_workflow_service.checkpointer.notifier.datetime") as mock_datetime:
        mock_now = Mock()
        mock_now.now.return_value.isoformat.return_value = "2023-01-01T00:00:00+00:00"
        mock_datetime.now = mock_now.now

        for message in received_messages:
            await checkpoint_notifier.send_event("messages", (message, {}), True)

        assert checkpoint_notifier.ui_chat_log == expected_messages

        action = checkpoint_notifier.outbox.put_action.call_args[0][0]

        # Action in outbox is a placeholder. We need to load the full latest checkpoint.
        action.newCheckpoint.CopyFrom(checkpoint_notifier.most_recent_new_checkpoint())

        assert action.newCheckpoint.goal == "test_goal"
        assert action.newCheckpoint.checkpoint is not None


@pytest.mark.asyncio
async def test_send_event_messages_stream_attributes_component_from_node(
    checkpoint_notifier,
):
    # The messages stream yields (chunk, metadata); metadata["langgraph_node"] is
    # the runtime node, e.g. "researcher#agent". The streamed entry must be stamped
    # with the bare component name so the client can attribute it to a graph node.
    await checkpoint_notifier.send_event(
        "messages",
        (
            AIMessageChunk(id="agent-msg-id", content="hello"),
            {"langgraph_node": "researcher#agent"},
        ),
        True,
    )

    assert checkpoint_notifier.ui_chat_log[-1]["component_name"] == "researcher"


@pytest.mark.asyncio
async def test_send_event_messages_stream_non_dict_metadata_yields_no_component(
    checkpoint_notifier,
):
    # When the messages-stream metadata is not a dict, attribution is skipped
    # gracefully: the entry is still created with component_name=None and no
    # exception is raised.
    await checkpoint_notifier.send_event(
        "messages",
        (AIMessageChunk(id="agent-msg-id", content="hello"), None),
        True,
    )

    assert checkpoint_notifier.ui_chat_log[-1]["component_name"] is None


@pytest.mark.asyncio
async def test_send_event_messages_stream_continuation_keeps_component(
    checkpoint_notifier,
):
    # The first chunk stamps component_name; a continuation chunk with the same
    # message id extends that entry and must not overwrite it, even when the
    # continuation carries no node metadata.
    await checkpoint_notifier.send_event(
        "messages",
        (
            AIMessageChunk(id="agent-msg-id", content="hello "),
            {"langgraph_node": "researcher#agent"},
        ),
        True,
    )
    await checkpoint_notifier.send_event(
        "messages",
        (AIMessageChunk(id="agent-msg-id", content="world"), {}),
        True,
    )

    assert len(checkpoint_notifier.ui_chat_log) == 1
    assert checkpoint_notifier.ui_chat_log[-1]["component_name"] == "researcher"
    assert checkpoint_notifier.ui_chat_log[-1]["content"] == "hello world"


@pytest.mark.asyncio
async def test_checkpoint_number_increments_on_send_event(checkpoint_notifier):
    assert checkpoint_notifier.checkpoint_number == 0

    state = {"status": WorkflowStatusEnum.PLANNING, "ui_chat_log": [], "plan": {}}
    await checkpoint_notifier.send_event("values", state, False)
    assert checkpoint_notifier.checkpoint_number == 1

    await checkpoint_notifier.send_event("values", state, False)
    assert checkpoint_notifier.checkpoint_number == 2


def test_most_recent_new_checkpoint(checkpoint_notifier):
    checkpoint_notifier.status = WorkflowStatusEnum.EXECUTION
    checkpoint_notifier.ui_chat_log = [{"content": "test", "message_id": "msg-1"}]
    checkpoint_notifier.steps = [{"step": "1"}]

    checkpoint = checkpoint_notifier.most_recent_new_checkpoint()

    assert checkpoint.goal == "test_goal"
    assert checkpoint.status == "RUNNING"
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [{"content": "test", "message_id": "msg-1"}],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint.checkpoint == expected_checkpoint
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-1"

    # Add more messages and verify the last sent message plus new ones are included
    checkpoint_notifier.ui_chat_log.append({"content": "test2", "message_id": "msg-2"})
    checkpoint_notifier.ui_chat_log.append({"content": "test3", "message_id": "msg-3"})

    checkpoint2 = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint2 = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test", "message_id": "msg-1"},
                    {"content": "test2", "message_id": "msg-2"},
                    {"content": "test3", "message_id": "msg-3"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint2.checkpoint == expected_checkpoint2
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-3"

    # Verify calling again with no new messages returns only the last sent message
    checkpoint3 = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint3 = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test3", "message_id": "msg-3"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint3.checkpoint == expected_checkpoint3


def test_most_recent_new_checkpoint_logs_tool_approval_request(checkpoint_notifier):
    """Checkpoint with a REQUEST tool_info triggers the approval logging path."""
    checkpoint_notifier.status = WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED
    checkpoint_notifier.ui_chat_log = [
        {
            "message_type": MessageTypeEnum.REQUEST,
            "tool_info": {
                "name": "run_command",
                "args": {"command": "git checkout feature/x"},
                "suggested_patterns": ["git checkout *"],
            },
            "message_id": "msg-1",
        }
    ]

    checkpoint = checkpoint_notifier.most_recent_new_checkpoint()
    data = checkpoint.checkpoint
    assert "suggested_patterns" in data
    assert "git checkout *" in data


@pytest.mark.asyncio
async def test_send_event_with_values_type_without_incremental_streaming(
    checkpoint_notifier,
):
    """Test that full chat log is sent when client doesn't support incremental streaming."""
    client_capabilities.set(set())

    ui_chat_log = [
        {
            "content": "message",
            "role": "user",
            "status": "success",
            "additional_context": None,
            "message_id": "msg-123",
        }
    ]
    state = {
        "status": WorkflowStatusEnum.COMPLETED,
        "ui_chat_log": ui_chat_log,
        "plan": {"steps": ["step1", "step2"]},
    }
    await checkpoint_notifier.send_event("values", state, False)

    action = checkpoint_notifier.outbox.put_action.call_args[0][0]
    action.newCheckpoint.CopyFrom(checkpoint_notifier.most_recent_new_checkpoint())

    # First checkpoint should contain the full chat log
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {
                        "content": "message",
                        "role": "user",
                        "status": "success",
                        "additional_context": None,
                        "message_id": "msg-123",
                    }
                ],
                "plan": {"steps": ["step1", "step2"]},
            }
        }
    )
    assert action.newCheckpoint.checkpoint == expected_checkpoint

    # Send a second event with additional messages
    ui_chat_log_updated = ui_chat_log + [
        {
            "content": "second message",
            "role": "user",
            "status": "success",
            "additional_context": None,
            "message_id": "msg-456",
        }
    ]
    state_updated = {
        "status": WorkflowStatusEnum.COMPLETED,
        "ui_chat_log": ui_chat_log_updated,
        "plan": {"steps": ["step1", "step2"]},
    }
    await checkpoint_notifier.send_event("values", state_updated, False)

    action_updated = checkpoint_notifier.outbox.put_action.call_args[0][0]
    action_updated.newCheckpoint.CopyFrom(
        checkpoint_notifier.most_recent_new_checkpoint()
    )

    expected_checkpoint_updated = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {
                        "content": "message",
                        "role": "user",
                        "status": "success",
                        "additional_context": None,
                        "message_id": "msg-123",
                    },
                    {
                        "content": "second message",
                        "role": "user",
                        "status": "success",
                        "additional_context": None,
                        "message_id": "msg-456",
                    },
                ],
                "plan": {"steps": ["step1", "step2"]},
            }
        }
    )
    assert action_updated.newCheckpoint.checkpoint == expected_checkpoint_updated


def test_most_recent_new_checkpoint_without_incremental_streaming(checkpoint_notifier):
    """Test that full chat log is always sent when incremental streaming is disabled."""
    client_capabilities.set(set())

    checkpoint_notifier.status = WorkflowStatusEnum.EXECUTION
    checkpoint_notifier.ui_chat_log = [{"content": "test", "message_id": "msg-1"}]
    checkpoint_notifier.steps = [{"step": "1"}]

    checkpoint = checkpoint_notifier.most_recent_new_checkpoint()

    assert checkpoint.goal == "test_goal"
    assert checkpoint.status == "RUNNING"
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [{"content": "test", "message_id": "msg-1"}],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint.checkpoint == expected_checkpoint

    checkpoint_notifier.ui_chat_log.append({"content": "test2", "message_id": "msg-2"})
    checkpoint_notifier.ui_chat_log.append({"content": "test3", "message_id": "msg-3"})

    checkpoint2 = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint2 = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test", "message_id": "msg-1"},
                    {"content": "test2", "message_id": "msg-2"},
                    {"content": "test3", "message_id": "msg-3"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint2.checkpoint == expected_checkpoint2

    # Verify calling again with no new messages still returns the full chat log
    checkpoint3 = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint3 = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test", "message_id": "msg-1"},
                    {"content": "test2", "message_id": "msg-2"},
                    {"content": "test3", "message_id": "msg-3"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint3.checkpoint == expected_checkpoint3


@pytest.mark.parametrize(
    ("chunks", "expected_log_ids", "expected_log_contents"),
    [
        pytest.param(
            [
                AIMessageChunk(id="resp_abc", content="Hello "),
                AIMessageChunk(id="lc_run_xyz", content="world"),
            ],
            ["resp_abc"],
            ["Hello world"],
        ),
        pytest.param(
            [
                AIMessageChunk(id="lc_run_xyz", content="Hello "),
                AIMessageChunk(id="lc_run_xyz", content="world"),
            ],
            ["lc_run_xyz"],
            ["Hello world"],
        ),
        pytest.param(
            [
                AIMessageChunk(id="lc_run_1", content="Hello "),
                AIMessageChunk(id="lc_run_2", content="world"),
            ],
            ["lc_run_1", "lc_run_2"],
            ["Hello ", "world"],
        ),
        pytest.param(
            [
                AIMessageChunk(id="resp_first", content="First "),
                AIMessageChunk(id="lc_run_a", content="chunk"),
                AIMessageChunk(id="resp_second", content="Second "),
                AIMessageChunk(id="lc_run_b", content="chunk"),
            ],
            ["resp_first", "resp_second"],
            ["First chunk", "Second chunk"],
        ),
        pytest.param(
            [AIMessageChunk(id=None, content="No id chunk")],
            [None],
            ["No id chunk"],
        ),
    ],
)
def test_append_chunk_to_ui_chat_log_with_id_replacement(
    checkpoint_notifier,
    chunks,
    expected_log_ids,
    expected_log_contents,
):
    for chunk in chunks:
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    ui_chat_log = checkpoint_notifier.ui_chat_log
    message_ids = [msg["message_id"] for msg in ui_chat_log]
    contents = [msg["content"] for msg in ui_chat_log]

    assert len(ui_chat_log) == len(expected_log_ids)
    assert message_ids == expected_log_ids
    assert contents == expected_log_contents


@pytest.mark.parametrize(
    ("incoming_messages", "expected_final_id", "expected_current_resp_id"),
    [
        pytest.param(
            [AIMessageChunk(id="resp_abc123", content="hello")],
            "resp_abc123",
            "resp_abc123",
        ),
        pytest.param(
            [
                AIMessageChunk(id="resp_abc123", content="start"),
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
            ],
            "resp_abc123",
            "resp_abc123",
        ),
        pytest.param(
            [AIMessageChunk(id="lc_run_xyz", content="chunk")],
            "lc_run_xyz",
            None,
        ),
        pytest.param(
            [
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
            ],
            "lc_run_xyz",
            None,
        ),
        pytest.param(
            [
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
                AIMessageChunk(id="lc_run_2", content="chunk"),
                AIMessageChunk(id="lc_run_3", content="chunk"),
            ],
            "lc_run_3",
            None,
        ),
        pytest.param(
            [
                AIMessageChunk(id="resp_abc123", content="start"),
                AIMessageChunk(id="some_other_id", content="other"),
            ],
            "some_other_id",
            "resp_abc123",
        ),
        pytest.param(
            [
                AIMessageChunk(id="resp_first", content="first"),
                AIMessageChunk(id="resp_second", content="second"),
                AIMessageChunk(id="lc_run_xyz", content="chunk"),
            ],
            "resp_second",
            "resp_second",
        ),
        pytest.param(
            [AIMessageChunk(id=None, content="no id")],
            None,
            None,
        ),
        pytest.param(
            [
                AIMessageChunk(id="resp_abc123", content="start"),
                AIMessageChunk(id=None, content="no id"),
            ],
            None,
            "resp_abc123",
        ),
    ],
)
def test_replace_langchain_id_with_open_ai_id(
    checkpoint_notifier,
    incoming_messages,
    expected_final_id,
    expected_current_resp_id,
):
    for message in incoming_messages:
        checkpoint_notifier._replace_langchain_id_with_open_ai_id(message)

    assert incoming_messages[-1].id == expected_final_id
    assert checkpoint_notifier.current_resp_id == expected_current_resp_id


@pytest.mark.asyncio
async def test_throttle_skips_checkpoint_within_window(checkpoint_notifier):
    """Rapid message events within the throttle window should only enqueue once."""
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.1
    ):
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        await checkpoint_notifier.send_event("messages", (message, {}), True)

    # Only the first call should have enqueued - the rest are within the throttle window
    assert checkpoint_notifier.outbox.put_action.call_count == 1


@pytest.mark.asyncio
async def test_throttle_allows_checkpoint_after_window(checkpoint_notifier):
    """A message event after the throttle window should enqueue a new checkpoint."""
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.05
    ):
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        # Simulate time passing beyond the throttle window
        checkpoint_notifier._throttle.last_enqueued_at -= 0.1
        await checkpoint_notifier.send_event("messages", (message, {}), True)

    assert checkpoint_notifier.outbox.put_action.call_count == 2


@pytest.mark.asyncio
async def test_throttle_trailing_edge_delivers_last_chunk(checkpoint_notifier):
    """The trailing edge task must fire after the throttle window to deliver the last chunk."""
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.05
    ):
        # First call enqueues immediately
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        assert checkpoint_notifier.outbox.put_action.call_count == 1

        # Second call is within window - skipped but trailing task scheduled
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        assert checkpoint_notifier.outbox.put_action.call_count == 1
        assert checkpoint_notifier._throttle.trailing_task is not None
        trailing_task = checkpoint_notifier._throttle.trailing_task

        # Verify the trailing task will eventually fire (without real sleep to avoid flakiness)
        assert not trailing_task.done()

        # Clean up: cancel the pending trailing task so it does not leak into
        # subsequent tests or cause the event loop to wait for it.
        trailing_task.cancel()
        try:
            await trailing_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_throttle_trailing_edge_replaced_by_new_chunk(checkpoint_notifier):
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.05
    ):
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        first_task = checkpoint_notifier._throttle.trailing_task

        await checkpoint_notifier.send_event("messages", (message, {}), True)
        second_task = checkpoint_notifier._throttle.trailing_task

    # Each within-window call replaces the trailing task with a new one
    assert second_task is not first_task
    assert first_task is not None
    assert second_task is not None

    # Clean up: cancel the pending trailing task so it does not leak into
    # subsequent tests or cause the event loop to wait for it.
    # Note: first_task was already cancelled by the third send_event call above.
    if second_task and not second_task.done():
        second_task.cancel()
        try:
            await second_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_values_event_bypasses_throttle(checkpoint_notifier):
    """Values events (status updates) must always enqueue immediately, ignoring throttle."""
    state = {"status": WorkflowStatusEnum.EXECUTION, "ui_chat_log": [], "plan": {}}
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.1
    ):
        # Exhaust the throttle window with a messages event
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        assert checkpoint_notifier.outbox.put_action.call_count == 1

        # Values event must still enqueue immediately despite being within the window
        await checkpoint_notifier.send_event("values", state, False)
        assert checkpoint_notifier.outbox.put_action.call_count == 2


def test_most_recent_new_checkpoint_with_missing_message_ids(checkpoint_notifier):
    """Test that messages without message_id are handled gracefully."""
    client_capabilities.set({"incremental_streaming"})

    checkpoint_notifier.status = WorkflowStatusEnum.EXECUTION
    checkpoint_notifier.ui_chat_log = [
        {"content": "test1"},  # No message_id
        {"content": "test2", "message_id": "msg-2"},
        {"content": "test3"},  # No message_id
        {"content": "test4", "message_id": "msg-4"},
    ]
    checkpoint_notifier.steps = [{"step": "1"}]

    checkpoint = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test1"},
                    {"content": "test2", "message_id": "msg-2"},
                    {"content": "test3"},
                    {"content": "test4", "message_id": "msg-4"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint.checkpoint == expected_checkpoint
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-4"

    checkpoint_notifier.ui_chat_log.append({"content": "test5"})
    checkpoint_notifier.ui_chat_log.append({"content": "test6", "message_id": "msg-6"})

    checkpoint2 = checkpoint_notifier.most_recent_new_checkpoint()
    expected_checkpoint2 = dumps(
        {
            "channel_values": {
                "ui_chat_log": [
                    {"content": "test4", "message_id": "msg-4"},
                    {"content": "test5"},
                    {"content": "test6", "message_id": "msg-6"},
                ],
                "plan": {"steps": [{"step": "1"}]},
            }
        }
    )
    assert checkpoint2.checkpoint == expected_checkpoint2
    assert checkpoint_notifier.last_sent_ui_message_id == "msg-6"


def _ai(total_tokens: int) -> AIMessage:
    """Build a token-bearing AIMessage with the given cumulative total."""
    return AIMessage(
        content="response",
        usage_metadata={
            "input_tokens": total_tokens - 1,
            "output_tokens": 1,
            "total_tokens": total_tokens,
        },
    )


@pytest.mark.parametrize(
    ("conversation_history", "expected"),
    [
        ({}, {}),
        ({"agent": []}, {}),  # empty list skipped
        (
            {"agent": [_ai(1234)], "executor": [_ai(5678)]},
            {"agent": 1234, "executor": 5678},
        ),
    ],
)
def test_agent_token_totals(conversation_history, expected):
    assert _agent_token_totals(conversation_history) == expected


@pytest.mark.asyncio
async def test_agent_context_usage_emission(checkpoint_notifier):
    """Stamped per-agent limit wins; unstamped agents fall back to global; empty agents skipped."""
    state = {
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "plan": {},
        "conversation_history": {
            "agent": [_ai(1234)],
            "developer_agent": [_ai(5678)],
            "empty_agent": [],
        },
        # Only "agent" runs a non-default model; developer_agent falls back.
        "agent_context_limits": {"agent": 64_000},
    }

    with patch(
        "duo_workflow_service.checkpointer.notifier.get_current_model_max_context_token_limit",
        return_value=200_000,
    ):
        await checkpoint_notifier.send_event("values", state, False)
        checkpoint = checkpoint_notifier.most_recent_new_checkpoint()

    usage = checkpoint.agent_context_usage
    assert "empty_agent" not in usage and len(usage) == 2
    assert usage["agent"].total_tokens == 1234
    assert usage["agent"].max_tokens == 64_000
    assert usage["developer_agent"].total_tokens == 5678
    assert usage["developer_agent"].max_tokens == 200_000


@pytest.mark.asyncio
async def test_agent_context_usage_reset_on_subsequent_event(checkpoint_notifier):
    """A later values event with no conversation_history clears the map."""
    populated_state = {
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "plan": {},
        "conversation_history": {"agent": [_ai(1234)]},
    }

    with patch(
        "duo_workflow_service.checkpointer.notifier.get_current_model_max_context_token_limit",
        return_value=200_000,
    ):
        await checkpoint_notifier.send_event("values", populated_state, False)
        first_checkpoint = checkpoint_notifier.most_recent_new_checkpoint()

    assert "agent" in first_checkpoint.agent_context_usage
    assert first_checkpoint.agent_context_usage["agent"].total_tokens == 1234

    # Second event without conversation_history must clear the stored map.
    reset_state = {
        "status": WorkflowStatusEnum.EXECUTION,
        "ui_chat_log": [],
        "plan": {},
    }
    await checkpoint_notifier.send_event("values", reset_state, False)
    second_checkpoint = checkpoint_notifier.most_recent_new_checkpoint()

    assert len(second_checkpoint.agent_context_usage) == 0


def _node_events_from(checkpoint) -> list[dict]:
    return loads(checkpoint.checkpoint)["channel_values"].get("node_events")


def test_checkpoint_includes_node_events_when_present(
    outbox,
    gl_version_18_7,  # pylint: disable=unused-argument  # sets capabilities version
):
    client_capabilities.set({"incremental_streaming"})
    log = NodeEventLog()
    log.record("run-1", "researcher", NodePhase.STARTED)
    log.record("run-1", "researcher", NodePhase.ENDED)
    notifier = UserInterface(outbox=outbox, goal="test_goal", node_event_log=log)
    notifier.status = WorkflowStatusEnum.EXECUTION

    assert _node_events_from(notifier.most_recent_new_checkpoint()) == [
        {"run_id": "run-1", "component": "researcher", "phase": "started"},
        {"run_id": "run-1", "component": "researcher", "phase": "ended"},
    ]


def test_checkpoint_omits_node_events_when_log_empty(outbox):
    notifier = UserInterface(
        outbox=outbox, goal="test_goal", node_event_log=NodeEventLog()
    )
    notifier.status = WorkflowStatusEnum.EXECUTION

    channel_values = loads(notifier.most_recent_new_checkpoint().checkpoint)[
        "channel_values"
    ]

    assert "node_events" not in channel_values


def test_checkpoint_omits_node_events_when_no_log(outbox):
    notifier = UserInterface(outbox=outbox, goal="test_goal")
    notifier.status = WorkflowStatusEnum.EXECUTION

    channel_values = loads(notifier.most_recent_new_checkpoint().checkpoint)[
        "channel_values"
    ]

    assert "node_events" not in channel_values


def test_node_events_sent_incrementally_advancing_only_on_send(
    outbox,
    gl_version_18_7,  # pylint: disable=unused-argument  # sets capabilities version
):
    # The cursor advances only when a checkpoint is composed for sending, so each
    # checkpoint carries only the events appended since the previous one.
    client_capabilities.set({"incremental_streaming"})
    log = NodeEventLog()
    notifier = UserInterface(outbox=outbox, goal="test_goal", node_event_log=log)
    notifier.status = WorkflowStatusEnum.EXECUTION

    log.record("run-1", "build_context", NodePhase.STARTED)
    assert _node_events_from(notifier.most_recent_new_checkpoint()) == [
        {"run_id": "run-1", "component": "build_context", "phase": "started"},
    ]

    log.record("run-1", "build_context", NodePhase.ENDED)
    log.record("run-2", "researcher", NodePhase.STARTED)
    assert _node_events_from(notifier.most_recent_new_checkpoint()) == [
        {"run_id": "run-1", "component": "build_context", "phase": "ended"},
        {"run_id": "run-2", "component": "researcher", "phase": "started"},
    ]

    # Nothing new appended -> key omitted entirely.
    channel_values = loads(notifier.most_recent_new_checkpoint().checkpoint)[
        "channel_values"
    ]
    assert "node_events" not in channel_values


def test_node_events_sent_in_full_without_incremental_streaming(outbox):
    # Without the incremental capability the full log is resent each checkpoint;
    # the client deduplicates by (run_id, phase).
    client_capabilities.set(set())
    log = NodeEventLog()
    notifier = UserInterface(outbox=outbox, goal="test_goal", node_event_log=log)
    notifier.status = WorkflowStatusEnum.EXECUTION

    log.record("run-1", "researcher", NodePhase.STARTED)
    assert _node_events_from(notifier.most_recent_new_checkpoint()) == [
        {"run_id": "run-1", "component": "researcher", "phase": "started"},
    ]

    log.record("run-1", "researcher", NodePhase.ENDED)
    assert _node_events_from(notifier.most_recent_new_checkpoint()) == [
        {"run_id": "run-1", "component": "researcher", "phase": "started"},
        {"run_id": "run-1", "component": "researcher", "phase": "ended"},
    ]


# ---------------------------------------------------------------------------
# Tests for secret redaction in streamed content
# ---------------------------------------------------------------------------


class TestStreamingSecretRedaction:
    """Tests that secret redaction is applied to streamed LLM chunks."""

    @pytest.fixture(name="outbox")
    def outbox_fixture(self) -> MagicMock:
        return MagicMock(spec=Outbox())

    @pytest.mark.asyncio
    async def test_redact_secrets_for_ui_called_on_first_chunk(self, outbox):
        """redact_secrets_for_ui is called when the first chunk of a message arrives."""
        notifier = UserInterface(outbox=outbox, goal="goal")
        original_content = "some content"
        redacted_content = "redacted content"
        message = AIMessageChunk(id="msg-1", content=original_content)

        with patch(
            "duo_workflow_service.checkpointer.notifier.redact_secrets_for_ui",
            return_value=redacted_content,
        ) as mock_redact:
            await notifier.send_event("messages", (message, {}), True)

        mock_redact.assert_called_once_with(original_content, tool_name="streaming")
        assert len(notifier.ui_chat_log) == 1
        assert notifier.ui_chat_log[0]["content"] == redacted_content

    @pytest.mark.asyncio
    async def test_redact_secrets_for_ui_called_on_accumulated_chunks(self, outbox):
        """redact_secrets_for_ui is called with the full accumulated text on each chunk."""
        notifier = UserInterface(outbox=outbox, goal="goal")
        chunk1 = AIMessageChunk(id="msg-1", content="Hello ")
        chunk2 = AIMessageChunk(id="msg-1", content="world")

        with patch(
            "duo_workflow_service.checkpointer.notifier.redact_secrets_for_ui",
            side_effect=lambda text, **_: text,
        ) as mock_redact:
            await notifier.send_event("messages", (chunk1, {}), True)
            await notifier.send_event("messages", (chunk2, {}), True)

        # First call: just the first chunk text
        assert mock_redact.call_args_list[0].args[0] == "Hello "
        # Second call: accumulated text from both chunks
        assert mock_redact.call_args_list[1].args[0] == "Hello world"
        assert len(notifier.ui_chat_log) == 1
        assert notifier.ui_chat_log[0]["content"] == "Hello world"

    @pytest.mark.asyncio
    async def test_safe_content_not_modified(self, outbox):
        """When redact_secrets_for_ui returns the same content, it is stored as-is."""
        notifier = UserInterface(outbox=outbox, goal="goal")
        safe_content = "Here is the result of your request."
        message = AIMessageChunk(id="msg-1", content=safe_content)

        # Use the real redact_secrets_for_ui -- safe content should pass through unchanged
        await notifier.send_event("messages", (message, {}), True)

        assert len(notifier.ui_chat_log) == 1
        assert notifier.ui_chat_log[0]["content"] == safe_content


# ---------------------------------------------------------------------------
# Tests for _find_ui_chat_log_entry
# ---------------------------------------------------------------------------


class TestFindUiChatLogEntry:
    """Tests for looking up UI chat log entries by identity rather than position."""

    def test_returns_none_when_message_id_is_falsy(self, checkpoint_notifier):
        checkpoint_notifier.ui_chat_log = [{"message_id": "msg-1"}]

        assert checkpoint_notifier._find_ui_chat_log_entry(None) is None
        assert checkpoint_notifier._find_ui_chat_log_entry("") is None

    def test_returns_none_when_no_entry_matches(self, checkpoint_notifier):
        checkpoint_notifier.ui_chat_log = [{"message_id": "msg-1"}]

        assert checkpoint_notifier._find_ui_chat_log_entry("missing") is None

    def test_finds_entry_by_id_regardless_of_position(self, checkpoint_notifier):
        target = {"message_id": "msg-1", "message_type": MessageTypeEnum.AGENT}
        checkpoint_notifier.ui_chat_log = [
            target,
            {"message_id": "msg-2", "message_type": MessageTypeEnum.TOOL},
        ]

        assert checkpoint_notifier._find_ui_chat_log_entry("msg-1") is target

    def test_message_type_filter_excludes_mismatched_type(self, checkpoint_notifier):
        checkpoint_notifier.ui_chat_log = [
            {"message_id": "msg-1", "message_type": MessageTypeEnum.TOOL},
        ]

        assert (
            checkpoint_notifier._find_ui_chat_log_entry(
                "msg-1", message_type=MessageTypeEnum.AGENT
            )
            is None
        )

    def test_returns_most_recent_match_when_ids_repeat(self, checkpoint_notifier):
        # Ids aren't expected to repeat in practice, but the lookup scans from
        # the end, so if they ever did, the most recent one wins.
        older = {"message_id": "msg-1", "message_type": MessageTypeEnum.AGENT}
        newer = {"message_id": "msg-1", "message_type": MessageTypeEnum.AGENT}
        checkpoint_notifier.ui_chat_log = [older, newer]

        assert checkpoint_notifier._find_ui_chat_log_entry("msg-1") is newer


# ---------------------------------------------------------------------------
# Tests for identity-based lookup in _append_chunk_to_ui_chat_log
# ---------------------------------------------------------------------------


class TestAppendChunkIdentityLookup:
    """The AGENT entry being streamed into is located by id, not by assuming it is the last item in the log, since other
    entries may be appended after it in between chunks of the same message."""

    def test_continuation_updates_agent_entry_even_if_not_last(
        self, checkpoint_notifier
    ):
        first_chunk = AIMessageChunk(id="run-1", content="Hello")
        checkpoint_notifier._append_chunk_to_ui_chat_log(first_chunk)

        # Something else (e.g. a tool card from another code path) gets
        # appended after the AGENT entry before the next chunk arrives.
        other_entry = {
            "message_id": "other-id",
            "message_type": MessageTypeEnum.TOOL,
            "content": "unrelated",
        }
        checkpoint_notifier.ui_chat_log.append(other_entry)

        second_chunk = AIMessageChunk(id="run-1", content=" world")
        checkpoint_notifier._append_chunk_to_ui_chat_log(second_chunk)

        agent_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(agent_entries) == 1
        assert agent_entries[0]["content"] == "Hello world"
        # The unrelated entry appended in between is untouched.
        assert other_entry in checkpoint_notifier.ui_chat_log
        assert other_entry["content"] == "unrelated"

    def test_continuation_silently_drops_update_when_agent_entry_missing(
        self, checkpoint_notifier
    ):
        # If the AGENT entry backing latest_ai_message is no longer in
        # ui_chat_log (e.g. removed by a state reset in between chunks),
        # _find_ui_chat_log_entry returns None and the content update is
        # dropped rather than raising or recreating the entry.
        first_chunk = AIMessageChunk(id="run-1", content="Hello")
        checkpoint_notifier._append_chunk_to_ui_chat_log(first_chunk)

        checkpoint_notifier.ui_chat_log = []

        second_chunk = AIMessageChunk(id="run-1", content=" world")
        checkpoint_notifier._append_chunk_to_ui_chat_log(second_chunk)

        assert checkpoint_notifier.ui_chat_log == []
        assert checkpoint_notifier.latest_ai_message.text() == "Hello world"


# ---------------------------------------------------------------------------
# Tests for _merge_ui_chat_log
# ---------------------------------------------------------------------------


class TestMergeUiChatLog:
    """Tests for merging the authoritative graph-state log with local PENDING entries not yet reflected in state."""

    def test_new_log_is_returned_unchanged_when_nothing_pending_locally(
        self, checkpoint_notifier
    ):
        new_log = [{"message_id": "msg-1", "status": None}]
        checkpoint_notifier.ui_chat_log = list(new_log)

        assert checkpoint_notifier._merge_ui_chat_log(new_log) == new_log

    def test_pending_entry_missing_from_new_log_is_preserved(self, checkpoint_notifier):
        pending_entry = {"message_id": "call-1", "status": ToolStatus.PENDING}
        checkpoint_notifier.ui_chat_log = [pending_entry]
        new_log = [{"message_id": "msg-1", "status": None}]

        merged = checkpoint_notifier._merge_ui_chat_log(new_log)

        assert merged == [pending_entry, {"message_id": "msg-1", "status": None}]

    def test_pending_entries_stay_before_entries_added_later(self, checkpoint_notifier):
        # The send cursor can point at a pending card, so nothing new may land
        # before it.
        user = {"message_id": "user-1", "status": None}
        first = {"message_id": "call-1", "status": ToolStatus.PENDING}
        second = {"message_id": "call-2", "status": ToolStatus.PENDING}
        checkpoint_notifier.ui_chat_log = [user, first, second]
        answer = {"message_id": "msg-1", "status": None}

        merged = checkpoint_notifier._merge_ui_chat_log([user, answer])

        assert merged == [user, first, second, answer]

    def test_non_pending_entry_missing_from_new_log_is_not_resurrected(
        self, checkpoint_notifier
    ):
        # Regression test: entries deliberately removed from authoritative
        # state (e.g. a reset to an empty log) must not be brought back just
        # because they aren't PENDING placeholders.
        stale_entry = {"message_id": "msg-1", "status": None}
        checkpoint_notifier.ui_chat_log = [stale_entry]

        assert checkpoint_notifier._merge_ui_chat_log([]) == []

    def test_pending_entry_without_message_id_is_not_carried_over(
        self, checkpoint_notifier
    ):
        # Regression test: a PENDING entry with no message_id must not be
        # carried over on every merge just because `None` is never in
        # known_ids (known_ids only ever contains truthy ids).
        pending_entry_without_id = {"message_id": None, "status": ToolStatus.PENDING}
        checkpoint_notifier.ui_chat_log = [pending_entry_without_id]
        new_log = [{"message_id": "msg-1", "status": None}]

        assert checkpoint_notifier._merge_ui_chat_log(new_log) == new_log

    @pytest.mark.parametrize(
        "stored_status", [ToolStatus.SUCCESS, ToolStatus.CANCELLED]
    )
    def test_pending_entry_already_reflected_in_new_log_is_not_duplicated(
        self, checkpoint_notifier, stored_status
    ):
        """A streamed pending card is replaced in place by its stored card, whatever status state gave it."""
        checkpoint_notifier.ui_chat_log = [
            {"message_id": "call-1", "status": ToolStatus.PENDING}
        ]
        new_log = [{"message_id": "call-1", "status": stored_status}]

        merged = checkpoint_notifier._merge_ui_chat_log(new_log)

        assert merged == new_log

    def test_merge_with_no_local_state_returns_new_log_unchanged(
        self, checkpoint_notifier
    ):
        new_log = [{"message_id": "msg-1", "status": None}]

        assert checkpoint_notifier._merge_ui_chat_log(new_log) == new_log


# ---------------------------------------------------------------------------
# Tests for the incremental-send cursor in _pop_recent_ui_chat_log_changes
# ---------------------------------------------------------------------------


class TestPopRecentUiChatLogChangesCursor:
    """Tests that the incremental-send cursor tracks the entry that might still receive further updates, rather than
    whatever is last in the list."""

    def test_falls_back_to_last_entry_id_when_not_streaming(self, checkpoint_notifier):
        # Plain "values" updates never set latest_ai_message; the cursor must
        # still advance to the last entry, exactly as before this was
        # generalized to consider latest_ai_message.
        checkpoint_notifier.ui_chat_log = [
            {"message_id": "msg-1"},
            {"message_id": "msg-2"},
        ]

        checkpoint_notifier._pop_recent_ui_chat_log_changes()

        assert checkpoint_notifier.last_sent_ui_message_id == "msg-2"

    def test_tracks_latest_ai_message_id_while_streaming(self, checkpoint_notifier):
        # While streaming, entries appended after the current AI message's
        # entry (e.g. by another component) must still be resent on the next
        # call, so the cursor tracks the AI message's id rather than the
        # position of the last entry in the list.
        checkpoint_notifier.latest_ai_message = AIMessageChunk(
            id="run-1", content="hello"
        )
        checkpoint_notifier.ui_chat_log = [
            {"message_id": "run-1"},
            {"message_id": "other-id"},
        ]

        checkpoint_notifier._pop_recent_ui_chat_log_changes()

        assert checkpoint_notifier.last_sent_ui_message_id == "run-1"

    def test_entry_updated_after_cursor_moved_past_it_is_still_resent(
        self, checkpoint_notifier
    ):
        # Regression test: previously the cursor was always set to the last
        # entry's id, so once a later entry had been sent, an earlier entry
        # that kept changing would never be included in a future checkpoint.
        checkpoint_notifier.latest_ai_message = AIMessageChunk(
            id="run-1", content="hello"
        )
        entry_1 = {"message_id": "run-1", "content": "v1"}
        entry_2 = {"message_id": "other-id", "content": "unchanged"}
        checkpoint_notifier.ui_chat_log = [entry_1, entry_2]

        first_sent = checkpoint_notifier._pop_recent_ui_chat_log_changes()
        assert [e["message_id"] for e in first_sent] == ["run-1", "other-id"]

        # entry_1 keeps changing even though entry_2 (positioned after it)
        # was already sent.
        entry_1["content"] = "v2"

        second_sent = checkpoint_notifier._pop_recent_ui_chat_log_changes()
        entry_1_resent = next(
            (e for e in second_sent if e["message_id"] == "run-1"), None
        )
        assert entry_1_resent is not None
        assert entry_1_resent["content"] == "v2"

    @staticmethod
    def _send_history_then_tool_only_chunk(notifier):
        notifier.ui_chat_log = [
            {"message_id": f"history-{i}", "content": f"old message {i}"}
            for i in range(50)
        ]
        assert len(notifier._pop_recent_ui_chat_log_changes()) == 50

        notifier._append_chunk_to_ui_chat_log(
            AIMessageChunk(
                id="run-tool-only",
                content="",
                tool_call_chunks=[
                    {
                        "name": "read_file",
                        "args": '{"file_path": "foo.py"}',
                        "id": "call_1",
                        "index": 0,
                    }
                ],
            )
        )
        return [e["message_id"] for e in notifier._pop_recent_ui_chat_log_changes()]

    def test_tool_call_only_ai_message_resends_only_last_entry_sent(
        self, checkpoint_notifier
    ):
        # A tool-call-only AI message has no entry keyed by its id, so the next
        # checkpoint starts at the last entry sent, not at the log start.
        client_capabilities.set({"incremental_streaming"})

        assert self._send_history_then_tool_only_chunk(checkpoint_notifier) == [
            "history-49"
        ]

        checkpoint_notifier.ui_chat_log.append(
            {"message_id": "call_1", "content": "Read foo.py"}
        )
        next_sent = checkpoint_notifier._pop_recent_ui_chat_log_changes()

        assert [entry["message_id"] for entry in next_sent] == [
            "history-49",
            "call_1",
        ]

    def test_streamed_tool_card_update_is_resent_without_history(
        self, checkpoint_notifier
    ):
        client_capabilities.set({"incremental_streaming", "tool_call_streaming"})

        assert self._send_history_then_tool_only_chunk(checkpoint_notifier) == [
            "history-49",
            "call_1",
        ]

        checkpoint_notifier.ui_chat_log[-1]["content"] = "Read foo.py"
        next_sent = checkpoint_notifier._pop_recent_ui_chat_log_changes()

        assert [entry["message_id"] for entry in next_sent] == ["call_1"]
        assert next_sent[0]["content"] == "Read foo.py"

    def test_server_tool_card_before_text_is_resent_without_history(
        self, checkpoint_notifier
    ):
        # The message's first entry is its server-tool card, keyed by the block id,
        # and its text after the card is keyed "<message id>:seg1".
        checkpoint_notifier.latest_ai_message = AIMessageChunk(
            id="run-1",
            content=[{"type": "server_tool_use", "id": "srvtoolu_1"}],
        )
        card = {"message_id": "srvtoolu_1", "status": "pending"}
        checkpoint_notifier.ui_chat_log = [
            {"message_id": "history-1"},
            card,
            {"message_id": "run-1:seg1"},
        ]

        checkpoint_notifier._pop_recent_ui_chat_log_changes()
        card["status"] = "success"
        second_sent = checkpoint_notifier._pop_recent_ui_chat_log_changes()

        assert [entry["message_id"] for entry in second_sent] == [
            "srvtoolu_1",
            "run-1:seg1",
        ]
        assert second_sent[0]["status"] == "success"


# ---------------------------------------------------------------------------
# Tests for streaming client-executed tool calls as UI chat log entries
# ---------------------------------------------------------------------------


def _tool_call_chunk(name, args, call_id, index=0):
    return AIMessageChunk(
        id="run-1",
        content="",
        tool_call_chunks=[{"name": name, "args": args, "id": call_id, "index": index}],
    )


class TestStreamingToolCallUiChatLog:
    """Tests for converting streamed partial tool_calls into PENDING UI entries."""

    def test_partial_tool_call_creates_pending_entry(self, checkpoint_notifier):
        chunk = _tool_call_chunk("read_file", '{"file_path": "foo.py"}', "call_1")

        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        tool_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert len(tool_entries) == 1
        entry = tool_entries[0]
        assert entry["message_id"] == "call_1"
        assert entry["status"] == ToolStatus.PENDING
        assert entry["message_sub_type"] == "read_file"
        assert entry["tool_info"] == {
            "name": "read_file",
            "args": {"file_path": "foo.py"},
        }
        assert entry["content"] == "Using read_file: file_path=foo.py"

    def test_tool_call_with_no_arguments_creates_pending_entry(
        self, checkpoint_notifier
    ):
        chunk = _tool_call_chunk("list_dir", "{}", "call_1")

        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        tool_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert len(tool_entries) == 1
        entry = tool_entries[0]
        assert entry["message_id"] == "call_1"
        assert entry["status"] == ToolStatus.PENDING
        assert entry["tool_info"] == {"name": "list_dir", "args": {}}
        # No trailing ": " when the tool takes no arguments.
        assert entry["content"] == "Using list_dir"

    def test_noop_without_tool_call_streaming_capability(self, checkpoint_notifier):
        client_capabilities.set({"incremental_streaming"})

        chunk = _tool_call_chunk("read_file", '{"file_path": "foo.py"}', "call_1")
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        assert not any(
            entry["message_type"] == MessageTypeEnum.TOOL
            for entry in checkpoint_notifier.ui_chat_log
        )

    def test_tool_call_args_update_in_place_as_they_stream(self, checkpoint_notifier):
        first = _tool_call_chunk("read_file", '{"file_path": "foo', "call_1")
        second = _tool_call_chunk(None, '.py"}', None)

        checkpoint_notifier._append_chunk_to_ui_chat_log(first)
        checkpoint_notifier._append_chunk_to_ui_chat_log(second)

        tool_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        # The same tool call is updated in place, never duplicated.
        assert len(tool_entries) == 1
        entry = tool_entries[0]
        assert entry["message_id"] == "call_1"
        assert entry["status"] == ToolStatus.PENDING
        assert entry["tool_info"]["args"] == {"file_path": "foo.py"}
        assert entry["content"] == "Using read_file: file_path=foo.py"

    def test_tool_call_without_name_or_id_yet_is_skipped(self, checkpoint_notifier):
        # First chunk of a tool call sometimes doesn't include enough information
        # to identify it yet; no entry should be created until it does.
        chunk = AIMessageChunk(
            id="run-1",
            content="",
            tool_call_chunks=[
                {"name": None, "args": "{", "id": None, "index": 0},
            ],
        )

        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        assert not any(
            entry["message_type"] == MessageTypeEnum.TOOL
            for entry in checkpoint_notifier.ui_chat_log
        )

    def test_parallel_tool_calls_get_separate_entries(self, checkpoint_notifier):
        chunk = AIMessageChunk(
            id="run-1",
            content="",
            tool_call_chunks=[
                {
                    "name": "read_file",
                    "args": '{"file_path": "a.py"}',
                    "id": "call_1",
                    "index": 0,
                },
                {
                    "name": "read_file",
                    "args": '{"file_path": "b.py"}',
                    "id": "call_2",
                    "index": 1,
                },
            ],
        )

        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        tool_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert [entry["message_id"] for entry in tool_entries] == [
            "call_1",
            "call_2",
        ]
        assert all(entry["status"] == ToolStatus.PENDING for entry in tool_entries)

    @pytest.mark.asyncio
    async def test_values_event_preserves_pending_tool_entries_not_yet_in_state(
        self, checkpoint_notifier
    ):
        """Regression test for a bug where a "values" event wholesale-replaced ui_chat_log with the authoritative graph
        state, silently erasing any PENDING TOOL entries streamed locally (from tool_call_chunks) that hadn't been
        written back into graph state yet -- which happens for every PENDING entry, since only the tool's eventual
        SUCCESS/FAILURE entry is ever written to graph state, never the PENDING placeholder.

        In the field, this meant a "values" tick firing right after the agent
        node finished generating tool calls (but before the tool node ran)
        would wipe out in-flight PENDING entries for concurrent tool calls,
        so the client would never see a "Building tool..." card for them at
        all -- the tool would jump straight from nothing to its completed
        result once the tool node eventually ran.
        """
        parallel_chunks = AIMessageChunk(
            id="run-1",
            content="",
            tool_call_chunks=[
                {
                    "name": "run_command",
                    "args": '{"command": "date"}',
                    "id": "call_1",
                    "index": 0,
                },
                {
                    "name": "run_command",
                    "args": '{"command": "sleep 4 && date"}',
                    "id": "call_2",
                    "index": 1,
                },
            ],
        )
        checkpoint_notifier._append_chunk_to_ui_chat_log(parallel_chunks)

        pending_ids = {
            entry["message_id"]
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        }
        assert pending_ids == {"call_1", "call_2"}

        # A "values" tick fires (e.g. the agent node completing) with graph
        # state that only reflects the USER/AGENT entries -- neither PENDING
        # tool entry has been written back to graph state yet.
        state = {
            "status": WorkflowStatusEnum.EXECUTION,
            "ui_chat_log": [
                {
                    "content": "",
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "status": None,
                    "correlation_id": None,
                    "tool_info": None,
                    "additional_context": None,
                    "message_id": "run-1",
                }
            ],
            "plan": {},
        }
        await checkpoint_notifier.send_event("values", state, False)

        tool_entries_after = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert {entry["message_id"] for entry in tool_entries_after} == {
            "call_1",
            "call_2",
        }, (
            "PENDING tool entries not yet reflected in graph state were "
            "dropped by the 'values' event"
        )
        assert all(
            entry["status"] == ToolStatus.PENDING for entry in tool_entries_after
        )

    @pytest.mark.asyncio
    async def test_values_event_pending_entry_superseded_once_tool_completes(
        self, checkpoint_notifier
    ):
        """Once the tool node actually runs and its completed entry appears in graph state, the locally-synthesized
        PENDING placeholder for that same tool call id must not linger as a duplicate."""
        chunk = _tool_call_chunk("run_command", '{"command": "date"}', "call_1")
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        assert any(
            entry["message_id"] == "call_1" and entry["status"] == ToolStatus.PENDING
            for entry in checkpoint_notifier.ui_chat_log
        )

        state = {
            "status": WorkflowStatusEnum.EXECUTION,
            "ui_chat_log": [
                {
                    "content": "",
                    "message_type": MessageTypeEnum.AGENT,
                    "message_sub_type": None,
                    "timestamp": "2023-01-01T00:00:00+00:00",
                    "status": None,
                    "correlation_id": None,
                    "tool_info": None,
                    "additional_context": None,
                    "message_id": "run-1",
                },
                {
                    "content": "Run shell command: date Exit code: 0",
                    "message_type": MessageTypeEnum.TOOL,
                    "message_sub_type": "run_command",
                    "timestamp": "2023-01-01T00:00:01+00:00",
                    "status": ToolStatus.SUCCESS,
                    "correlation_id": None,
                    "tool_info": None,
                    "additional_context": None,
                    "message_id": "call_1",
                },
            ],
            "plan": {},
        }
        await checkpoint_notifier.send_event("values", state, False)

        call_1_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_id"] == "call_1"
        ]
        assert len(call_1_entries) == 1
        assert call_1_entries[0]["status"] == ToolStatus.SUCCESS

    def test_agent_text_after_tool_call_entry_updates_correct_entry(
        self, checkpoint_notifier
    ):
        # Reasoning text may continue to stream in after a tool-call entry has
        # been appended, so the AGENT entry must be located by id rather than by
        # assuming it is the last item in the log.
        text_chunk = AIMessageChunk(id="run-1", content="Reading the file")
        tool_chunk = _tool_call_chunk("read_file", '{"file_path": "a.py"}', "call_1")
        more_text_chunk = AIMessageChunk(id="run-1", content=" now")

        checkpoint_notifier._append_chunk_to_ui_chat_log(text_chunk)
        checkpoint_notifier._append_chunk_to_ui_chat_log(tool_chunk)
        checkpoint_notifier._append_chunk_to_ui_chat_log(more_text_chunk)

        agent_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(agent_entries) == 1
        assert agent_entries[0]["content"] == "Reading the file now"

        tool_entries = [
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert len(tool_entries) == 1
        assert tool_entries[0]["status"] == ToolStatus.PENDING

    def test_component_name_stamped_on_pending_tool_entry(self, checkpoint_notifier):
        chunk = _tool_call_chunk("read_file", '{"file_path": "a.py"}', "call_1")

        checkpoint_notifier._append_chunk_to_ui_chat_log(
            chunk, component_name="researcher"
        )

        tool_entry = next(
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        )
        assert tool_entry["component_name"] == "researcher"

    def test_secrets_in_tool_call_args_are_redacted(self, checkpoint_notifier):
        # Built from concatenated fragments (rather than a single literal) so this
        # doesn't read as a real credential -- it just needs to match the
        # GitHub-token pattern detect-secrets scans for.
        fake_token = "gh" + "p_" + "1234567890abcdefghijklmnopqrstuvwxyz"
        args_json = dumps({"command": f'curl -H "Authorization: token {fake_token}"'})
        chunk = _tool_call_chunk("run_command", args_json, "call_1")

        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

        tool_entry = next(
            entry
            for entry in checkpoint_notifier.ui_chat_log
            if entry["message_type"] == MessageTypeEnum.TOOL
        )
        assert fake_token not in tool_entry["content"]
        assert fake_token not in tool_entry["tool_info"]["args"]["command"]
        assert "[REDACTED]" in tool_entry["content"]
        assert "[REDACTED]" in tool_entry["tool_info"]["args"]["command"]

    def test_noop_without_a_latest_ai_message(self, checkpoint_notifier):
        # Guards direct/defensive invocation (e.g. called outside of
        # _append_chunk_to_ui_chat_log, which always sets latest_ai_message
        # first) so it can't blow up on a stale or absent AI message.
        assert checkpoint_notifier.latest_ai_message is None

        checkpoint_notifier._sync_streaming_tool_call_ui_chat_log()

        assert not checkpoint_notifier.ui_chat_log


def _server_tool_use_chunk(
    msg_id="resp_1", tool_id="srvtu_1", name="web_search", index=1
):
    return AIMessageChunk(
        id=msg_id,
        content=[
            {
                "type": "server_tool_use",
                "id": tool_id,
                "name": name,
                "input": {"query": "latest AI research"},
                "index": index,
            }
        ],
    )


def _server_tool_result_chunk(msg_id="resp_1", tool_id="srvtu_1", index=2):
    return AIMessageChunk(
        id=msg_id,
        content=[
            {
                "type": "web_search_tool_result",
                "tool_use_id": tool_id,
                "content": [{"type": "web_search_result", "url": "https://x"}],
                "index": index,
            }
        ],
    )


def _tool_entries(notifier):
    return [
        e for e in notifier.ui_chat_log if e["message_type"] == MessageTypeEnum.TOOL
    ]


def test_server_tool_use_creates_pending_card(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(_server_tool_use_chunk())

    tool_entries = _tool_entries(checkpoint_notifier)
    assert len(tool_entries) == 1
    entry = tool_entries[0]
    assert entry["status"] == ToolStatus.PENDING
    assert "sources" not in entry["tool_info"]
    assert entry["message_sub_type"] == "web_search"
    assert entry["message_id"] == "srvtu_1"
    assert entry["tool_info"]["name"] == "web_search"
    assert entry["tool_info"]["args"] == {"query": "latest AI research"}


def test_server_tool_result_flips_pending_card_to_success(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(_server_tool_use_chunk())
    checkpoint_notifier._append_chunk_to_ui_chat_log(_server_tool_result_chunk())

    tool_entries = _tool_entries(checkpoint_notifier)
    assert len(tool_entries) == 1  # updated in place, not duplicated
    entry = tool_entries[0]
    assert entry["status"] == ToolStatus.SUCCESS
    assert entry["message_id"] == "srvtu_1"
    # Rendered as a string: the CLI and IDE validate tool_response as one and
    # drop the whole chat log otherwise.
    assert entry["tool_info"]["tool_response"] == "https://x"
    assert entry["tool_info"]["sources"] == [{"title": "https://x", "url": "https://x"}]
    assert_client_valid_tool_info(entry["tool_info"])


def _blocked_fetch_chunks():
    use = AIMessageChunk(
        id="resp_1",
        content=[
            {
                "type": "server_tool_use",
                "id": "srvtu_1",
                "name": "web_fetch",
                "input": {"url": "https://docs.example.com/page"},
                "index": 1,
            }
        ],
    )
    result = AIMessageChunk(
        id="resp_1",
        content=[
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srvtu_1",
                "content": {
                    "type": "web_fetch_tool_result_error",
                    "error_code": "url_not_allowed",
                },
                "index": 2,
            }
        ],
    )
    return use, result


@pytest.mark.parametrize(
    ("denied_domains", "expected_response", "expected_ids"),
    [
        # The client appends unseen ids, so the note must come before later text.
        pytest.param(
            ["example.com"],
            BLOCKED_WEBSITE_MESSAGE,
            ["srvtu_1", "resp_1:blocked", "resp_1:seg1"],
            id="on_denylist",
        ),
        pytest.param(
            [], "url_not_allowed", ["srvtu_1", "resp_1:seg1"], id="not_on_denylist"
        ),
    ],
)
def test_streamed_blocked_fetch_gets_its_note_before_the_next_text(
    checkpoint_notifier,
    deny_web_search,
    denied_domains,
    expected_response,
    expected_ids,
):
    deny_web_search(denied_domains)
    chunks = [
        *_blocked_fetch_chunks(),
        AIMessageChunk(
            id="resp_1",
            content=[{"type": "text", "text": "Found it elsewhere.", "index": 3}],
        ),
    ]
    for chunk in chunks:
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    log = checkpoint_notifier.ui_chat_log
    assert [entry["message_id"] for entry in log] == expected_ids
    assert log[0]["tool_info"]["tool_response"] == expected_response


def test_streamed_note_waits_for_text_after_later_tool_calls(
    checkpoint_notifier, deny_web_search
):
    deny_web_search(["example.com"])
    chunks = [
        *_blocked_fetch_chunks(),
        AIMessageChunk(
            id="resp_1",
            content=[
                {
                    "type": "server_tool_use",
                    "id": "srvtu_2",
                    "name": "web_search",
                    "input": {"query": "python 3.13"},
                    "index": 3,
                }
            ],
        ),
        AIMessageChunk(
            id="resp_1",
            content=[{"type": "text", "text": "Found it elsewhere.", "index": 4}],
        ),
    ]
    for chunk in chunks:
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    assert [entry["message_id"] for entry in checkpoint_notifier.ui_chat_log] == [
        "srvtu_1",
        "srvtu_2",
        "resp_1:blocked",
        "resp_1:seg2",
    ]


def test_duplicate_server_tool_use_block_is_idempotent(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(_server_tool_use_chunk())
    checkpoint_notifier._append_chunk_to_ui_chat_log(_server_tool_use_chunk())

    assert len(_tool_entries(checkpoint_notifier)) == 1


def test_server_tool_use_without_id_is_ignored(checkpoint_notifier):
    chunk = AIMessageChunk(
        id="resp_1",
        content=[
            {
                "type": "server_tool_use",
                "name": "web_search",
                "input": {},
                "index": 1,
            }
        ],
    )
    checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)
    checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    assert _tool_entries(checkpoint_notifier) == []


@pytest.mark.parametrize(
    "leading_chunks",
    [
        pytest.param([], id="text_first"),
        # Anthropic often streams an empty opening chunk before any text arrives;
        # the leading AGENT entry must still be created once the text streams in,
        # otherwise the opening line is lost and the log starts at the tool card.
        pytest.param([AIMessageChunk(id="resp_1", content=[])], id="empty_first_chunk"),
    ],
)
def test_text_around_server_tool_splits_into_separate_agent_entries(
    checkpoint_notifier, leading_chunks
):
    chunks = leading_chunks + [
        AIMessageChunk(
            id="resp_1",
            content=[{"type": "text", "text": "Let me search.", "index": 0}],
        ),
        _server_tool_use_chunk(),
        _server_tool_result_chunk(),
        AIMessageChunk(
            id="resp_1",
            content=[{"type": "text", "text": "Based on results.", "index": 3}],
        ),
    ]
    for chunk in chunks:
        checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    log = checkpoint_notifier.ui_chat_log
    assert [e["message_type"] for e in log] == [
        MessageTypeEnum.AGENT,
        MessageTypeEnum.TOOL,
        MessageTypeEnum.AGENT,
    ]
    assert log[0]["message_id"] == "resp_1"
    assert log[0]["content"] == "Let me search."
    assert log[1]["status"] == ToolStatus.SUCCESS
    assert log[1]["message_id"] == "srvtu_1"
    assert log[2]["message_id"] == "resp_1:seg1"
    assert log[2]["content"] == "Based on results."


def test_multiple_server_tools_match_their_results(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        _server_tool_use_chunk(tool_id="srvtu_1", name="web_search", index=0)
    )
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        _server_tool_result_chunk(tool_id="srvtu_1", index=1)
    )
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        _server_tool_use_chunk(tool_id="srvtu_2", name="web_fetch", index=2)
    )
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        _server_tool_result_chunk(tool_id="srvtu_2", index=3)
    )

    tool_entries = _tool_entries(checkpoint_notifier)
    assert len(tool_entries) == 2
    assert {e["message_id"] for e in tool_entries} == {"srvtu_1", "srvtu_2"}
    assert all(e["status"] == ToolStatus.SUCCESS for e in tool_entries)


def test_server_tool_card_gains_args_as_input_streams(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        AIMessageChunk(
            id="resp_1",
            content=[
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_fetch",
                    "input": {},
                    "index": 0,
                }
            ],
        )
    )
    for partial_json in ('{"url": "https:', '//x"}'):
        checkpoint_notifier._append_chunk_to_ui_chat_log(
            AIMessageChunk(
                id="resp_1",
                content=[
                    {
                        "type": "input_json_delta",
                        "partial_json": partial_json,
                        "index": 0,
                    }
                ],
            )
        )

    [card] = _tool_entries(checkpoint_notifier)
    assert card["tool_info"]["args"] == {"url": "https://x"}


def test_client_tool_use_block_creates_no_server_card(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        AIMessageChunk(
            id="resp_1",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "x"},
                    "index": 0,
                }
            ],
        )
    )

    assert _tool_entries(checkpoint_notifier) == []


def test_server_tool_result_without_matching_use_creates_no_card(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(
        _server_tool_result_chunk(tool_id="orphan")
    )

    assert _tool_entries(checkpoint_notifier) == []


def _openai_web_search_chunk(msg_id="resp_1", call_id="ws_1", query="q", index=0):
    return AIMessageChunk(
        id=msg_id,
        content=[
            {
                "type": "web_search_call",
                "id": call_id,
                "status": "completed",
                "action": {"type": "search", "query": query},
                "index": index,
            }
        ],
    )


def test_openai_searching_card_stays_pending_while_streaming(checkpoint_notifier):
    chunk = _openai_web_search_chunk()
    chunk.content[0]["status"] = "searching"

    checkpoint_notifier._append_chunk_to_ui_chat_log(chunk)

    entry = _tool_entries(checkpoint_notifier)[0]
    assert entry["status"] == ToolStatus.PENDING
    assert "tool_response" not in entry["tool_info"]


def test_openai_web_search_card_gains_citations_as_text_streams(checkpoint_notifier):
    checkpoint_notifier._append_chunk_to_ui_chat_log(_openai_web_search_chunk())

    entry = _tool_entries(checkpoint_notifier)[0]
    assert "tool_response" not in entry["tool_info"]

    checkpoint_notifier._append_chunk_to_ui_chat_log(
        AIMessageChunk(
            id="resp_1",
            content=[
                {
                    "type": "text",
                    "text": "Answer.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url": "https://a",
                            "title": "A",
                            "start_index": 0,
                            "end_index": 1,
                        }
                    ],
                    "index": 1,
                }
            ],
        )
    )

    tool_entries = _tool_entries(checkpoint_notifier)
    assert len(tool_entries) == 1
    # Rendered as a string: the CLI and IDE validate tool_response as one and
    # drop the whole chat log otherwise (same as the Anthropic path).
    assert tool_entries[0]["tool_info"]["tool_response"] == "A: https://a"
    assert_client_valid_tool_info(tool_entries[0]["tool_info"])
    assert checkpoint_notifier.ui_chat_log[-1]["content"] == "Answer."


def _values_state(status=WorkflowStatusEnum.INPUT_REQUIRED.value, interrupted=False):
    state = {
        "status": status,
        "ui_chat_log": [],
        "plan": {"steps": []},
    }
    if interrupted:
        state["__interrupt__"] = (Mock(),)
    return state


@pytest.mark.parametrize(
    ("status", "allow_defer", "interrupted", "expect_deferred"),
    [
        (WorkflowStatusEnum.INPUT_REQUIRED.value, True, False, True),
        (WorkflowStatusEnum.INPUT_REQUIRED, True, False, True),
        (WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED.value, True, False, True),
        (WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED, True, False, True),
        (WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED.value, True, False, True),
        (WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED, True, False, True),
        (WorkflowStatusEnum.INPUT_REQUIRED.value, True, True, False),
        (WorkflowStatusEnum.INPUT_REQUIRED.value, False, False, False),
        (WorkflowStatusEnum.EXECUTION, True, False, False),
    ],
    ids=[
        "pause_str_status",
        "pause_enum_status",
        "tool_call_approval_str_status",
        "tool_call_approval_enum_status",
        "plan_approval_str_status",
        "plan_approval_enum_status",
        "interrupt_event",
        "no_allow_defer",
        "running",
    ],
)
@pytest.mark.asyncio
async def test_which_events_are_withheld(
    checkpoint_notifier, outbox, status, allow_defer, interrupted, expect_deferred
):
    await checkpoint_notifier.send_event(
        "values",
        _values_state(status, interrupted=interrupted),
        False,
        allow_defer=allow_defer,
    )

    assert checkpoint_notifier.status == status
    assert outbox.put_action.call_count == (0 if expect_deferred else 1)

    await checkpoint_notifier.flush_deferred_checkpoint()
    assert outbox.put_action.call_count == 1


@pytest.mark.asyncio
async def test_pause_then_interrupt_notifies_the_client_once(
    checkpoint_notifier, outbox
):
    """A request node followed by a fetch node's interrupt() is one notification."""
    await checkpoint_notifier.send_event(
        "values", _values_state(), False, allow_defer=True
    )
    outbox.put_action.assert_not_called()

    await checkpoint_notifier.send_event(
        "values", _values_state(interrupted=True), False, allow_defer=True
    )
    await checkpoint_notifier.flush_deferred_checkpoint()

    assert outbox.put_action.call_count == 1


async def _next_values_event(notifier):
    await notifier.send_event(
        "values", _values_state(WorkflowStatusEnum.EXECUTION), False, allow_defer=True
    )


async def _out_of_band_event(notifier):
    await notifier.send_event("values", _values_state(), False)


async def _streamed_chunk(notifier):
    await notifier.send_event(
        "messages",
        (AIMessageChunk(content="hello", id="chunk-1"), {"langgraph_node": "agent"}),
        True,
    )


@pytest.mark.parametrize(
    "trigger",
    [_next_values_event, _out_of_band_event, _streamed_chunk],
    ids=["next_values_event", "out_of_band_event", "streamed_chunk"],
)
@pytest.mark.asyncio
async def test_any_enqueue_releases_the_deferred_checkpoint(
    checkpoint_notifier, outbox, trigger
):
    """Outbox payloads already include the deferred state, so don't send it again."""
    await checkpoint_notifier.send_event(
        "values", _values_state(), False, allow_defer=True
    )
    outbox.put_action.assert_not_called()

    await trigger(checkpoint_notifier)

    assert outbox.put_action.call_count == 1

    await checkpoint_notifier.flush_deferred_checkpoint()

    assert outbox.put_action.call_count == 1


@pytest.mark.asyncio
async def test_a_checkpoint_queued_before_the_pause_does_not_announce_it(
    checkpoint_notifier, outbox
):
    """Payloads are composed when the send loop drains them, which can be after the pause."""
    await checkpoint_notifier.send_event(
        "values", _values_state(WorkflowStatusEnum.EXECUTION), False, allow_defer=True
    )
    assert outbox.put_action.call_count == 1

    await checkpoint_notifier.send_event(
        "values", _values_state(), False, allow_defer=True
    )

    # The queued checkpoint predates the pause, so it must not carry it.
    assert checkpoint_notifier.most_recent_new_checkpoint().status == "RUNNING"

    await checkpoint_notifier.flush_deferred_checkpoint()

    assert outbox.put_action.call_count == 2
    assert checkpoint_notifier.most_recent_new_checkpoint().status == "INPUT_REQUIRED"


@pytest.mark.asyncio
async def test_flush_sends_a_pause_that_nothing_superseded(checkpoint_notifier, outbox):
    """Agentic chat and legacy tool approval end the graph on a pause status, with no interrupt event behind it."""
    await checkpoint_notifier.send_event(
        "values", _values_state(), False, allow_defer=True
    )
    outbox.put_action.assert_not_called()

    await checkpoint_notifier.flush_deferred_checkpoint()

    assert outbox.put_action.call_count == 1
    assert checkpoint_notifier.most_recent_checkpoint_number() == 1
    assert checkpoint_notifier.most_recent_new_checkpoint().status == "INPUT_REQUIRED"


@pytest.mark.parametrize(
    "extra_capabilities,expected_status",
    [
        ({"idle_status"}, "IDLE"),
        (set(), "INPUT_REQUIRED"),
        ({"idle_status_event"}, "INPUT_REQUIRED"),
    ],
    ids=["client_renders_idle", "older_client", "server_capability_only"],
)
@pytest.mark.asyncio
async def test_idle_is_sent_only_to_a_client_that_renders_it(
    checkpoint_notifier, outbox, extra_capabilities, expected_status
):
    """The chat engine's boundary is not a pre-interrupt pause, so it is sent at once, projected per client."""
    client_capabilities.set(client_capabilities.get() | extra_capabilities)

    await checkpoint_notifier.send_event(
        "values", _values_state(WorkflowStatusEnum.IDLE.value), False, allow_defer=True
    )

    assert outbox.put_action.call_count == 1
    assert checkpoint_notifier.most_recent_new_checkpoint().status == expected_status


@pytest.mark.parametrize("let_trailing_task_start", [False, True])
@pytest.mark.asyncio
async def test_pause_cancels_a_trailing_task_scheduled_before_it(
    checkpoint_notifier, outbox, let_trailing_task_start
):
    """A trailing task predates the pause, so it must not enqueue it and release the deferral."""
    message = AIMessageChunk(id="msg-1", content="token")

    with patch(
        "duo_workflow_service.checkpointer.notifier.CHECKPOINT_THROTTLE_SECONDS", 0.05
    ):
        # The first chunk opens the throttle window; only the second lands inside
        # it and so schedules a trailing task.
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        await checkpoint_notifier.send_event("messages", (message, {}), True)
        trailing_task = checkpoint_notifier._throttle.trailing_task
        assert trailing_task is not None
        assert outbox.put_action.call_count == 1

        if let_trailing_task_start:
            await asyncio.sleep(0)
            assert not trailing_task.done()

        await checkpoint_notifier.send_event(
            "values", _values_state(), False, allow_defer=True
        )
        # Done without having enqueued: it was cancelled, so it can no longer fire.
        assert trailing_task.done()
        assert outbox.put_action.call_count == 1
        assert checkpoint_notifier._checkpoint_deferred

    await checkpoint_notifier.flush_deferred_checkpoint()

    assert outbox.put_action.call_count == 2
    assert checkpoint_notifier.most_recent_new_checkpoint().status == "INPUT_REQUIRED"


# ---------------------------------------------------------------------------
# ui_chat_log wire bounding tests (via most_recent_new_checkpoint)
# ---------------------------------------------------------------------------


def _make_ui_entry(message_id: str, content: str) -> dict:
    return {
        "message_id": message_id,
        "message_type": MessageTypeEnum.AGENT,
        "timestamp": "2024-01-01T00:00:00+00:00",
        "content": content,
        "status": None,
        "correlation_id": None,
        "message_sub_type": None,
        "tool_info": None,
        "additional_context": None,
        "component_name": None,
    }


def _wire_ui_chat_log(checkpoint) -> list:
    """Extract the ui_chat_log."""
    return loads(checkpoint.checkpoint)["channel_values"]["ui_chat_log"]


def _legacy_client_notifier(outbox, entries) -> UserInterface:
    """A mid-execution notifier for a client without incremental_streaming."""
    client_capabilities.set(set())
    notifier = UserInterface(outbox=outbox, goal="test_goal")
    notifier.status = WorkflowStatusEnum.EXECUTION
    notifier.ui_chat_log = list(entries)
    notifier.steps = []
    return notifier


@pytest.mark.parametrize(
    "entries",
    [
        pytest.param([], id="empty_log"),
        pytest.param(
            [_make_ui_entry(f"msg-{i}", "hello") for i in range(3)],
            id="under_budget_log",
        ),
    ],
)
def test_checkpoint_under_budget_ui_chat_log_is_sent_in_full(outbox, entries):
    """Empty or under-budget logs go out complete, with no omission marker."""
    notifier = _legacy_client_notifier(outbox, entries)

    wire_log = _wire_ui_chat_log(notifier.most_recent_new_checkpoint())

    assert [e["message_id"] for e in wire_log] == [e["message_id"] for e in entries]


def test_checkpoint_over_budget_ui_chat_log_does_not_mutate_source(outbox):
    """self.ui_chat_log must remain complete after composing an over-budget checkpoint (legacy path)."""
    client_capabilities.set(set())
    notifier = UserInterface(outbox=outbox, goal="test_goal")
    large_content = "y" * (UI_CHAT_LOG_WIRE_BUDGET // 2 + 100_000)
    entries = [_make_ui_entry(f"msg-{i}", large_content) for i in range(4)]
    notifier.status = WorkflowStatusEnum.EXECUTION
    notifier.ui_chat_log = list(entries)
    notifier.steps = []

    notifier.most_recent_new_checkpoint()

    assert notifier.ui_chat_log == entries


def test_checkpoint_over_budget_ui_chat_log_keeps_newest_tail_with_marker(outbox):
    """Over-budget log: newest tail kept, marker prepended, checkpoint fits the transport limit."""
    # Each entry is ~1.8 MiB so two entries together exceed UI_CHAT_LOG_WIRE_BUDGET.
    large_content = "x" * (UI_CHAT_LOG_WIRE_BUDGET // 2 + 100_000)
    entries = [_make_ui_entry(f"msg-{i}", large_content) for i in range(4)]
    notifier = _legacy_client_notifier(outbox, entries)

    checkpoint = notifier.most_recent_new_checkpoint()
    wire_log = _wire_ui_chat_log(checkpoint)

    assert wire_log[0]["message_id"] == _OMISSION_MARKER_ID
    assert "earlier messages are not shown" in wire_log[0]["content"]
    # Newest entry must be present.
    assert wire_log[-1]["message_id"] == "msg-3"
    # The whole serialized checkpoint must fit the transport limit.
    assert len(checkpoint.checkpoint.encode("utf-8")) <= MAX_MESSAGE_SIZE
    # Dropped count in marker must be correct.
    kept_count = len(wire_log) - 1  # exclude marker
    assert f"_{len(entries) - kept_count} earlier messages" in wire_log[0]["content"]


@pytest.mark.parametrize(
    "last_sent_id,expect_bounded",
    [
        pytest.param(None, True, id="first_send_full_log_bounded"),
        pytest.param("msg-3", False, id="steady_state_small_delta_unchanged"),
    ],
)
def test_checkpoint_ui_chat_log_bounding_incremental_client(
    outbox,
    last_sent_id,
    expect_bounded,
    gl_version_18_7,  # pylint: disable=unused-argument
):
    """Incremental client: first-send/resume bounded with marker; steady-state small deltas unchanged."""
    client_capabilities.set({"incremental_streaming"})
    notifier = UserInterface(outbox=outbox, goal="test_goal")

    large_content = "z" * (UI_CHAT_LOG_WIRE_BUDGET // 2 + 100_000)
    # Build a log large enough that the full log exceeds the budget.
    entries = [_make_ui_entry(f"msg-{i}", large_content) for i in range(4)]
    notifier.ui_chat_log = list(entries)
    notifier.steps = []
    notifier.status = WorkflowStatusEnum.EXECUTION

    if last_sent_id is not None:
        # Simulate steady-state: cursor already past the large entries.
        notifier.last_sent_ui_message_id = last_sent_id
        # Add a small new entry after the cursor.
        small_entry = _make_ui_entry("msg-new", "small delta")
        notifier.ui_chat_log.append(small_entry)

    wire_log = _wire_ui_chat_log(notifier.most_recent_new_checkpoint())

    if expect_bounded:
        assert wire_log[0]["message_id"] == _OMISSION_MARKER_ID
    else:
        assert not any(e["message_id"] == _OMISSION_MARKER_ID for e in wire_log)


_METADATA_ONLY_SECRET = "SECRET-MODEL-TEXT"

_METADATA_ONLY_KEPT_ENTRY_FIELDS = {
    "message_id": "msg-1",
    "message_type": "tool",
    "message_sub_type": "read_file",
    "status": "success",
    "timestamp": "2026-10-06T00:00:00+00:00",
    "correlation_id": "corr-1",
    "component_name": "triage",
}


class TestLiveStream:
    """A metadata-only flow streams checkpoints without model text."""

    def test_checkpoint_carries_no_text(self):
        notifier = UserInterface(
            outbox=Mock(), goal=_METADATA_ONLY_SECRET, metadata_only=True
        )
        notifier.status = WorkflowStatusEnum.EXECUTION
        notifier.ui_chat_log = [
            {
                **_METADATA_ONLY_KEPT_ENTRY_FIELDS,
                "content": _METADATA_ONLY_SECRET,
                "tool_info": {
                    "name": "read_file",
                    "args": {"file_path": _METADATA_ONLY_SECRET},
                    "tool_response": _METADATA_ONLY_SECRET,
                },
                "additional_context": [{"content": _METADATA_ONLY_SECRET}],
                "subsession_id": _METADATA_ONLY_SECRET,
            }
        ]
        notifier.steps = [
            {"id": "1", "description": _METADATA_ONLY_SECRET, "status": "In Progress"}
        ]

        checkpoint = notifier.most_recent_new_checkpoint()

        assert checkpoint.goal == ""
        assert loads(checkpoint.checkpoint)["channel_values"] == {
            "ui_chat_log": [
                {
                    **_METADATA_ONLY_KEPT_ENTRY_FIELDS,
                    "content": "",
                    "additional_context": None,
                    "tool_info": {"name": "read_file", "args": {}},
                }
            ],
            "plan": {"steps": [{"id": "1", "status": "In Progress"}]},
        }
