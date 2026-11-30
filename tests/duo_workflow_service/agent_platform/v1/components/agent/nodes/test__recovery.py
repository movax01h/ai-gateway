from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    INTERRUPTED_CALL_SKIPPED_UI_MESSAGE,
    InterruptedCallSettler,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    agent_tools_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.state import FlowStateKeys, RuntimeIOKey
from duo_workflow_service.agent_platform.v1.state.base import IOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities import MessageTypeEnum, ToolStatus

# Keys the test picks itself, to show the settler reads the ones it is given and none of its own.
_HISTORY = IOKey(target="conversation_history", subkeys=["agent"], optional=True)
_SESSION = IOKey(target="context", subkeys=["agent", "session"], optional=True)
_TRANSCRIPT = IOKey(target="context", subkeys=["agent", "transcript"], optional=True)


@pytest.fixture(name="ui_history")
def ui_history_fixture():
    # The real writer, so a test reads the entry the transcript would hold. It is the node's, not the settler's.
    return UIHistory(
        events=[UILogEventsAgent.ON_TOOL_EXECUTION_FAILED],
        writer_class=agent_tools_ui_log_writer_class(component_name="agent"),
    )


@pytest.fixture(name="settler")
def settler_fixture():
    tool = Mock(spec=BaseTool)
    tool.name = "create_issue_note"
    return InterruptedCallSettler(
        toolset={tool.name: tool},
        conversation_history_key=RuntimeIOKey(
            alias="history", factory=lambda _: _HISTORY
        ),
        session_id_key=_SESSION,
        ui_chat_log_key=_TRANSCRIPT,
    )


def _calls(*ids: str, name: str = "create_issue_note") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": id, "name": name, "args": {"body": "foo"}} for id in ids],
    )


def _state(*history, transcript=(), session=None):
    return {
        FlowStateKeys.CONVERSATION_HISTORY: {"agent": list(history)},
        FlowStateKeys.CONTEXT: {
            "agent": {"session": session, "transcript": list(transcript)}
        },
    }


def _settle(settler, ui_history, *history, **kwargs):
    settler.settle(_state(*history, **kwargs), ui_history)
    return ui_history.pop_state_updates()[FlowStateKeys.UI_CHAT_LOG]


def test_each_open_call_gets_a_failure_under_its_own_id(settler, ui_history):
    entries = _settle(
        settler, ui_history, HumanMessage(content="hi"), _calls("a", "b"), session=3
    )

    assert [entry["message_id"] for entry in entries] == ["a", "b"]
    for entry in entries:
        assert entry["message_type"] == MessageTypeEnum.TOOL
        assert entry["status"] == ToolStatus.FAILURE
        assert entry["content"] == INTERRUPTED_CALL_SKIPPED_UI_MESSAGE.format(
            tool_name="create_issue_note"
        )
        assert entry["tool_info"]["args"] == {"body": "foo"}
        assert entry["component_name"] == "agent"
        assert entry["subsession_id"] == "3"


def test_it_names_the_calls_it_looked_at(settler):
    assert [call["id"] for call in settler.open_calls(_state(_calls("a", "b")))] == [
        "a",
        "b",
    ]


@pytest.mark.parametrize(
    "history",
    [
        pytest.param([], id="empty-history"),
        pytest.param([AIMessage(content="an answer")], id="no-tool-calls"),
        pytest.param([HumanMessage(content="hi")], id="not-an-agent-message"),
        pytest.param([_calls("a", name="a_tool_the_agent_lacks")], id="unknown-tool"),
    ],
)
def test_nothing_is_logged_when_no_known_call_is_open(settler, ui_history, history):
    assert _settle(settler, ui_history, *history) == []


def test_a_call_whose_card_was_settled_already_is_left_alone(settler, ui_history):
    # The node the turn passed through before this one settled call "a", so a second entry would be a duplicate.
    settled = [{"message_type": MessageTypeEnum.TOOL, "message_id": "a"}]

    entries = _settle(settler, ui_history, _calls("a", "b"), transcript=settled)

    assert [entry["message_id"] for entry in entries] == ["b"]


def test_an_entry_of_another_kind_with_the_same_id_does_not_count_as_settled(
    settler, ui_history
):
    # Only a tool card replaces the pending one, so an agent entry that happens to share the id settles nothing.
    other = [{"message_type": MessageTypeEnum.AGENT, "message_id": "a"}]

    entries = _settle(settler, ui_history, _calls("a"), transcript=other)

    assert [entry["message_id"] for entry in entries] == ["a"]


def test_the_transcript_is_read_through_the_key_it_was_given(settler, ui_history):
    # "ui_chat_log" holds the settled card, but the settler was told the transcript is elsewhere, so it isn't seen.
    state = {
        **_state(_calls("a")),
        FlowStateKeys.UI_CHAT_LOG: [
            {"message_type": MessageTypeEnum.TOOL, "message_id": "a"}
        ],
    }

    settler.settle(state, ui_history)
    entries = ui_history.pop_state_updates()[FlowStateKeys.UI_CHAT_LOG]

    assert [entry["message_id"] for entry in entries] == ["a"]


def test_the_entries_follow_what_the_node_queued_before_settling(settler, ui_history):
    # The settler queues into the node's own history, so the order is the order the node calls things in.
    tool = Mock(spec=BaseTool)
    tool.name = "create_issue_note"
    ui_history.log.error(
        tool=tool,
        tool_call_args={},
        message="queued by the node first",
        event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
        message_id="first",
    )

    settler.settle(_state(_calls("a")), ui_history)

    entries = ui_history.pop_state_updates()[FlowStateKeys.UI_CHAT_LOG]
    assert [entry["message_id"] for entry in entries] == ["first", "a"]
