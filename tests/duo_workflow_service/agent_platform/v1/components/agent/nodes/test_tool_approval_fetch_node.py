"""Test suite for v1 ToolApprovalFetchNode class."""

from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph

from duo_workflow_service.agent_platform.core.inbox import (
    Address,
    Answer,
    Claimant,
    InvalidInput,
    Question,
    Reply,
    RunInbox,
    answers_to,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node import (
    ToolApprovalFetchNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_request_node import (
    approval_skip_sources_key_for,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.v1.state import FlowState, FlowStateKeys
from duo_workflow_service.agent_platform.v1.state.base import (
    FlowEvent,
    FlowEventType,
    IOKey,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.ui_log import (
    UIHistory,
    default_ui_log_writer_class,
)
from duo_workflow_service.entities import (
    MessageTypeEnum,
    ToolStatus,
    WorkflowStatusEnum,
)
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.policies.tool_call_policy import ToolCallVerdict
from duo_workflow_service.tools.toolset import Toolset
from lib.context.approval_sources import (
    approval_sources,
    get_approval_policy_ref,
    get_approval_source,
    init_approval_sources,
    record_approval_source,
)
from lib.internal_events import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum

_FEEDBACK_EVENTS = [UILogEventsAgent.ON_TOOL_APPROVAL_FEEDBACK]


@pytest.fixture(name="conversation_history_key")
def conversation_history_key_fixture(component_name):
    """Fixture for conversation history key."""
    return IOKey(target="conversation_history", subkeys=[component_name])


@pytest.fixture(name="status_key")
def status_key_fixture():
    """Fixture for status key."""
    return IOKey(target="status")


@pytest.fixture(name="ui_history")
def ui_history_fixture(component_name):
    """Build a real history: the writer stamps the fields under test, so a mock would be vacuous."""
    return UIHistory(
        events=_FEEDBACK_EVENTS,
        writer_class=default_ui_log_writer_class(
            events_class=UILogEventsAgent,
            ui_role_as="user",
            component_name=component_name,
            success_status=None,
        ),
    )


@pytest.fixture(name="rejection_ui_history")
def rejection_ui_history_fixture(component_name):
    """Build a real history, for the same reason as ``ui_history``."""
    return UIHistory(
        events=[UILogEventsAgent.ON_TOOL_EXECUTION_FAILED],
        writer_class=default_ui_log_writer_class(
            events_class=UILogEventsAgent,
            ui_role_as="tool",
            component_name=component_name,
        ),
    )


@pytest.fixture(name="session_id_key")
def session_id_key_fixture():
    """Fixture for a subsession-scoped session ID key, as a supervisor would pass."""
    return IOKey(
        target="context",
        subkeys=["supervisor", "active_subsession"],
        optional=True,
    )


@pytest.fixture(name="make_node")
def make_node_fixture(
    conversation_history_key, status_key, ui_history, rejection_ui_history
):
    """Build a node, overriding only what a test cares about."""

    def _make(**kwargs):
        kwargs.setdefault("ui_history", ui_history)
        kwargs.setdefault("rejection_ui_history", rejection_ui_history)
        return ToolApprovalFetchNode(
            name="test_agent#tool_approval_fetch",
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            status_key=RuntimeIOKey(alias="status", factory=lambda _: status_key),
            approval_decision_key=RuntimeIOKey(
                alias="tool_approval_decision",
                factory=lambda _: IOKey(
                    target="context", subkeys=["test_agent", "tool_approval_decision"]
                ),
            ),
            **kwargs,
        )

    return _make


@pytest.fixture(name="tool_approval_fetch_node")
def tool_approval_fetch_node_fixture(make_node):
    """Fixture for ToolApprovalFetchNode instance."""
    return make_node()


@pytest.fixture(name="mock_ai_message_with_tool_calls")
def mock_ai_message_with_tool_calls_fixture():
    """Fixture for AIMessage with tool calls."""
    mock_message = Mock(spec=AIMessage)
    mock_message.tool_calls = [
        {"id": "call_123", "name": "test_tool", "args": {"param": "value"}},
        {"id": "call_456", "name": "another_tool", "args": {"foo": "bar"}},
    ]
    return mock_message


class TestToolApprovalFetchNodeApprove:
    """Test suite for APPROVE event handling."""

    @pytest.mark.asyncio
    async def test_approve_returns_status_update_only(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
    ):
        """Test that APPROVE event returns only status update, no history changes."""
        # Setup state with conversation history
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        # Mock the interrupt to return APPROVE event
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.APPROVE)

            result = await tool_approval_fetch_node.run(state)

            # Should return status update to EXECUTION
            assert "status" in result
            assert result["status"] == WorkflowStatusEnum.EXECUTION.value

            # Should NOT include conversation history updates
            assert "conversation_history" not in result

    @pytest.mark.asyncio
    async def test_approve_records_source_for_each_tool_call(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
    ):
        """On APPROVE, each pending tool call is attributed (user_explicit by default) so its ToolInvokedEvent carries
        the authorizing source."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE,
                approval_source="user_explicit",
                policy_ref={"origin": "policy"},
            )

            init_approval_sources()
            try:
                await tool_approval_fetch_node.run(state)
                assert get_approval_source("call_123") == "user_explicit"
                assert get_approval_source("call_456") == "user_explicit"
                assert get_approval_policy_ref("call_123") == {"origin": "policy"}
            finally:
                approval_sources.set(None)

    @pytest.mark.asyncio
    async def test_approve_records_nothing_without_pending_ai_message(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
    ):
        """On APPROVE with no approval_requests_key configured and no pending AIMessage in history (e.g. an empty
        conversation), there are no tool-call ids to attribute: recording is a no-op rather than raising."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: []}

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE,
                approval_source="user_explicit",
            )

            init_approval_sources()
            try:
                result = await tool_approval_fetch_node.run(state)
                assert result["status"] == WorkflowStatusEnum.EXECUTION.value
                assert get_approval_source("call_123") is None
            finally:
                approval_sources.set(None)


class TestToolApprovalFetchNodeReject:
    """Test suite for REJECT event handling."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("conversation_history_key")
    async def test_reject_adds_rejection_tool_messages(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
    ):
        """Test that REJECT event adds rejection ToolMessages to conversation history."""
        # Setup state with conversation history
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        # Mock the interrupt to return REJECT event
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.REJECT)

            result = await tool_approval_fetch_node.run(state)

            # Should include conversation history with rejection messages
            assert "conversation_history" in result
            assert component_name in result["conversation_history"]

            new_messages = result["conversation_history"][component_name]
            # Should have original message + 2 rejection ToolMessages (one per tool call)
            assert len(new_messages) == 3
            assert isinstance(new_messages[0], AIMessage)
            assert isinstance(new_messages[1], ToolMessage)
            assert isinstance(new_messages[2], ToolMessage)

            # Verify rejection message content
            assert new_messages[1].tool_call_id == "call_123"
            assert "rejected by user" in new_messages[1].content

            # Should also update status to EXECUTION
            assert "status" in result
            assert result["status"] == WorkflowStatusEnum.EXECUTION.value

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event",
        [
            FlowEvent(event_type=FlowEventType.REJECT),
            FlowEvent(event_type=FlowEventType.MODIFY, message="I meant 5 seconds"),
            FlowEvent(event_type=FlowEventType.RESPONSE, message="I meant 5 seconds"),
        ],
        ids=["reject", "reject_with_feedback", "a_message_instead_of_a_decision"],
    )
    async def test_a_rejected_call_gets_an_outcome_in_the_chat_log(
        self,
        make_node,
        session_id_key,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
        event,
    ):
        """Each rejected call is recorded as a failed tool entry under the call's id.

        The request entry carries the same id, so a client settles the call with this entry, as it does with the result
        of an approved call. Without it a client offers the rejected call again with the next approval.
        """
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [mock_ai_message_with_tool_calls]
            },
            "context": {
                **base_flow_state.get("context", {}),
                "supervisor": {"active_subsession": 2},
            },
        }

        with patch(_INTERRUPT, return_value=event):
            result = await make_node(session_id_key=session_id_key).run(state)

        first, second = [
            entry
            for entry in result["ui_chat_log"]
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert first == {
            "component_name": component_name,
            "subsession_id": "2",
            "message_type": MessageTypeEnum.TOOL,
            "content": "test_tool was rejected by the user",
            "status": ToolStatus.FAILURE,
            "message_id": "call_123",
            # No tool response: the rejection ToolMessage is worded for the model, not for the card.
            "tool_info": {"name": "test_tool", "args": {"param": "value"}},
            "additional_context": None,
            "message_sub_type": "test_tool",
            "correlation_id": None,
            "timestamp": first["timestamp"],
        }
        assert second["message_id"] == "call_456"
        assert second["content"] == "another_tool was rejected by the user"
        assert second["status"] == ToolStatus.FAILURE

    @pytest.mark.asyncio
    async def test_reject_with_no_tool_calls_raises_error(
        self, tool_approval_fetch_node, base_flow_state, component_name
    ):
        """Test that REJECT event with no tool calls raises RuntimeError."""
        # Setup state with conversation history without tool calls
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = []

        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: [mock_message]}

        # Mock the interrupt to return REJECT event
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.REJECT)

            with pytest.raises(RuntimeError, match="No tool calls found to reject"):
                await tool_approval_fetch_node.run(state)


class TestToolApprovalFetchNodeModify:
    """Test suite for MODIFY event handling."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("conversation_history_key")
    @pytest.mark.parametrize(
        "event_type",
        [FlowEventType.MODIFY, FlowEventType.RESPONSE],
        ids=["modify", "a_message_instead_of_a_decision"],
    )
    async def test_modify_adds_rejection_messages_and_user_feedback(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
        event_type,
    ):
        """MODIFY, and a message sent instead of a decision, reject the calls and add the user's feedback."""
        # Setup state with conversation history
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        user_feedback = "Please use a different approach"

        # Mock the interrupt to return MODIFY event with message
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=event_type, message=user_feedback
            )

            result = await tool_approval_fetch_node.run(state)

            # The router sends a MODIFY back to the agent with the feedback
            assert (
                result["context"]["test_agent"]["tool_approval_decision"]
                == FlowEventType.MODIFY
            )

            # Should include conversation history with rejection messages + user feedback
            assert "conversation_history" in result
            assert component_name in result["conversation_history"]

            new_messages = result["conversation_history"][component_name]
            # Should have original message + 2 rejection ToolMessages + 1 HumanMessage
            assert len(new_messages) == 4
            assert isinstance(new_messages[0], AIMessage)
            assert isinstance(new_messages[1], ToolMessage)
            assert isinstance(new_messages[2], ToolMessage)
            assert isinstance(new_messages[3], HumanMessage)

            # Verify rejection messages
            assert new_messages[1].tool_call_id == "call_123"
            assert "rejected by user" in new_messages[1].content
            assert new_messages[2].tool_call_id == "call_456"
            assert "rejected by user" in new_messages[2].content

            # Verify user feedback message
            assert new_messages[3].content == user_feedback

            # Should also update status to EXECUTION
            assert "status" in result
            assert result["status"] == WorkflowStatusEnum.EXECUTION.value

            # This node owns the UI chat log entry for the user's feedback, and
            # emits exactly one so the message is not duplicated in the session
            # view (the flow base only translates the payload into the event).
            # The shape is asserted field-for-field because it is the
            # client-facing contract, and because the entry must stay
            # attributed: an untagged user bubble can land outside the
            # subsession it belongs to.
            # The rejected calls' outcomes come first, so the feedback follows the calls it answers.
            *rejections, entry = result["ui_chat_log"]
            assert [rejection["message_id"] for rejection in rejections] == [
                "call_123",
                "call_456",
            ]
            assert entry == {
                "component_name": component_name,
                "subsession_id": None,
                "message_type": MessageTypeEnum.USER,
                "content": user_feedback,
                # Left unset, matching HumanInputComponent's user bubble: the
                # same kind of entry carries the same status on both paths.
                "status": None,
                "message_id": entry["message_id"],
                "tool_info": None,
                # The fragile one: the writer defaults it to `[]` when the
                # kwarg is omitted, so the node must pass `None`.
                "additional_context": None,
                "message_sub_type": None,
                "correlation_id": None,
                "timestamp": entry["timestamp"],
            }
            assert entry["message_id"].startswith("user-")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("active_subsession", "expected_subsession_id"),
        [
            # A supervisor writes the subsession as an int; nodes stringify it.
            (2, "2"),
            # 0 is a real subsession ID, not an absent one.
            (0, "0"),
            (None, None),
        ],
    )
    async def test_modify_attributes_feedback_to_active_subsession(
        self,
        make_node,
        session_id_key,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
        active_subsession,
        expected_subsession_id,
    ):
        """Under a supervisor, the feedback carries the subsession that raised the approval."""
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [mock_ai_message_with_tool_calls]
            },
            "context": {
                **base_flow_state.get("context", {}),
                "supervisor": {"active_subsession": active_subsession},
            },
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.MODIFY, message="use a different approach"
            )

            result = await make_node(session_id_key=session_id_key).run(state)

        *_, entry = result["ui_chat_log"]
        assert entry["subsession_id"] == expected_subsession_id
        assert entry["component_name"] == component_name

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event",
        [
            FlowEvent(event_type=FlowEventType.MODIFY),
            FlowEvent(event_type=FlowEventType.MODIFY, message=""),
            FlowEvent(event_type=FlowEventType.RESPONSE),
            FlowEvent(event_type=FlowEventType.RESPONSE, message=""),
        ],
        ids=[
            "modify_no_message",
            "modify_empty_message",
            "response_no_message",
            "response_empty_message",
        ],
    )
    async def test_feedback_without_a_message_is_an_invalid_request(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
        event,
    ):
        """An empty answer, such as a reconnect's, leaves the approval pending instead of failing the session."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt",
            return_value=event,
        ):
            with pytest.raises(
                InvalidRequestException,
                match=f"{event['event_type'].value.upper()} event must include a non-empty message. "
                "The workflow remains paused",
            ):
                await tool_approval_fetch_node.run(state)

    @pytest.mark.asyncio
    async def test_modify_with_no_tool_calls_raises_error(
        self, tool_approval_fetch_node, base_flow_state, component_name
    ):
        """Test that MODIFY event with no tool calls raises RuntimeError."""
        # Setup state with conversation history without tool calls
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = []

        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: [mock_message]}

        # Mock the interrupt to return MODIFY event with message
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.MODIFY, message="Try something else"
            )

            with pytest.raises(RuntimeError, match="No tool calls found to reject"):
                await tool_approval_fetch_node.run(state)


class TestToolApprovalFetchNodeUnknownEvent:
    """Test suite for unknown event type handling."""

    @pytest.mark.asyncio
    async def test_unknown_event_type_raises_error(
        self,
        tool_approval_fetch_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_tool_calls,
    ):
        """Test that unknown event type raises ValueError."""
        # Setup state with conversation history
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }

        # Mock the interrupt to return unknown event type
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = {"event_type": "unknown_type"}

            with pytest.raises(
                ValueError,
                match="Unexpected event type for tool approval: unknown_type. Expected APPROVE, REJECT, MODIFY, or RESPONSE.",
            ):
                await tool_approval_fetch_node.run(state)


class TestToolApprovalFetchNodeTracking:
    """Test suite for approval-resolution internal event tracking."""

    @pytest.fixture(name="tracking_fetch_node")
    def tracking_fetch_node_fixture(
        self,
        make_node,
        approval_requests_key,
        flow_id,
        flow_type,
        mock_internal_event_client,
    ):
        """Fixture for ToolApprovalFetchNode with a real tracker and mock event client."""
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        return make_node(tracker=tracker, approval_requests_key=approval_requests_key)

    @pytest.fixture(name="state_with_tool_calls")
    def state_with_tool_calls_fixture(
        self, base_flow_state, component_name, mock_ai_message_with_tool_calls
    ):
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_with_tool_calls]
        }
        # Both tool calls were persisted by the request node as needing approval
        state[FlowStateKeys.CONTEXT] = {
            **state.get(FlowStateKeys.CONTEXT, {}),
            component_name: {
                "tool_approval_requests": [
                    {"id": "call_123", "name": "test_tool"},
                    {"id": "call_456", "name": "another_tool"},
                ]
            },
        }
        return state

    def _expected_properties(self, flow_type, flow_id, tool_name, outcome):
        return InternalEventAdditionalProperties(
            label=flow_type.value,
            property=outcome,
            value=flow_id,
            tool_name=tool_name,
        )

    @pytest.mark.asyncio
    async def test_approve_tracks_resolution_with_approval_outcome(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        mock_internal_event_client,
        flow_id,
        flow_type,
    ):
        """APPROVE tracks one resolution event per pending tool call with outcome approval."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.APPROVE)

            await tracking_fetch_node.run(state_with_tool_calls)

        assert mock_internal_event_client.track_event.call_count == 2
        for tool_name in ("test_tool", "another_tool"):
            mock_internal_event_client.track_event.assert_any_call(
                event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED.value,
                additional_properties=self._expected_properties(
                    flow_type, flow_id, tool_name, "approval"
                ),
                category=flow_type.value,
            )

    @pytest.mark.asyncio
    async def test_reject_tracks_resolution_with_rejection_outcome(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        mock_internal_event_client,
        flow_id,
        flow_type,
    ):
        """REJECT tracks resolution events with outcome rejection."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.REJECT)

            await tracking_fetch_node.run(state_with_tool_calls)

        assert mock_internal_event_client.track_event.call_count == 2
        mock_internal_event_client.track_event.assert_any_call(
            event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED.value,
            additional_properties=self._expected_properties(
                flow_type, flow_id, "test_tool", "rejection"
            ),
            category=flow_type.value,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("event_type", "outcome"),
        [
            (FlowEventType.MODIFY, "modification"),
            # Taken like MODIFY, but tracked apart: it is not an explicit decision.
            (FlowEventType.RESPONSE, "message"),
        ],
        ids=["modify", "a_message_instead_of_a_decision"],
    )
    async def test_feedback_tracks_its_outcome_and_omits_user_feedback(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        mock_internal_event_client,
        flow_id,
        flow_type,
        event_type,
        outcome,
    ):
        """MODIFY and a message each track their own outcome; user feedback text never appears in the payload."""
        feedback = "please use --dry-run instead of --force"
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=event_type, message=feedback
            )

            await tracking_fetch_node.run(state_with_tool_calls)

        assert mock_internal_event_client.track_event.call_count == 2
        for tool_name in ("test_tool", "another_tool"):
            mock_internal_event_client.track_event.assert_any_call(
                event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED.value,
                additional_properties=self._expected_properties(
                    flow_type, flow_id, tool_name, outcome
                ),
                category=flow_type.value,
            )
        # Privacy: the user feedback and tool args must never appear in payloads
        all_calls = str(mock_internal_event_client.track_event.call_args_list)
        assert feedback not in all_calls
        assert "--dry-run" not in all_calls
        assert "param" not in all_calls  # tool call args
        assert "'bar'" not in all_calls  # tool call args

    @pytest.mark.asyncio
    async def test_mixed_batch_tracks_resolution_only_for_requested_calls(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
        mock_internal_event_client,
        flow_id,
        flow_type,
    ):
        """Only the persisted requested subset is resolved: a pre-approved call in the same batch (present in the
        AIMessage but never requested) tracks no resolve event."""
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": [{"id": "call_456", "name": "another_tool"}]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.APPROVE)

            await tracking_fetch_node.run(state_with_tool_calls)

        mock_internal_event_client.track_event.assert_called_once_with(
            event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED.value,
            additional_properties=self._expected_properties(
                flow_type, flow_id, "another_tool", "approval"
            ),
            category=flow_type.value,
        )

    @pytest.mark.asyncio
    async def test_mixed_batch_records_source_only_for_requested_calls(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
    ):
        """In a mixed batch, only the calls the request node persisted as needing a fresh decision get the client's
        approval source.

        A pre-approved call in the same AIMessage must keep its original source and must not be relabeled
        user_explicit, *given* its prior attribution is still present in the registry when this runs. In production
        it usually isn't (see test_mixed_batch_loses_preapproved_attribution_across_real_resume): this test only
        exercises the scoping mechanism's intent, using the same registry instance to stand in for the pre-interrupt
        one.
        """
        # call_123 was pre-approved and already attributed by the request node;
        # only call_456 required a fresh decision.
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": [{"id": "call_456", "name": "another_tool"}]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE,
                approval_source="user_explicit",
            )

            init_approval_sources()
            try:
                # Simulate the request node's prior attribution of the skip.
                record_approval_source("call_123", "preapproved_config")

                await tracking_fetch_node.run(state_with_tool_calls)

                # Pre-approved call keeps its source; only the requested call is
                # relabeled to the client's approval source.
                assert get_approval_source("call_123") == "preapproved_config"
                assert get_approval_source("call_456") == "user_explicit"
            finally:
                approval_sources.set(None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event",
        [
            FlowEvent(event_type=FlowEventType.REJECT),
            FlowEvent(event_type=FlowEventType.MODIFY, message="I meant 5 seconds"),
        ],
        ids=["reject", "reject_with_feedback"],
    )
    async def test_mixed_batch_says_only_the_requested_calls_were_rejected(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
        event,
    ):
        """A call that skipped approval is settled as cancelled: the user was never asked about it."""
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": [{"id": "call_456", "name": "another_tool"}]
        }

        with patch(_INTERRUPT, return_value=event):
            result = await tracking_fetch_node.run(state_with_tool_calls)

        outcomes = {
            entry["message_id"]: (entry["content"], entry["status"])
            for entry in result["ui_chat_log"]
            if entry["message_type"] == MessageTypeEnum.TOOL
        }
        assert outcomes == {
            "call_123": (
                "test_tool was cancelled because the user rejected another call",
                ToolStatus.FAILURE,
            ),
            "call_456": ("another_tool was rejected by the user", ToolStatus.FAILURE),
        }

    @pytest.mark.asyncio
    async def test_mixed_batch_loses_preapproved_attribution_across_real_resume(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
    ):
        """Without persisted skip sources (a checkpoint predating that key), a pre-approved call's attribution does not
        survive to resume; see test_mixed_batch_replays_persisted_skip_sources_across_real_resume for the replay."""
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": [{"id": "call_456", "name": "another_tool"}]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE,
                approval_source="user_explicit",
            )

            # Pre-interrupt invocation: the request node attributes call_123's
            # skip, then the workflow pauses.
            init_approval_sources()
            record_approval_source("call_123", "preapproved_config")
            approval_sources.set(None)

            # Post-interrupt invocation: a new workflow object, a fresh registry.
            init_approval_sources()
            try:
                await tracking_fetch_node.run(state_with_tool_calls)

                assert get_approval_source("call_123") is None
                assert get_approval_source("call_456") == "user_explicit"
            finally:
                approval_sources.set(None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("skip_sources", "promotable", "pre_approved_tools", "expected"),
        [
            (
                [{"id": "call_123", "source": "auto_mode"}],
                {"test_tool"},
                [],
                "auto_mode",
            ),
            # The checkpoint is writable by the session owner, so a replayed source
            # must be one this request backs.
            ([{"id": "call_123", "source": "auto_mode"}], set(), [], None),
            # Backed by the node's own `pre_approved_tools`.
            (
                [{"id": "call_123", "source": "preapproved_config"}],
                set(),
                ["test_tool"],
                "preapproved_config",
            ),
            # Not the persisted shape.
            ({"call_123": "auto_mode"}, {"test_tool"}, [], None),
            # An unhashable id from a corrupt or forged checkpoint is dropped.
            ([{"id": ["call_123"], "source": "auto_mode"}], {"test_tool"}, [], None),
            # A checkpoint predating the key.
            (None, {"test_tool"}, [], None),
        ],
    )
    async def test_mixed_batch_replays_persisted_skip_sources_across_real_resume(
        self,
        make_node,
        approval_requests_key,
        state_with_tool_calls,
        component_name,
        skip_sources,
        promotable,
        pre_approved_tools,
        expected,
    ):
        """The call that skipped approval before the interrupt keeps the source the request node persisted."""
        decision_key = RuntimeIOKey(
            alias="tool_approval_decision",
            factory=lambda _: IOKey(
                target="context", subkeys=[component_name, "tool_approval_decision"]
            ),
        )
        node = make_node(
            approval_requests_key=approval_requests_key,
            approval_skip_sources_key=approval_skip_sources_key_for(decision_key),
            toolset=Toolset(pre_approved=set(), all_tools={}, promotable=promotable),
            pre_approved_tools=pre_approved_tools,
        )
        context = {
            "tool_approval_requests": [{"id": "call_456", "name": "another_tool"}]
        }
        if skip_sources is not None:
            context["tool_approval_skip_sources"] = skip_sources
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = context

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE,
                approval_source="user_explicit",
            )

            init_approval_sources()
            try:
                await node.run(state_with_tool_calls)

                assert get_approval_source("call_123") == expected
                assert get_approval_source("call_456") == "user_explicit"
            finally:
                approval_sources.set(None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "requests_context",
        [
            {},
            {"tool_approval_requests": []},
            {"tool_approval_requests": [{"id": "not-on-the-message"}]},
        ],
        ids=["missing", "empty", "no_call_on_the_message"],
    )
    async def test_missing_or_empty_requested_calls_tracks_nothing(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
        mock_internal_event_client,
        requests_context,
    ):
        """Missing or empty persisted approval-requests state tracks no resolution events (deliberately: the skip-
        tracking path only re-tracks the ids the request node itself persisted) but still falls back to attributing
        every pending tool call from history, rather than attributing nothing."""
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = requests_context

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE, approval_source="user_explicit"
            )

            init_approval_sources()
            try:
                result = await tracking_fetch_node.run(state_with_tool_calls)

                assert get_approval_source("call_123") == "user_explicit"
                assert get_approval_source("call_456") == "user_explicit"
            finally:
                approval_sources.set(None)

        assert result["status"] == WorkflowStatusEnum.EXECUTION.value
        mock_internal_event_client.track_event.assert_not_called()

    @pytest.mark.asyncio
    async def test_tracking_failure_does_not_break_approval_flow(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        mock_internal_event_client,
    ):
        """A failing event client is swallowed by the emitter; the approval flow completes normally."""
        mock_internal_event_client.track_event.side_effect = RuntimeError("boom")

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.APPROVE)

            result = await tracking_fetch_node.run(state_with_tool_calls)

        assert result["status"] == WorkflowStatusEnum.EXECUTION.value
        assert mock_internal_event_client.track_event.call_count == 2

    @pytest.mark.asyncio
    async def test_malformed_persisted_entries_are_skipped(
        self,
        tracking_fetch_node,
        state_with_tool_calls,
        component_name,
        mock_internal_event_client,
        flow_id,
        flow_type,
    ):
        """Malformed persisted entries are skipped; only the valid entry tracks a resolve event."""
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": [
                {"id": "call_123"},  # dict without a name
                "call_456",  # not a dict at all
                {"id": "call_456", "name": "another_tool"},
            ]
        }

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
        ) as mock_interrupt:
            mock_interrupt.return_value = FlowEvent(event_type=FlowEventType.APPROVE)

            result = await tracking_fetch_node.run(state_with_tool_calls)

        assert result["status"] == WorkflowStatusEnum.EXECUTION.value
        mock_internal_event_client.track_event.assert_called_once_with(
            event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED.value,
            additional_properties=self._expected_properties(
                flow_type, flow_id, "another_tool", "approval"
            ),
            category=flow_type.value,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "requested_calls",
        [[{"id": "call_456", "name": "another_tool"}], []],
        ids=["mixed_batch", "no_requested_calls"],
    )
    async def test_approval_refuses_the_calls_a_policy_denied(
        self,
        make_node,
        approval_requests_key,
        state_with_tool_calls,
        component_name,
        requested_calls,
    ):
        decision_key = RuntimeIOKey(
            alias="tool_approval_decision",
            factory=lambda _: IOKey(
                target="context", subkeys=[component_name, "tool_approval_decision"]
            ),
        )
        node = make_node(
            approval_requests_key=approval_requests_key,
            approval_skip_sources_key=approval_skip_sources_key_for(decision_key),
            toolset=Toolset(pre_approved=set(), all_tools={}),
        )
        state_with_tool_calls[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_requests": requested_calls,
            "tool_approval_skip_sources": [
                {"id": "call_123", "policy_denial": "Publishing is blocked"}
            ],
        }

        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
            ) as mock_interrupt,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.nodes."
                "tool_approval_fetch_node.record_tool_call_policy_verdict"
            ) as record_verdict,
        ):
            mock_interrupt.return_value = FlowEvent(
                event_type=FlowEventType.APPROVE, approval_source="user_explicit"
            )

            init_approval_sources()
            try:
                await node.run(state_with_tool_calls)

                assert get_approval_source("call_123") is None
                assert get_approval_source("call_456") == "user_explicit"
            finally:
                approval_sources.set(None)

        record_verdict.assert_called_once_with(
            "call_123", "test_tool", ToolCallVerdict("deny", "Publishing is blocked")
        )


class TestToolApprovalFetchNodeYieldsWhileTheTurnIsBeingRecovered:
    """The node is attached to a real graph with a checkpointer, as it runs: a pause is what a recovery must prevent."""

    @pytest.fixture(name="history")
    def history_fixture(self, component_name):
        message = AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "test_tool", "args": {}}],
        )
        return {component_name: [message]}

    @staticmethod
    async def _run(node, state):
        graph = StateGraph(FlowState)
        graph.add_node("fetch", node.run)
        graph.add_edge(START, "fetch")
        graph.add_edge("fetch", END)
        config = {"configurable": {"thread_id": "t"}}

        compiled = graph.compile(checkpointer=InMemorySaver())
        result = await compiled.ainvoke(state, config)
        return result, await compiled.aget_state(config)

    @pytest.mark.asyncio
    async def test_it_does_not_pause_while_the_turn_is_being_recovered(
        self, tool_approval_fetch_node, base_flow_state, history
    ):
        state = {
            **base_flow_state,
            FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY,
            FlowStateKeys.CONVERSATION_HISTORY: history,
        }

        result, snapshot = await self._run(tool_approval_fetch_node, state)

        # Nothing waits for an approval: the run reached its end.
        assert snapshot.next == ()
        assert snapshot.interrupts == ()
        # The reject route sends the flow to the agent. The status stays RECOVERY: only the agent that claims the
        # message ends a recovery, and a subagent's agent node reads it to leave the message to its supervisor.
        assert result[FlowStateKeys.STATUS] == WorkflowStatusEnum.RECOVERY
        assert result[FlowStateKeys.CONTEXT]["test_agent"][
            "tool_approval_decision"
        ] == (FlowEventType.REJECT)
        # The agent closes each open call, so no rejection result is written here.
        assert result[FlowStateKeys.CONVERSATION_HISTORY] == history

    @pytest.mark.asyncio
    async def test_it_pauses_for_the_approval_otherwise(
        self, tool_approval_fetch_node, base_flow_state, history
    ):
        state = {
            **base_flow_state,
            FlowStateKeys.STATUS: WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
            FlowStateKeys.CONVERSATION_HISTORY: history,
        }

        _, snapshot = await self._run(tool_approval_fetch_node, state)

        assert snapshot.next == ("fetch",)
        assert len(snapshot.interrupts) == 1


_INTERRUPT = "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node.interrupt"
_INBOX_INTERRUPT = "duo_workflow_service.agent_platform.core.inbox.question.interrupt"


def _answer_to(question_id: str, reply: Reply) -> Answer:
    answers = answers_to(reply, [Question(in_reply_to=question_id)])
    assert not isinstance(answers, InvalidInput), answers
    (answer,) = answers
    return answer


def _without_generated_fields(result: dict) -> dict:
    """A node's result without what the log writer makes anew for each entry."""
    entries = [
        {**entry, "timestamp": None, "message_id": None}
        for entry in result.get("ui_chat_log", [])
    ]
    return {**result, "ui_chat_log": entries}


class TestToolApprovalFetchNodeWithInbox:
    """In a run with an inbox, the gate claims its answer from the inbox before it pauses."""

    @pytest.fixture(name="guarded_message")
    def guarded_message_fixture(self):
        return AIMessage(
            id="ai-1",
            content="",
            tool_calls=[
                {"id": "call_123", "name": "test_tool", "args": {"param": "value"}},
                {"id": "call_456", "name": "another_tool", "args": {"foo": "bar"}},
            ],
        )

    @pytest.fixture(name="state")
    def state_fixture(self, base_flow_state, component_name, guarded_message):
        return {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [guarded_message]},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reply", "event", "decision"),
        [
            (
                Reply(choice="approve"),
                FlowEvent(event_type=FlowEventType.APPROVE),
                FlowEventType.APPROVE,
            ),
            (
                Reply(choice="reject"),
                FlowEvent(event_type=FlowEventType.REJECT),
                FlowEventType.REJECT,
            ),
            (
                Reply(choice="reject", text="Edit the other file."),
                FlowEvent(
                    event_type=FlowEventType.MODIFY, message="Edit the other file."
                ),
                FlowEventType.MODIFY,
            ),
            (
                Reply(text="Why this file?"),
                FlowEvent(event_type=FlowEventType.RESPONSE, message="Why this file?"),
                FlowEventType.MODIFY,
            ),
        ],
        ids=["approve", "reject", "reject with feedback", "a typed message"],
    )
    async def test_an_answer_has_the_outcome_of_its_event(
        self, make_node, state, runtime_with_inbox, reply, event, decision
    ):
        with patch(_INTERRUPT, return_value=event):
            from_resume = await make_node().run(state)

        with patch(_INTERRUPT) as resume_interrupt:
            from_inbox = await make_node().run(
                state, runtime_with_inbox(_answer_to("ai-1", reply))
            )

        resume_interrupt.assert_not_called()
        assert _without_generated_fields(from_inbox) == _without_generated_fields(
            from_resume
        )
        assert from_inbox["context"]["test_agent"]["tool_approval_decision"] == decision

    @pytest.mark.asyncio
    async def test_an_approval_records_its_source_for_each_tool_call(
        self, make_node, state, runtime_with_inbox
    ):
        answer = _answer_to(
            "ai-1",
            Reply(
                choice="approve",
                approval_source="user_explicit",
                policy_ref={"origin": "policy"},
            ),
        )

        init_approval_sources()
        try:
            await make_node().run(state, runtime_with_inbox(answer))

            assert get_approval_source("call_123") == "user_explicit"
            assert get_approval_source("call_456") == "user_explicit"
            assert get_approval_policy_ref("call_456") == {"origin": "policy"}
        finally:
            approval_sources.set(None)

    @pytest.mark.asyncio
    async def test_without_an_answer_it_pauses_with_its_question(
        self, make_node, state, runtime_with_inbox
    ):
        """The question names the guarded message and the asker, and repeats none of the calls."""
        node = make_node(
            address=lambda _: Address.of("supervisor").child("developer", "call-7"),
        )

        with (
            patch(_INBOX_INTERRUPT, side_effect=GraphInterrupt()) as pause,
            pytest.raises(GraphInterrupt),
        ):
            await node.run(state, runtime_with_inbox())

        pause.assert_called_once_with(
            {"in_reply_to": "ai-1", "asker": "supervisor/developer#call-7"}
        )

    @pytest.mark.asyncio
    async def test_an_answer_to_another_question_is_not_taken(
        self, make_node, state, runtime_with_inbox
    ):
        runtime = runtime_with_inbox(_answer_to("ai-2", Reply(choice="approve")))

        with (
            patch(_INBOX_INTERRUPT, side_effect=GraphInterrupt()),
            pytest.raises(GraphInterrupt),
        ):
            await make_node().run(state, runtime)

        (left,) = runtime.context.claim("another-task", Claimant(in_reply_to="ai-2"))
        assert left.in_reply_to == "ai-2"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "history",
        [
            [AIMessage(content="", tool_calls=[{"id": "c", "name": "t", "args": {}}])],
            [HumanMessage(id="human-1", content="hello")],
            [],
        ],
        ids=["no ID", "not an AIMessage", "no message"],
    )
    async def test_a_last_message_that_cannot_be_answered_raises(
        self, make_node, base_flow_state, component_name, runtime_with_inbox, history
    ):
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: history},
        }
        runtime = runtime_with_inbox(_answer_to("ai-1", Reply(choice="approve")))

        with pytest.raises(RuntimeError, match="No message with an ID"):
            await make_node().run(state, runtime)

    @pytest.mark.asyncio
    async def test_in_a_graph_it_pauses_then_takes_the_answer_of_the_next_run(
        self, make_node, state
    ):
        """LangGraph hands the node its runtime, and a resume without a value wakes the gate up."""
        node = make_node(address=lambda _: Address.of("developer"))
        builder = StateGraph(FlowState, context_schema=RunInbox)
        builder.add_node("fetch", node.run)
        builder.add_edge(START, "fetch")
        builder.add_edge("fetch", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "thread-1"}}

        paused = await graph.ainvoke(state, config, context=RunInbox())

        (pause,) = paused["__interrupt__"]
        question = Question.model_validate(pause.value)
        assert (question.in_reply_to, question.asker) == ("ai-1", "developer")

        inbox = RunInbox()
        inbox.put(_answer_to(question.in_reply_to, Reply(choice="approve")))
        resumed = await graph.ainvoke(None, config, context=inbox)

        assert "__interrupt__" not in resumed
        assert (
            resumed["context"]["test_agent"]["tool_approval_decision"]
            == FlowEventType.APPROVE
        )
