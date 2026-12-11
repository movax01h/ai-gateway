# pylint: disable=file-naming-for-tests,import-outside-toplevel
import json
from typing import ClassVar
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.runtime import Runtime

from ai_gateway.response_schemas.base import BaseAgentOutput
from duo_workflow_service.agent_platform.core.inbox import RunInbox
from duo_workflow_service.agent_platform.node_naming import NODE_ROLE_SEPARATOR
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    WorkflowEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentFinalOutput,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node import (
    FinalResponseNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    FlowStateKeys,
    IOKey,
    RuntimeIOKey,
)
from duo_workflow_service.entities.state import WorkflowStatusEnum
from lib.events import GLReportingEventContext


def _make_conversation_history_key(component_name: str) -> RuntimeIOKey:
    """Helper to create a RuntimeIOKey for conversation history."""
    static_key = IOKey(
        target="conversation_history",
        subkeys=[component_name],
        optional=True,
    )
    return RuntimeIOKey(alias="conversation_history", factory=lambda _: static_key)


def _make_output_key(output_iokey: IOKey) -> RuntimeIOKey:
    """Helper to create a RuntimeIOKey for output."""
    return RuntimeIOKey(alias="final_answer", factory=lambda _: output_iokey)


class TestFinalResponseNode:
    """Test suite for FinalResponseNode class."""

    @pytest.mark.asyncio
    async def test_run_success_with_output(
        self,
        component_name,
        simple_output,
        flow_state_with_message,
        tool_call_id,
        final_response_content,
        ui_history,
    ):
        """Test successful run with output IOKey."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        # Execute
        result = await node.run(flow_state_with_message)

        # Verify
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        # Check that a ToolMessage was appended to existing history
        history_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(history_messages) == 2  # original AI message + ToolMessage
        assert isinstance(history_messages[-1], ToolMessage)
        assert history_messages[-1].content == ""
        assert history_messages[-1].tool_call_id == tool_call_id

        # Check that output was set in context
        assert "context" in result
        assert result["context"]["result"] == final_response_content

        # Verify ui_history.log.success was called with the correct parameters
        ui_history.log.success.assert_called_once_with(
            final_response_content,
            event=UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
            subsession_id=None,
            message_id=None,
        )

        # Verify ui_history.pop_state_updates was called
        ui_history.pop_state_updates.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_success_with_nested_output(
        self, component_name, nested_output, ui_history
    ):
        """Test successful run with nested output IOKey."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(nested_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        # Create mock tool call with different content
        nested_response_content = "Nested task completed!"
        mock_tool_call = {
            "id": "test_tool_call_id",
            "name": AgentFinalOutput.tool_title,
            "args": {"final_response": nested_response_content},
        }

        # Create mock AI message with tool calls
        mock_ai_message = Mock(spec=AIMessage)
        mock_ai_message.tool_calls = [mock_tool_call]

        # Create state
        state: FlowState = {
            "agent_context_limits": {},
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": {component_name: [mock_ai_message]},
            "ui_chat_log": [],
            "context": {},
        }

        # Execute
        result = await node.run(state)

        # Verify nested structure was created
        assert "context" in result
        assert "workflow" in result["context"]
        assert "final" in result["context"]["workflow"]
        assert "response" in result["context"]["workflow"]["final"]
        assert (
            result["context"]["workflow"]["final"]["response"]
            == nested_response_content
        )

    @pytest.mark.asyncio
    async def test_run_last_messages_is_not_ai_message_raises_error(
        self, component_name, simple_output, base_flow_state, ui_history
    ):
        """Test run raises ValueError when last message is not AIMessage."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
        )

        # Create state with non-AIMessage as last message
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [Mock(spec=BaseMessage)]}

        # Execute and verify error
        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(state)

        assert "is not of type AIMessage" in exc_info.value.internal_detail

    @pytest.mark.asyncio
    async def test_run_multiple_tool_calls_raises_error(
        self,
        component_name,
        simple_output,
        base_flow_state,
        mock_ai_message_with_multiple_tools,
        ui_history,
    ):
        """Test run with multiple tool calls raises ValueError."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        # Create state with multiple tool calls
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_with_multiple_tools]
        }

        # Execute and verify error
        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(state)

        assert (
            "Too many tool calls found in the last message"
            in exc_info.value.internal_detail
        )

    @pytest.mark.asyncio
    async def test_run_no_final_response_tool_call_raises_error(
        self,
        component_name,
        simple_output,
        base_flow_state,
        mock_ai_message_without_final_tool,
        ui_history,
    ):
        """Test run raises ValueError when no final response tool call is found."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        # Create state with wrong tool call
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_without_final_tool]
        }

        # Execute and verify error
        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(state)

        assert (
            "Final response tool call not found in the conversation history"
            in exc_info.value.internal_detail
        )

    def test_extract_structured_response_no_schema_raises_error(
        self,
        component_name,
        simple_output,
        base_flow_state,
        mock_other_tool_call,
        ui_history,
    ):
        """Test _extract_structured_response raises NotifiableAgentException when response_schema is None."""
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [mock_other_tool_call]

        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=None,
            component_name=component_name,
        )

        history_iokey = IOKey(
            target="conversation_history",
            subkeys=[component_name],
            optional=True,
        )
        output_iokey = simple_output

        with pytest.raises(NotifiableAgentException) as exc_info:
            node._extract_structured_response(
                mock_message,
                [mock_message],
                history_iokey,
                output_iokey,
                base_flow_state,
            )

        assert (
            "Response schema is required for structured response extraction"
            in exc_info.value.internal_detail
        )

    @pytest.mark.asyncio
    async def test_run_schema_mode_no_tool_calls_raises_error(
        self,
        component_name,
        simple_output,
        base_flow_state,
        ui_history,
    ):
        """Test run raises ValueError when schema is set but model returns no tool calls."""
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = []
        mock_message.text = "Text-only response"

        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [mock_message]}

        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(state)

        assert "Response schema requires a tool call" in exc_info.value.internal_detail

    @pytest.mark.asyncio
    async def test_run_empty_tool_calls_uses_text_path(
        self,
        component_name,
        simple_output,
        base_flow_state,
        ui_history,
    ):
        """Test run with empty tool calls uses text-only response path."""
        mock_message = AIMessage(content="Text-only response")

        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
        )

        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [mock_message]}

        result = await node.run(state)

        # Verify text-only path: output set, no conversation_history update
        assert "context" in result
        assert result["context"]["result"] == "Text-only response"
        assert FlowStateKeys.CONVERSATION_HISTORY not in result

        ui_history.log.success.assert_called_once_with(
            "Text-only response",
            event=UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
            subsession_id=None,
            message_id=None,
        )

    @pytest.mark.asyncio
    async def test_run_no_conversation_history_raises_error(
        self, component_name, simple_output, flow_state_no_history, ui_history
    ):
        """Test run raises NotifiableAgentException when no conversation history exists for component."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
        )

        # Execute and verify error
        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(flow_state_no_history)

        assert (
            "No messages found for conversation history key"
            in exc_info.value.internal_detail
        )

    @pytest.mark.asyncio
    async def test_run_empty_conversation_history_raises_error(
        self, component_name, simple_output, flow_state_empty_history, ui_history
    ):
        """Test run raises NotifiableAgentException when conversation history is empty for component."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
        )

        # Execute and verify error
        with pytest.raises(NotifiableAgentException) as exc_info:
            await node.run(flow_state_empty_history)

        assert (
            "No messages found for conversation history key"
            in exc_info.value.internal_detail
        )

    @pytest.mark.asyncio
    async def test_run_with_multiple_messages_uses_last(
        self, component_name, simple_output, base_flow_state, ui_history
    ):
        """Test run uses the last message in conversation history."""
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )

        # Create first message (should be ignored)
        first_tool_call = {
            "id": "first_tool_id",
            "name": AgentFinalOutput.tool_title,
            "args": {"final_response": "First response"},
        }
        first_message = Mock(spec=AIMessage)
        first_message.tool_calls = [first_tool_call]

        # Create last message (should be used)
        last_tool_call = {
            "id": "last_tool_id",
            "name": AgentFinalOutput.tool_title,
            "args": {"final_response": "Last response"},
        }
        last_message = Mock(spec=AIMessage)
        last_message.tool_calls = [last_tool_call]

        # Create state with multiple messages
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [first_message, last_message]}

        # Execute
        result = await node.run(state)

        # Verify last message was used (history includes both messages + ToolMessage)
        history_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert history_messages[-1].tool_call_id == "last_tool_id"
        assert result["context"]["result"] == "Last response"

    @pytest.mark.asyncio
    async def test_run_marked_schema_less_path_replays_queued_cards_and_text_once(
        self, component_name, simple_output, base_flow_state, ui_history
    ):
        """A schema-less final answer with native web blocks is built from AgentNode's queued hand-off, not re-derived
        from the now-reduced stored message, so cards log once and the output text carries no ``to_history`` notes."""
        from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
            build_server_tool_ui_entries,
            serialize_server_tool_ui_entries,
        )
        from duo_workflow_service.entities.native_web_history import to_history

        raw_completion = AIMessage(
            content=[
                {"type": "text", "text": "Checking the docs. "},
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_search",
                    "input": {"query": "gitlab duo"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtu_1",
                    "content": [
                        {"type": "web_search_result", "url": "https://x", "title": "X"}
                    ],
                },
                {"type": "text", "text": "Done."},
            ],
            id="msg-1",
        )
        stored_completion = to_history(raw_completion)
        entries = build_server_tool_ui_entries(
            raw_completion.content, raw_completion.id, component_name=component_name
        )
        queued_entries = serialize_server_tool_ui_entries(entries)

        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            component_name=component_name,
        )

        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [stored_completion]}
        state["context"] = {
            **state["context"],
            component_name: {"final_answer_ui_entries": queued_entries},
        }

        result = await node.run(state)

        # The output text has no `to_history` notes.
        assert result["context"]["result"] == "Checking the docs. Done."
        # The one card is replayed once, from the queued entries, not re-derived from history.
        ui_history.add.assert_called_once()
        # Both text segments (around the card) are replayed too, in the queued order.
        assert [c.args[0] for c in ui_history.log.success.call_args_list] == [
            "Checking the docs. ",
            "Done.",
        ]
        # FinalResponseNode never rewrites conversation history.
        assert FlowStateKeys.CONVERSATION_HISTORY not in result

    @pytest.mark.asyncio
    async def test_run_without_component_name_reads_the_entries_agent_node_queued(
        self, component_name, simple_output, base_flow_state, ui_history
    ):
        """``AgentNode`` queues the entries under the component part of its node name, so a node built without
        ``component_name`` must read them from there and not from under its own node name."""
        node = FinalResponseNode(
            name=f"{component_name}{NODE_ROLE_SEPARATOR}final_response",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
        )

        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [AIMessage(content="Done.")]}
        state["context"] = {
            **state["context"],
            component_name: {
                "final_answer_ui_entries": [
                    {"kind": "text", "text": "Queued answer.", "key": "msg-1"}
                ]
            },
        }

        await node.run(state)

        assert [c.args[0] for c in ui_history.log.success.call_args_list] == [
            "Queued answer."
        ]


class TestFinalResponseNodeWhileTheTurnIsBeingRecovered:
    """While a turn is being recovered the node finishes nothing: no agent has read the message that recovers it."""

    @staticmethod
    def _node(component_name, simple_output, ui_history, *, is_subagent):
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )
        node.is_subagent = is_subagent
        return node

    @staticmethod
    def _recovering(state):
        return {**state, FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY}

    @pytest.mark.asyncio
    async def test_a_top_level_agent_writes_nothing_and_logs_no_answer(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        """The component's router sends it back to its agent node, so no answer is final yet."""
        node = self._node(component_name, simple_output, ui_history, is_subagent=False)

        result = await node.run(self._recovering(flow_state_with_message))

        assert result == {}
        ui_history.log.success.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_subagent_writes_no_answer_explicitly(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        """A supervisor reads a missing output as a broken run and an explicit None as a delegation with no answer."""
        node = self._node(component_name, simple_output, ui_history, is_subagent=True)

        result = await node.run(self._recovering(flow_state_with_message))

        assert result == {"context": {"result": None}}
        ui_history.log.success.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_turn_that_is_not_recovering_finishes_as_before(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        """Control: the same node and the same history finish the turn when nothing is being recovered."""
        node = self._node(component_name, simple_output, ui_history, is_subagent=False)

        result = await node.run(flow_state_with_message)

        assert FlowStateKeys.CONVERSATION_HISTORY in result
        ui_history.log.success.assert_called_once()


class TestFinalResponseNodeWritesHowADelegationEnded:
    """A subagent that keeps an outcome writes how its delegation ended next to its answer, in a run with an inbox."""

    _OUTCOME = IOKey(target="context", subkeys=["outcome"], optional=True)

    @classmethod
    def _node(cls, component_name, simple_output, ui_history, *, keeps_outcome=True):
        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            component_name=component_name,
        )
        node.is_subagent = True
        if keeps_outcome:
            node.outcome_key = RuntimeIOKey(
                alias="outcome", factory=lambda _: cls._OUTCOME
            )
        return node

    @staticmethod
    def _with_inbox() -> Runtime[RunInbox]:
        return Runtime[RunInbox](context=RunInbox())

    @pytest.mark.asyncio
    async def test_an_answer_is_written_as_answered(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        node = self._node(component_name, simple_output, ui_history)

        result = await node.run(flow_state_with_message, self._with_inbox())

        assert result["context"]["outcome"] == "answered"

    @pytest.mark.asyncio
    async def test_a_run_without_an_inbox_writes_no_outcome(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        node = self._node(component_name, simple_output, ui_history)

        result = await node.run(flow_state_with_message)

        assert "outcome" not in result["context"]

    @pytest.mark.parametrize("recovering", [False, True], ids=["answer", "recovery"])
    @pytest.mark.asyncio
    async def test_a_subagent_that_keeps_no_outcome_writes_none(
        self,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
        recovering,
    ):
        node = self._node(
            component_name, simple_output, ui_history, keeps_outcome=False
        )
        state = {**flow_state_with_message}
        if recovering:
            state[FlowStateKeys.STATUS] = WorkflowStatusEnum.RECOVERY

        result = await node.run(state, self._with_inbox())

        assert "outcome" not in result["context"]

    @pytest.mark.asyncio
    async def test_a_recovery_is_written_as_interrupted(
        self, component_name, simple_output, flow_state_with_message, ui_history
    ):
        node = self._node(component_name, simple_output, ui_history)
        state = {
            **flow_state_with_message,
            FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY,
        }

        result = await node.run(state, self._with_inbox())

        assert result == {"context": {"result": None, "outcome": "interrupted"}}

    @pytest.mark.asyncio
    async def test_an_undelivered_delegation_writes_no_answer_and_keeps_its_outcome(
        self, component_name, simple_output, base_flow_state, ui_history
    ):
        # The agent never called its model, so there's no history to read an answer from.
        node = self._node(component_name, simple_output, ui_history)
        state = {**base_flow_state, "context": {"outcome": "undelivered"}}

        result = await node.run(state, self._with_inbox())

        assert result == {"context": {"result": None}}
        ui_history.log.success.assert_not_called()


class TestResponseSchemaTracking:
    """Test suite for response schema tracking in FinalResponseNode."""

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    async def test_tracking_emits_metric_and_event(
        self,
        mock_metrics,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
    ):
        """Test that tracking emits metric and internal event."""
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )
        from lib.events import GLReportingEventContext
        from lib.internal_events.event_enum import EventEnum

        flow_type = GLReportingEventContext("fix_pipeline", "fix_pipeline/v1", False)
        mock_event_client = Mock()

        node = FinalResponseNode(
            tracker=WorkflowEventTracker(
                flow_id="test_flow_123",
                flow_type=flow_type,
                internal_event_client=mock_event_client,
            ),
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            response_schema_tracking=True,
            component_name=component_name,
        )

        token = response_schema_tracking_results.set({})
        try:
            await node.run(flow_state_with_message)

            mock_metrics.count_response_schema_output.assert_called_once_with(
                flow_type="fix_pipeline",
                component_name=component_name,
            )

            mock_event_client.track_event.assert_called_once()
            call_kwargs = mock_event_client.track_event.call_args[1]
            assert (
                call_kwargs["event_name"]
                == EventEnum.WORKFLOW_RESPONSE_SCHEMA_OUTPUT.value
            )
            additional_props = call_kwargs["additional_properties"]
            assert additional_props.label == component_name
            assert call_kwargs["category"] == "fix_pipeline"
            json.loads(additional_props.property)

            # extra contains individual output fields when output is a dict
            # (AgentFinalOutput.to_output() returns a string, so extra is empty here)

            results = response_schema_tracking_results.get()
            assert component_name in results
        finally:
            response_schema_tracking_results.reset(token)

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    async def test_a_schema_field_named_like_an_argument_of_the_event_is_sent_as_an_extra(
        self, _mock_metrics, component_name, simple_output, base_flow_state, ui_history
    ):
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )

        class NamedLikeTheEventOutput(BaseAgentOutput):
            tool_title: ClassVar[str] = "set_task_status"

            event_name: str
            property_: str

            def to_output(self) -> dict:
                return self.model_dump()

        mock_event_client = Mock()
        node = FinalResponseNode(
            tracker=WorkflowEventTracker(
                flow_id="test_flow_123",
                flow_type=GLReportingEventContext(
                    "fix_pipeline", "fix_pipeline/v1", False
                ),
                internal_event_client=mock_event_client,
            ),
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=NamedLikeTheEventOutput,
            response_schema_tracking=True,
            component_name=component_name,
        )
        message = Mock(spec=AIMessage)
        message.tool_calls = [
            {
                "id": "tool_id",
                "name": NamedLikeTheEventOutput.tool_title,
                "args": {"event_name": "an event", "property_": "a property"},
            }
        ]
        state = {**base_flow_state, "conversation_history": {component_name: [message]}}

        token = response_schema_tracking_results.set({})
        try:
            await node.run(state)
        finally:
            response_schema_tracking_results.reset(token)

        # The final response finished, and the fields went out with the event as extras.
        properties = mock_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ]
        assert properties.extra == {
            "event_name": "an event",
            "property_": "a property",
        }

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    async def test_tracking_disabled_does_not_emit(
        self,
        mock_metrics,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
    ):
        """Test that tracking is not emitted when response_schema_tracking=False."""
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )

        mock_event_client = Mock()

        node = FinalResponseNode(
            tracker=WorkflowEventTracker(
                flow_id="test_flow_id",
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_event_client,
            ),
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            response_schema_tracking=False,
            component_name=component_name,
        )

        token = response_schema_tracking_results.set({})
        try:
            await node.run(flow_state_with_message)

            mock_metrics.count_response_schema_output.assert_not_called()
            mock_event_client.track_event.assert_not_called()
            assert response_schema_tracking_results.get() == {}
        finally:
            response_schema_tracking_results.reset(token)

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    async def test_tracking_without_event_client_still_emits_metric_and_contextvar(
        self,
        mock_metrics,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
    ):
        """Test that metric and ContextVar are set even without an internal event client."""
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )

        node = FinalResponseNode(
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            response_schema_tracking=True,
            component_name=component_name,
        )

        token = response_schema_tracking_results.set({})
        try:
            await node.run(flow_state_with_message)

            mock_metrics.count_response_schema_output.assert_called_once()
            results = response_schema_tracking_results.get()
            assert component_name in results
        finally:
            response_schema_tracking_results.reset(token)

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.log"
    )
    async def test_tracking_context_included_in_log(
        self,
        mock_log,
        _mock_metrics,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
    ):
        """Test that response_schema_tracking_context values are included in log output."""
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )
        from lib.events import GLReportingEventContext

        flow_type = GLReportingEventContext("fix_pipeline", "fix_pipeline/v1", False)

        flow_state_with_message["context"]["project_id"] = "12345"
        flow_state_with_message["context"]["inputs"] = {
            "merge_request": {
                "url": "https://gitlab.com/group/project/-/merge_requests/1"
            }
        }

        node = FinalResponseNode(
            tracker=WorkflowEventTracker(
                flow_id="test_flow_123",
                flow_type=flow_type,
                internal_event_client=Mock(),
            ),
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            response_schema_tracking=True,
            response_schema_tracking_context={
                "project_id": "context:project_id",
                "merge_request_url": "context:inputs.merge_request.url",
            },
            component_name=component_name,
        )

        token = response_schema_tracking_results.set({})
        try:
            await node.run(flow_state_with_message)

            mock_log.info.assert_called_once()
            call_kwargs = mock_log.info.call_args[1]
            assert call_kwargs["project_id"] == "12345"
            assert (
                call_kwargs["merge_request_url"]
                == "https://gitlab.com/group/project/-/merge_requests/1"
            )
        finally:
            response_schema_tracking_results.reset(token)

    @pytest.mark.asyncio
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.duo_workflow_metrics"
    )
    @patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node.log"
    )
    async def test_tracking_context_missing_values_resolve_to_none(
        self,
        mock_log,
        _mock_metrics,
        component_name,
        simple_output,
        flow_state_with_message,
        ui_history,
    ):
        """Test that missing tracking context paths resolve to None gracefully."""
        from duo_workflow_service.tracking.response_schema_tracking_context import (
            response_schema_tracking_results,
        )
        from lib.events import GLReportingEventContext

        flow_type = GLReportingEventContext("fix_pipeline", "fix_pipeline/v1", False)

        node = FinalResponseNode(
            tracker=WorkflowEventTracker(
                flow_id="test_flow_123",
                flow_type=flow_type,
                internal_event_client=Mock(),
            ),
            name="test_node",
            conversation_history_key=_make_conversation_history_key(component_name),
            output_key=_make_output_key(simple_output),
            ui_history=ui_history,
            response_schema=AgentFinalOutput,
            response_schema_tracking=True,
            response_schema_tracking_context={
                "project_id": "context:project_id",
                "merge_request_url": "context:inputs.merge_request.url",
            },
            component_name=component_name,
        )

        token = response_schema_tracking_results.set({})
        try:
            await node.run(flow_state_with_message)

            mock_log.info.assert_called_once()
            call_kwargs = mock_log.info.call_args[1]
            assert call_kwargs["project_id"] is None
            assert call_kwargs["merge_request_url"] is None
        finally:
            response_schema_tracking_results.reset(token)
