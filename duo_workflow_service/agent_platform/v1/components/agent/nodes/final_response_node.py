import json
from typing import Any, Optional, Type, cast

import structlog
from langchain_core.messages import AIMessage, ToolMessage

from ai_gateway.response_schemas.base import BaseAgentOutput
from duo_workflow_service.agent_platform.core.inbox import uses_inbox
from duo_workflow_service.agent_platform.node_naming import component_name_from_node
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    WorkflowEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._base import (
    BaseAgentComponentNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    DEFAULT_SESSION_ID_KEY,
)
from duo_workflow_service.agent_platform.v1.components.agent.outcome import (
    SubagentOutcome,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    final_answer_ui_entries_key,
    log_server_tool_turn,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    RuntimeIOKey,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.state.base import BaseIOKey
from duo_workflow_service.agent_platform.v1.ui_log import DefaultUILogWriter, UIHistory
from duo_workflow_service.audit_events.context import get_audit_collector
from duo_workflow_service.audit_events.event_types import ToolInvokedEvent
from duo_workflow_service.entities.native_web_history import answer_text
from duo_workflow_service.entities.state import ApprovalSource, UiChatLog
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.tracking.response_schema_tracking_context import (
    response_schema_tracking_results,
)
from lib.internal_events.event_enum import EventEnum

__all__ = ["FinalResponseNode"]

log = structlog.stdlib.get_logger("final_response_node")


class FinalResponseNode(BaseAgentComponentNode):  # pylint: disable=too-many-instance-attributes
    """LangGraph node that handles the final response and writes the result to state.

    For a subagent it also writes how the delegation ended, next to the answer, when its component gave it an
    ``outcome_key``: answered, or interrupted by a recovery. A delegation the agent found undelivered ends here with no
    answer, and its outcome stays.

    All state interactions are performed exclusively through ``IOKey`` instances,
    following the Flow Registry guideline of avoiding direct state dictionary
    access.

    Both the conversation-history ``IOKey`` and the output ``IOKey`` are
    ``RuntimeIOKey`` instances that resolve the concrete key at runtime.  This
    supports both the common case (static key wrapped via ``RuntimeIOKey``) and
    the supervisor case where the key depends on runtime state such as the active
    subsession ID.

    ``component_name`` is embedded in ``UiChatLog`` entries via the ``ui_history``
    writer (see ``default_ui_log_writer_class``).  The node retains ``component_name``
    for response-schema tracking metrics and to find the UI entries ``AgentNode``
    queued for a schema-less final answer; it is not forwarded to log calls.

    Args:
        name: LangGraph node name.
        ui_history: UI log history writer for final-answer events.  Must be
            constructed with a writer that already has ``component_name`` bound
            (e.g. via ``default_ui_log_writer_class``).
        conversation_history_key: ``RuntimeIOKey`` that resolves the
            conversation-history ``IOKey`` at runtime.
        output_key: ``RuntimeIOKey`` that resolves the output ``IOKey`` at runtime.
        component_name: Human-readable name of the owning component.  Used for
            response-schema tracking metrics and as the scope of the ``context``
            key ``AgentNode`` queues final-answer UI entries under.  When omitted,
            that scope is derived from the node name, as ``AgentNode`` derives it.
        session_id_key: ``IOKey`` resolving the active subsession ID.
    """

    def __init__(
        self,
        *,
        name: str,
        ui_history: UIHistory[DefaultUILogWriter, UILogEventsAgent],
        response_schema: Optional[Type[BaseAgentOutput]] = None,
        conversation_history_key: RuntimeIOKey,
        output_key: RuntimeIOKey,
        response_schema_tracking: bool = False,
        response_schema_tracking_context: Optional[dict[str, str]] = None,
        component_name: Optional[str] = None,
        session_id_key: BaseIOKey = DEFAULT_SESSION_ID_KEY,
        tracker: Optional[WorkflowEventTracker] = None,
    ):
        super().__init__(
            name=name,
            conversation_history_key=conversation_history_key,
            session_id_key=session_id_key,
        )
        self._ui_history = ui_history
        self._response_schema = response_schema
        self._output_key = output_key
        self._response_schema_tracking = response_schema_tracking
        self._response_schema_tracking_context = response_schema_tracking_context or {}
        self._component_name = component_name
        self._tracker = tracker
        # Where a subagent's component writes how its delegation ended, set by the component that owns the node.
        self.outcome_key: Optional[RuntimeIOKey] = None

    def _skip_for_recovery(self, state: FlowState) -> dict:
        """Write no answer, because the turn is being recovered and no agent has read the message that recovers it.

        The history ends in a turn nobody answered, so there is nothing to finish. The component's router sends a
        top-level agent back to its agent node to read the message.

        A subagent leaves the message to its supervisor, and the output is written as no answer rather than left out:
        a supervisor reads a missing key as a broken run, and an explicit `None` as a delegation that ended without one.
        """
        log.info("Writing no final answer: the turn is being recovered", node=self.name)
        if not self.is_subagent:
            return {}
        # Only the chat engine recovers a turn, and its runs have an inbox, so this writes the outcome on the same runs
        # as `_run` does.
        return merge_nested_dict(
            self._output_key.to_iokey(state).to_nested_dict(None),
            self._outcome_update(state, SubagentOutcome.INTERRUPTED),
        )

    def _outcome_update(self, state: FlowState, outcome: SubagentOutcome) -> dict:
        if not self.is_subagent or self.outcome_key is None:
            return {}
        return self.outcome_key.to_iokey(state).to_nested_dict(outcome.value)

    def _is_undelivered(self, state: FlowState) -> bool:
        return (
            self.is_subagent
            and self.outcome_key is not None
            and self.outcome_key.to_iokey(state).value_from_state(state)
            == SubagentOutcome.UNDELIVERED
        )

    async def _run(self, state: FlowState, runtime: Any = None) -> dict:
        if self._is_undelivered(state):
            # The agent never called the model, so there's no answer to read. The outcome it wrote tells the supervisor.
            return self._output_key.to_iokey(state).to_nested_dict(None)

        history_iokey = self._history_iokey(state)
        output_iokey = self._output_key.to_iokey(state)
        session_id = self._session_id(state)

        last_message, history = self._get_last_ai_message(state, history_iokey)

        if self._response_schema is not None:
            final_response_text, updates = self._extract_structured_response(
                last_message, history, history_iokey, output_iokey, state
            )
            # In schema mode the answer is a tool call, with no text of its own to split around
            # server-tool cards; AgentNode already logged this message's cards and reasoning text
            # while the loop was still deliberating in schema mode.
            self._log_final_answer(final_response_text, session_id)
        else:
            final_response_text = self._extract_text_response(last_message)
            updates = output_iokey.to_nested_dict(final_response_text)
            self._log_schema_less_final_answer(
                state, last_message, final_response_text, session_id
            )

        answered = (
            self._outcome_update(state, SubagentOutcome.ANSWERED)
            if uses_inbox(runtime)
            else {}
        )
        return merge_nested_dict(
            {**self._ui_history.pop_state_updates(), **updates}, answered
        )

    def _log_schema_less_final_answer(
        self,
        state: FlowState,
        last_message: AIMessage,
        final_response_text: str,
        session_id: Optional[str],
    ) -> None:
        """Log this schema-less final answer's text and any server-tool cards.

        ``AgentNode`` always stores the reduced completion now, so there is nothing left to scan or
        reduce here. When the stored completion had native web blocks, ``AgentNode`` also queued the
        unreduced completion's cards and text through a component-scoped ``context`` key; replaying
        those with this node's own writer means the notes ``to_history`` inserted into the stored
        message never reach the UI, and nothing is scanned twice. Otherwise, build the entries here
        from history as before.
        """
        queued = final_answer_ui_entries_key(
            self._component_name or component_name_from_node(self.name) or self.name
        ).value_from_state(state)
        if queued is not None:
            for entry in queued:
                if entry.get("kind") == "text":
                    self._log_final_answer(entry["text"], session_id, entry.get("key"))
                else:
                    self._ui_history.add(
                        cast(UiChatLog, {**entry, "subsession_id": session_id}),
                        event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                    )
            return

        if not log_server_tool_turn(
            self._ui_history,
            last_message,
            log_text=lambda text, message_id: self._log_final_answer(
                text, session_id, message_id
            ),
            component_name=self._component_name,
            subsession_id=session_id,
        ):
            self._log_final_answer(final_response_text, session_id)

    def _log_final_answer(
        self,
        text: str,
        session_id: Optional[str],
        message_id: Optional[str] = None,
    ) -> None:
        self._ui_history.log.success(
            text,
            event=UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
            subsession_id=session_id,
            message_id=message_id,
        )

    def _get_last_ai_message(
        self, state: FlowState, history_iokey: IOKey
    ) -> tuple[AIMessage, list]:
        history = history_iokey.value_from_state(state) or []

        if not history:
            raise NotifiableAgentException(
                "An internal error occurred: no conversation history was found.",
                internal_detail=(
                    f"No messages found for conversation history key "
                    f"{history_iokey.target}:{history_iokey.subkeys}"
                ),
            )

        last_message = history[-1]

        if not isinstance(last_message, AIMessage):
            raise NotifiableAgentException(
                "An internal error occurred: the agent produced an unexpected message type.",
                internal_detail=(
                    f"The last message for conversation history key "
                    f"{history_iokey.target}:{history_iokey.subkeys} "
                    f"is not of type AIMessage"
                ),
            )

        return last_message, history

    def _extract_structured_response(
        self,
        last_message: AIMessage,
        history: list,
        history_iokey: IOKey,
        output_iokey: IOKey,
        state: FlowState,
    ) -> tuple[str, dict]:
        if not last_message.tool_calls:
            raise NotifiableAgentException(
                "An internal error occurred: the agent did not produce the expected tool call.",
                internal_detail=(
                    f"Response schema requires a tool call but got a text-only response "
                    f"for conversation history key "
                    f"{history_iokey.target}:{history_iokey.subkeys}"
                ),
            )

        if len(last_message.tool_calls) > 1:
            raise NotifiableAgentException(
                "An internal error occurred: the agent produced too many tool calls.",
                internal_detail=(
                    f"Too many tool calls found in the last message for conversation "
                    f"history key {history_iokey.target}:{history_iokey.subkeys}"
                ),
            )

        final_response_call = last_message.tool_calls[0]

        if self._response_schema is None:
            raise NotifiableAgentException(
                "An internal error occurred: response schema configuration is missing.",
                internal_detail="Response schema is required for structured response extraction",
            )
        if final_response_call["name"] != self._response_schema.tool_title:
            raise NotifiableAgentException(
                "An internal error occurred: the agent's final response did not match the expected format.",
                internal_detail=(
                    f"Final response tool call not found in the conversation history "
                    f"for key {history_iokey.target}:{history_iokey.subkeys}"
                ),
            )

        parsed_response = self._response_schema(**final_response_call["args"])

        collector = get_audit_collector()
        if collector:
            collector.capture(
                ToolInvokedEvent(
                    workflow_id=self._tracker.flow_id if self._tracker else "",
                    tool_name=self._response_schema.tool_title,
                    tool_args=final_response_call.get("args", {}),
                    # Synthetic response-formatting tool authorized by config; it
                    # never prompts.
                    approval_source=ApprovalSource.PREAPPROVED_CONFIG.value,
                )
            )

        if self._response_schema_tracking:
            self._track_response_schema_output(parsed_response, state)

        # Append ToolMessage completion response to existing history for replace-based reducer.
        # The reducer will replace this component's conversation history with the complete list.
        updates: dict = {
            **history_iokey.to_nested_dict(
                history
                + [ToolMessage(content="", tool_call_id=final_response_call["id"])]
            ),
        }

        output_data = parsed_response.to_output()
        updates.update(output_iokey.to_nested_dict(output_data))

        return parsed_response.to_string_output(), updates

    def _extract_text_response(self, last_message: AIMessage) -> str:
        """The final answer's text, with any ``to_history`` notes left out.

        Safe unconditionally: a message ``AgentNode`` never routed through ``to_history`` (nothing
        native to scan) round-trips through ``answer_text`` unchanged.
        """
        return answer_text(last_message)

    def _resolve_tracking_context(self, state: FlowState) -> dict[str, str | None]:
        """Resolve response_schema_tracking_context paths against state."""
        resolved: dict[str, str | None] = {}
        for field_name, context_path in self._response_schema_tracking_context.items():
            key = IOKey.parse_key({"from": context_path, "optional": True})
            resolved[field_name] = key.value_from_state(state)
        return resolved

    def _track_response_schema_output(
        self, parsed_response: BaseAgentOutput, state: FlowState
    ) -> None:
        output_data = parsed_response.to_output()
        flow_type_value = self._tracker.flow_type.value if self._tracker else "unknown"
        component_name = self._component_name or self.name
        tracking_context = self._resolve_tracking_context(state)

        log.info(
            "Response schema output tracked",
            component_name=component_name,
            flow_id=self._tracker.flow_id if self._tracker else None,
            flow_type=flow_type_value,
            response_output=output_data,
            **tracking_context,
        )

        duo_workflow_metrics.count_response_schema_output(
            flow_type=flow_type_value,
            component_name=component_name,
        )

        if self._tracker:
            extra = {}
            if isinstance(output_data, dict):
                extra = {field: str(value) for field, value in output_data.items()}
            self._tracker.track(
                EventEnum.WORKFLOW_RESPONSE_SCHEMA_OUTPUT,
                component_name,
                json.dumps(output_data, default=str),
                **extra,
            )

        # Store in ContextVar for access by the checkpointer at workflow completion.
        # Mutate the dict in-place so changes are visible to the parent async task
        # (ContextVar.set() in a child task only affects that task's context copy).
        current_results = response_schema_tracking_results.get()
        if current_results is not None:
            current_results[component_name] = output_data
