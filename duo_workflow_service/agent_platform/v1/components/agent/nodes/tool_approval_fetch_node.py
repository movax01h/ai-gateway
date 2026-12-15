__all__ = ["ToolApprovalFetchNode"]

from typing import Any, Callable, Optional

import structlog.stdlib
from langchain_core.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from duo_workflow_service.agent_platform.core.inbox import (
    Address,
    RunInbox,
    answer_or_pause,
    uses_inbox,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._approval_question import (
    approval_question,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._base import (
    BaseAgentComponentNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    DEFAULT_SESSION_ID_KEY,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowEvent,
    FlowEventType,
    FlowState,
    FlowStateKeys,
    RuntimeIOKey,
    flow_event_of,
)
from duo_workflow_service.agent_platform.v1.state.base import BaseIOKey
from duo_workflow_service.agent_platform.v1.ui_log import (
    DefaultUILogWriter,
    UIHistory,
)
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.entities.state import build_tool_info
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.policies.tool_call_policy import (
    ToolCallVerdict,
    record_tool_call_policy_verdict,
)
from duo_workflow_service.tools.toolset import Toolset
from lib.context import record_approval_policy_ref, record_approval_source
from lib.internal_events.event_enum import EventEnum, EventPropertyEnum

log = structlog.stdlib.get_logger(__name__)


class ToolApprovalFetchNode(BaseAgentComponentNode):
    """Node that waits for approval decision and processes the response.

    This node:
    1. Interrupts workflow execution via interrupt()
    2. Waits for APPROVE, REJECT, or MODIFY event. A RESPONSE, a message sent
        instead of a decision, is taken as MODIFY. A MODIFY or RESPONSE without
        a message is an invalid request that leaves the approval pending.
    3. If approved: Continues to tool execution
    4. If rejected: Adds rejection ToolMessages to conversation history, and
        emits a failed tool entry for each call as its outcome.
    5. If modified: Does what a rejection does, adds the user feedback
        HumanMessage, and emits the user's feedback as a `ui_chat_log` entry
        so it is shown in the session view.
    6. Stores approval decision in output_key for router

    Args:
        name: Node name
        conversation_history_key: RuntimeIOKey for conversation history
        status_key: RuntimeIOKey for workflow status
        approval_decision_key: RuntimeIOKey for storing approval decision
        ui_history: UI logging history for the user's feedback entry. Its events
            must include ``ON_TOOL_APPROVAL_FEEDBACK``, or the entry is dropped.
        rejection_ui_history: UI logging history for the outcome of each rejected
            call. Its events must include ``ON_TOOL_EXECUTION_FAILED``: a client
            shows a call as waiting for approval until a tool entry with the
            call's id follows its request, as one does when an approved call
            runs, and offers a waiting call again with the next approval.
        session_id_key: IOKey resolving the active subsession ID, so the feedback
            is attributed to the subagent whose approval the user answered.
        tracker: Optional tool event tracker for approval-resolution events
        approval_requests_key: Optional RuntimeIOKey shared with
            ToolApprovalRequestNode; reads which tool calls required approval.
        approval_skip_sources_key: Optional RuntimeIOKey shared with
            ToolApprovalRequestNode; reads the source of each call that skipped approval.
        toolset: The request node's toolset, to confirm a replayed source.
        pre_approved_tools: The request node's component-level pre-approved tools.
        address: Resolves the address of the agent this gate asks for, which a
            run with an inbox reports with its question.
    """

    def __init__(
        self,
        *,
        name: str,
        conversation_history_key: RuntimeIOKey,
        status_key: RuntimeIOKey,
        approval_decision_key: RuntimeIOKey,
        ui_history: UIHistory[DefaultUILogWriter, UILogEventsAgent],
        rejection_ui_history: UIHistory[DefaultUILogWriter, UILogEventsAgent],
        session_id_key: BaseIOKey = DEFAULT_SESSION_ID_KEY,
        tracker: ToolEventTracker | None = None,
        approval_requests_key: RuntimeIOKey | None = None,
        approval_skip_sources_key: RuntimeIOKey | None = None,
        toolset: Toolset | None = None,
        pre_approved_tools: list[str] | None = None,
        address: Callable[[FlowState], Address] | None = None,
    ):
        super().__init__(
            name=name,
            conversation_history_key=conversation_history_key,
            session_id_key=session_id_key,
        )
        self._status_key = status_key
        self._approval_decision_key = approval_decision_key
        self._ui_history = ui_history
        self._rejection_ui_history = rejection_ui_history
        self._tracker = tracker
        self._approval_requests_key = approval_requests_key
        self._approval_skip_sources_key = approval_skip_sources_key
        self._toolset = toolset
        self._pre_approved_tools = pre_approved_tools or []
        self._address = address

    def _record_skipped_tool_sources(
        self, state: FlowState, existing_history: list, decided_ids: list[str]
    ) -> None:
        """Replay the source the request node persisted for each call in the batch that skipped approval.

        Not re-derived from this request, whose mode can differ; a checkpoint predating the key leaves the calls
        unattributed (see ``Toolset.replay_skip_source``).
        """
        last_message = existing_history[-1] if existing_history else None
        if (
            self._approval_skip_sources_key is None
            or self._toolset is None
            or not isinstance(last_message, AIMessage)
        ):
            return
        persisted = self._approval_skip_sources_key.value_from_state(state)
        skip_sources = (
            {
                entry.get("id"): entry.get("source")
                for entry in persisted
                if isinstance(entry, dict) and isinstance(entry.get("id"), str)
            }
            if isinstance(persisted, list)
            else {}
        )
        for tool_call in last_message.tool_calls:
            if tool_call.get("id") not in decided_ids:
                self._toolset.replay_skip_source(
                    tool_call, skip_sources, self._pre_approved_tools
                )

    def _record_policy_denials(
        self, state: FlowState, existing_history: list
    ) -> set[str]:
        last_message = existing_history[-1] if existing_history else None
        if self._approval_skip_sources_key is None or not isinstance(
            last_message, AIMessage
        ):
            return set()
        persisted = self._approval_skip_sources_key.value_from_state(state)
        policy_denials = {
            entry.get("id"): entry["policy_denial"]
            for entry in (persisted if isinstance(persisted, list) else [])
            if isinstance(entry, dict) and isinstance(entry.get("policy_denial"), str)
        }
        denied_ids: set[str] = set()
        for tool_call in last_message.tool_calls:
            tool_call_id = tool_call.get("id")
            if tool_call_id and tool_call_id in policy_denials:
                record_tool_call_policy_verdict(
                    tool_call_id,
                    tool_call["name"],
                    ToolCallVerdict("deny", policy_denials[tool_call_id]),
                )
                denied_ids.add(tool_call_id)
        return denied_ids

    def _track_approval_resolved(
        self, state: FlowState, outcome: EventPropertyEnum
    ) -> None:
        """Track resolution events only for the tool calls the request node persisted as needing approval.

        The skip checks are network-backed and non-deterministic, so they are deliberately not re-run here.
        """
        if self._tracker is None or self._approval_requests_key is None:
            return

        requested_calls = self._approval_requests_key.value_from_state(state) or []

        for requested_call in requested_calls:
            tool_name = (
                requested_call.get("name") if isinstance(requested_call, dict) else None
            )
            if not tool_name:
                continue
            self._tracker.track_tool_governance_event(
                event_name=EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED,
                tool_name=tool_name,
                outcome=outcome.value,
            )

    def _decided_tool_call_ids(
        self, state: FlowState, existing_history: list
    ) -> list[str]:
        """Return the tool-call ids that required a fresh approval decision.

        Prefers the set the request node persisted in ``approval_requests_key``, so the
        client's approval source is only applied to those ids, not to pre-approved /
        session-reused calls in the same mixed batch. Falls back to every tool call on
        the last AIMessage when that key is unset, its persisted value is empty (e.g. an
        older checkpoint) or none of its ids are on the last AIMessage (a corrupt or
        forged checkpoint), which can mislabel a pre-approved / session-reused call
        (https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/2938).
        """
        last_message = existing_history[-1] if existing_history else None
        if not isinstance(last_message, AIMessage):
            return []
        tool_call_ids = [
            call_id
            for call_id in (call.get("id") for call in last_message.tool_calls)
            if call_id
        ]
        if self._approval_requests_key is not None:
            requested_calls = self._approval_requests_key.value_from_state(state) or []
            requested = [
                call.get("id") for call in requested_calls if isinstance(call, dict)
            ]
            # Ids that are not on the message cannot have been prompted for.
            decided = [call_id for call_id in tool_call_ids if call_id in requested]
            if decided:
                return decided
        return tool_call_ids

    @staticmethod
    def _build_rejection_messages(tool_calls: list[ToolCall]) -> list[ToolMessage]:
        """Build rejection ToolMessages for each tool call.

        Args:
            tool_calls: List of ToolCall objects from AIMessage.tool_calls

        Returns:
            List of ToolMessages indicating rejection
        """
        return [
            ToolMessage(
                tool_call_id=tool_call["id"],
                content=(
                    "Tool execution was rejected by user. "
                    "Do not proceed with this tool call. "
                    "Consider alternative approaches or ask the user for guidance."
                ),
            )
            for tool_call in tool_calls
        ]

    def _rejection_log_entries(
        self, state: FlowState, history: list, tool_calls: list[ToolCall]
    ) -> list[dict[str, Any]]:
        """Record each rejected call's outcome as a failed tool entry, keyed on the call's id.

        Every call of the batch gets one, as every call gets a rejection ``ToolMessage``: the client was shown a
        request or a pending card for each, and only a tool entry with the same id settles it. A call that skipped
        approval is settled as cancelled, because the user was never asked about it. The entry carries no tool
        response: the rejection ``ToolMessage`` instructs the model, and a client would show it as the error.
        """
        session_id = self._session_id(state)
        decided_ids = self._decided_tool_call_ids(state, history)
        for tool_call in tool_calls:
            self._rejection_ui_history.log.error(
                (
                    f"{tool_call['name']} was rejected by the user"
                    if tool_call["id"] in decided_ids
                    else f"{tool_call['name']} was cancelled because the user rejected another call"
                ),
                event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                message_id=tool_call["id"],
                message_sub_type=tool_call["name"],
                tool_info=build_tool_info(tool_call["name"], tool_call["args"]),
                additional_context=None,
                subsession_id=session_id,
            )
        return self._rejection_ui_history.pop_state_updates()[FlowStateKeys.UI_CHAT_LOG]

    def _skip_for_recovery(self, state: FlowState) -> dict[str, Any]:
        """Stop waiting for the approval, because the turn it belonged to is being recovered.

        The turn stopped, failed or lost its run, and the entry continued it from where it ended with
        ``status = RECOVERY``. A stop ends what a turn waited for: the message is not the approval's answer, and a
        decision that arrives later has nothing to answer. So the node does not pause, and takes the reject route to the
        agent: no tool runs. It adds no rejection result, because the agent that claims the message closes each open
        call as interrupted when it renders its history.

        The status stays ``RECOVERY``. Only the agent that claims the message ends a recovery, and a subagent's agent
        node reads the status to leave the message to its supervisor, so ``EXECUTION`` set here would have it call the
        model instead.
        """
        log.info("Not waiting for tool approval: the turn is being recovered")
        return self._approval_decision_key.to_iokey(state).to_nested_dict(
            FlowEventType.REJECT
        )

    async def _run(
        self, state: FlowState, runtime: Optional[Runtime[Optional[RunInbox]]] = None
    ) -> dict[str, Any]:
        """Wait for approval decision and process response."""

        # Get conversation history
        history_iokey = self._history_iokey(state)
        existing_history = history_iokey.value_from_state(state) or []

        event: FlowEvent
        if uses_inbox(runtime):
            # The answer comes through the inbox, claimed before the gate pauses.
            question = approval_question(
                existing_history, self._address(state) if self._address else None
            )
            event = flow_event_of(answer_or_pause(runtime, question))
        else:
            # Interrupt workflow to wait for user input
            event = interrupt("Workflow interrupted; waiting for tool approval.")

        approval_decision_iokey = self._approval_decision_key.to_iokey(state)

        if event["event_type"] == FlowEventType.APPROVE:
            # User approved - UI resolves the approval box, no UI log needed
            self._track_approval_resolved(
                state, EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_APPROVAL
            )
            # Scoped to _decided_tool_call_ids so this doesn't relabel any
            # pre-approval / session-reuse calls in the same mixed batch.
            approval_source = event.get("approval_source")
            policy_ref = event.get("policy_ref")
            denied_ids = self._record_policy_denials(state, existing_history)
            decided_ids = [
                tool_call_id
                for tool_call_id in self._decided_tool_call_ids(state, existing_history)
                if tool_call_id not in denied_ids
            ]
            for tool_call_id in decided_ids:
                record_approval_source(tool_call_id, approval_source)
                record_approval_policy_ref(tool_call_id, policy_ref)
            self._record_skipped_tool_sources(state, existing_history, decided_ids)
            return {
                **self._status_key.to_nested_dict(WorkflowStatusEnum.EXECUTION, state),
                **approval_decision_iokey.to_nested_dict(FlowEventType.APPROVE),
            }

        if event["event_type"] == FlowEventType.REJECT:
            last_message = existing_history[-1]

            if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
                # Should not happen - request node validated this
                raise RuntimeError("No tool calls found to reject")

            self._track_approval_resolved(
                state, EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_REJECTION
            )

            rejection_messages = self._build_rejection_messages(last_message.tool_calls)

            history_dict = history_iokey.to_nested_dict(
                existing_history + rejection_messages
            )
            status_dict = self._status_key.to_nested_dict(
                WorkflowStatusEnum.EXECUTION, state
            )
            decision_dict = approval_decision_iokey.to_nested_dict(FlowEventType.REJECT)
            return {
                **history_dict,
                **status_dict,
                **decision_dict,
                FlowStateKeys.UI_CHAT_LOG: self._rejection_log_entries(
                    state, existing_history, last_message.tool_calls
                ),
            }

        if event["event_type"] in (FlowEventType.MODIFY, FlowEventType.RESPONSE):
            # User rejected with feedback, or sent a message instead of a
            # decision, which is taken the same way. This node owns the
            # `ui_chat_log` entry for that feedback: the flow base only
            # translates the transport payload into the event, so emitting it
            # here keeps the message recorded exactly once, attributed to the
            # component that owned the interrupt.
            if not event.get("message"):
                # Matches HumanInput's FetchNode: an empty answer, such as a
                # reconnect's, leaves the approval pending instead of failing
                # the session.
                event_name = event["event_type"].value.upper()
                raise InvalidRequestException(
                    f"{event_name} event must include a non-empty message. "
                    "The workflow remains paused; please provide real user input to continue."
                )

            last_message = existing_history[-1]

            if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
                # Should not happen - request node validated this
                raise RuntimeError("No tool calls found to reject")

            self._track_approval_resolved(
                state,
                (
                    EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_MODIFICATION
                    if event["event_type"] == FlowEventType.MODIFY
                    else EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_MESSAGE
                ),
            )

            rejection_messages = self._build_rejection_messages(last_message.tool_calls)
            user_feedback = HumanMessage(content=event["message"])

            history_dict = history_iokey.to_nested_dict(
                existing_history + rejection_messages + [user_feedback]
            )
            status_dict = self._status_key.to_nested_dict(
                WorkflowStatusEnum.EXECUTION, state
            )
            decision_dict = approval_decision_iokey.to_nested_dict(FlowEventType.MODIFY)

            self._ui_history.log.success(
                event["message"],
                event=UILogEventsAgent.ON_TOOL_APPROVAL_FEEDBACK,
                # The writer defaults `additional_context` to `[]` when the
                # kwarg is omitted; the user's message carries none.
                additional_context=None,
                subsession_id=self._session_id(state),
            )

            return {
                **history_dict,
                **status_dict,
                **decision_dict,
                FlowStateKeys.UI_CHAT_LOG: [
                    *self._rejection_log_entries(
                        state, existing_history, last_message.tool_calls
                    ),
                    *self._ui_history.pop_state_updates()[FlowStateKeys.UI_CHAT_LOG],
                ],
            }

        # For any other event type, raise error
        raise ValueError(
            f"Unexpected event type for tool approval: {event['event_type']}. "
            f"Expected APPROVE, REJECT, MODIFY, or RESPONSE."
        )
