"""How an agent's nodes know that a turn which stopped, failed or lost its run is being recovered.

The engine writes ``status = RECOVERY`` when the user's next message arrives, and the nodes that would act on what the
user interrupted yield while it holds: the tool node runs no tool, the approval nodes don't ask, and a subagent hands
control back to its supervisor. The agent that claims the message sets ``EXECUTION`` again, so the status is exactly as
long as the recovery.

``is_recovering`` is a function rather than a method of the base node: ``BaseAgentComponentNode`` calls it to decide
when a node steps aside, and the routers of the component call it too, and they are not nodes.

``InterruptedCallSettler`` is what the nodes that step aside share to leave the transcript as the model reads it. The
component builds it with the keys it owns, so no node names a key of its own.

The one place a status can't reach is a parallel supervisor's dispatched run. It runs on the state seeded into its
pending ``Send``, which was saved before the stop, so its dispatch node asks the run's inbox instead, where the engine
puts a ``Recovery`` beside the message that recovers the turn.
"""

from typing import Mapping, Optional

from langchain_core.messages import ToolCall
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from duo_workflow_service.agent_platform.core.inbox import Recovery, RunInbox
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    resolve_session_id,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    UILogWriterAgentTools,
)
from duo_workflow_service.agent_platform.v1.state import FlowState, IOKey
from duo_workflow_service.agent_platform.v1.state.base import BaseIOKey, RuntimeIOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities import MessageTypeEnum, WorkflowStatusEnum

__all__ = [
    "INTERRUPTED_CALL_SKIPPED_UI_MESSAGE",
    "RECOVERED_STATUS",
    "InterruptedCallSettler",
    "is_recovering",
    "recovery_pending",
]

# Shown to the user in place of the result of a call the turn's interruption skipped.
INTERRUPTED_CALL_SKIPPED_UI_MESSAGE = (
    "Skipped {tool_name}: the turn was interrupted before it ran."
)

_STATUS_KEY = IOKey(target="status", optional=True)

# What the agent that claims the message sets, which ends the recovery.
RECOVERED_STATUS = WorkflowStatusEnum.EXECUTION


def is_recovering(state: FlowState) -> bool:
    """Whether the engine is recovering a turn that stopped, failed or lost its run, and nothing claimed the message.

    Args:
        state: The flow state the node runs on.

    Returns:
        True while ``status`` is ``RECOVERY``, and False for a state that holds no status.
    """
    try:
        return _STATUS_KEY.value_from_state(state) == WorkflowStatusEnum.RECOVERY
    except KeyError:
        # `optional` covers a missing subkey, not a missing channel: a state that never wrote a status is not recovering.
        return False


class InterruptedCallSettler:
    """Settles the cards of the tool calls a stopped turn left open, so none of them keeps spinning.

    A card was streamed as pending for each call when the stopped run's agent produced it, and only an entry with the
    same ``message_id`` replaces it. The model reads each open call as interrupted when it renders its history (see
    ``restore_message_consistency``), and the transcript has to say the same. A node that is asked to recover a turn
    settles the calls wherever the turn stopped, so a call looks the same on screen whether it stopped before its
    approval was asked for, while it waited, or while the tool ran.

    The component builds one for its nodes and decides which keys it reads, so the nodes name no key of their own.

    Args:
        toolset: The tools the agent can call. A call to a tool it doesn't have never had a card, so it gets none.
        conversation_history_key: The history whose last message holds the open calls.
        session_id_key: The active subsession, which each entry is stamped with.
        ui_chat_log_key: The transcript, read to see which calls a node settled already.
    """

    def __init__(
        self,
        *,
        toolset: Mapping[str, BaseTool],
        conversation_history_key: RuntimeIOKey,
        session_id_key: BaseIOKey,
        ui_chat_log_key: IOKey,
    ):
        self._toolset = toolset
        self._conversation_history_key = conversation_history_key
        self._session_id_key = session_id_key
        self._ui_chat_log_key = ui_chat_log_key

    def open_calls(self, state: FlowState) -> list[ToolCall]:
        """The tool calls the history ends with."""
        history = self._conversation_history_key.to_iokey(state).value_from_state(state)
        return getattr(history[-1], "tool_calls", []) if history else []

    def settle(
        self,
        state: FlowState,
        ui_history: UIHistory[UILogWriterAgentTools, UILogEventsAgent],
    ) -> None:
        """Queue a failure under the ID of each open call in the node's own history.

        The node pops its history into its update as it always does, so the entries are in the order the node queued
        them: a node that settles before it logs anything else puts the stopped turn's cards first.

        A call that already has a tool entry in the transcript is left alone, because the node the turn passed through
        before this one settled it.

        Args:
            state: The flow state the node runs on.
            ui_history: The node's own history, which the entries are queued in.
        """
        transcript = self._ui_chat_log_key.value_from_state(state) or []
        settled = {
            entry.get("message_id")
            for entry in transcript
            if entry.get("message_type") == MessageTypeEnum.TOOL
        }
        session_id = resolve_session_id(self._session_id_key, state)
        for tool_call in self.open_calls(state):
            tool = self._toolset.get(tool_call["name"])
            if tool is None or tool_call.get("id") in settled:
                continue
            ui_history.log.error(
                tool=tool,
                tool_call_args=tool_call.get("args", {}),
                message=INTERRUPTED_CALL_SKIPPED_UI_MESSAGE.format(tool_name=tool.name),
                event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                message_id=tool_call.get("id"),
                subsession_id=session_id,
            )


def recovery_pending(
    runtime: Optional[Runtime[Optional[RunInbox]]],
) -> bool:
    """Whether the engine's ``Recovery`` waits in the run's inbox, which no agent has claimed with its message yet.

    For the node that can't read the status: a dispatched run's own state is the one its ``Send`` seeded, and it never
    holds ``RECOVERY``. Everything else reads the status.

    Args:
        runtime: The runtime LangGraph hands the node, or ``None`` when the node is called outside a graph.

    Returns:
        True when an unclaimed ``Recovery`` waits in the run's inbox.
    """
    if runtime is None or runtime.context is None:
        return False
    return any(isinstance(item, Recovery) for item in runtime.context.peek())
