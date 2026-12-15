from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Optional, Self

from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.entities.state import ChatWorkflowState, WorkflowStatusEnum
from duo_workflow_service.errors.typing import InvalidRequestException

__all__ = [
    "LEGACY_SESSION_MESSAGE",
    "EntryDispatch",
    "EntryEvent",
    "EntryEventKind",
    "EntryMode",
    "EntryRejectedException",
    "EntryTip",
    "TipState",
    "classify_entry",
    "classify_tip",
]

LEGACY_SESSION_MESSAGE = (
    "This chat was started on the previous chat engine and cannot continue "
    "here. Start a new chat."
)


class EntryRejectedException(InvalidRequestException):
    """A session entry the dispatch table rejects.

    Raised after the graph is compiled. With ``dap_send_entry_status_on_admission`` the checkpointer has not sent Rails
    the entry's status event yet, so Rails stays at the status it had. Without the flag it sent the event on entry, and
    ``GitLabWorkflow.__aexit__`` reconciles Rails back to the status the tip declares. Either way the
    ``InvalidRequestException`` base is handled without a ``drop``, and the server answers ``INVALID_ARGUMENT`` with the
    reason. The session is left as it was and takes its next entry.
    """


class EntryEventKind(StrEnum):
    """What the client sent with the session entry."""

    MESSAGE = "message"
    DECISION = "decision"
    RECONNECT = "reconnect"


@dataclass(frozen=True)
class EntryEvent:
    """The client event of a session entry, as the dispatch table reads it."""

    kind: EntryEventKind
    pinned: bool = False

    @classmethod
    def from_request(
        cls, *, has_user_content: bool, decision: Optional[str], pinned: bool
    ) -> Self:
        """A decision outranks a message, and an entry that carries neither is a reconnect.

        The caller decides what counts as user content: text, and anything else a message can carry without it.
        """
        if decision:
            kind = EntryEventKind.DECISION
        elif has_user_content:
            kind = EntryEventKind.MESSAGE
        else:
            kind = EntryEventKind.RECONNECT
        return cls(kind=kind, pinned=pinned)


@dataclass(frozen=True)
class EntryTip:
    """What classification reads from the checkpoint an entry continues from.

    Always the tip, unless the client pinned another checkpoint: nothing moves an entry back from where the session
    is. ``next_nodes`` is structural: LangGraph derives it from the compiled graph, so it holds on the entry path
    where the checkpoint carries no pending writes. ``channels`` are the raw channel names the checkpoint stores,
    which a state snapshot filters down to the graph's own schema. ``pre_run_input`` marks LangGraph's input
    checkpoint, written before the first node of a run. ``status`` is the flow's status as the checkpoint stores it,
    read from its channel values and not from a snapshot, which applies pending writes that ``GitLabWorkflow`` doesn't
    store: it keeps only interrupt writes.
    """

    next_nodes: tuple[str, ...]
    channels: frozenset[str]
    pre_run_input: bool
    status: Optional[str] = None


class TipState(StrEnum):
    """Where the session is, as far as the chat engine needs to know.

    WAITING and RUNNING are both inside a turn. What is waiting, and on which node, is ``Flow``'s to handle.
    STOPPED and FAILED are a turn that is over where it ended, short of the boundary. RECOVERING is a recovery of
    such a turn that saved a step and ended before an agent claimed its message.
    """

    NONE = "none"
    BOUNDARY = "boundary"
    WAITING = "waiting"
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"
    RECOVERING = "recovering"
    LEGACY = "legacy"


class EntryMode(StrEnum):
    """How a session entry is classified: the ``Mode`` column of the dispatch table.

    RESUME and RETRY hand the entry to ``Flow``'s own resume and retry paths. RECOVER_TURN recovers a turn that
    stopped, failed or lost its run: the nodes the tip still had to run run again, with the user's message in the run's
    inbox for them to find. It differs from TURN, which is plain graph input that drops those nodes and starts at the
    entry point, because that point is the right place only for a graph with one agent.
    """

    START = "start"
    TURN = "turn"
    RECOVER_TURN = "recover_turn"
    RESUME = "resume"
    RETRY = "retry"
    REJECT = "reject"


@dataclass(frozen=True)
class EntryDispatch:
    """Classification result: the mode, the tip state it was read from, and a reason when rejected."""

    mode: EntryMode
    tip_state: TipState
    reason: Optional[str] = None


# Channels only legacy ``chat.Workflow`` declares. Its first step writes every
# required one, None included, and a ``FlowState`` checkpoint stores none. So the
# check needs no LangGraph channel names, and ``FlowState`` can gain a channel
# without turning older sessions legacy.
_LEGACY_CHAT_CHANNELS: Final = frozenset(ChatWorkflowState.__annotations__) - frozenset(
    FlowState.__annotations__
)


# The Rails statuses that say the last run ended short of the boundary.
_ENDED_EARLY: Final = {"stopped": TipState.STOPPED, "failed": TipState.FAILED}


def classify_tip(
    tip: Optional[EntryTip],
    *,
    waiting_on_user: bool,
    rails_status: Optional[str] = None,
) -> TipState:
    """Place the session from the checkpoint an entry continues from, and from Rails where it says nothing.

    The checkpoint is read first, and Rails is the last resort: a status Rails reports can be stale.
    """
    if tip is None:
        return TipState.NONE
    if (placed := _placed_by_checkpoint(tip)) is not None:
        return placed
    return _placed_by_rails(
        tip, waiting_on_user=waiting_on_user, rails_status=rails_status
    )


def _placed_by_checkpoint(tip: EntryTip) -> Optional[TipState]:
    """What the tip says on its own, or ``None`` when it leaves the session to Rails.

    The recovery's ``Command`` writes ``RECOVERY`` before any node runs, as a pending write on the tip, and it is in a
    checkpoint's stored state from the checkpoint saved after the recovery's first step until the agent that claims the
    message sets ``EXECUTION``. So a tip that holds it is a recovery that ended before then. Rails reports such a
    session running.
    """
    if tip.channels & _LEGACY_CHAT_CHANNELS:
        return TipState.LEGACY
    if not tip.pre_run_input and not tip.next_nodes:
        return TipState.BOUNDARY
    if tip.status == WorkflowStatusEnum.RECOVERY:
        return TipState.RECOVERING
    return None


def _placed_by_rails(
    tip: EntryTip, *, waiting_on_user: bool, rails_status: Optional[str]
) -> TipState:
    """Place a turn in progress from Rails, which is the only signal for what leaves no mark on the tip.

    Only called for a tip in a turn: the pre-run input checkpoint, or one with nodes to run next.

    ``rails_status`` says a turn stopped or failed. A stop of a session at rest with a question pending writes no
    checkpoint, so its tip is the one a session still waiting for the answer has, and a stop or a failure of a running
    turn leaves a tip that still has nodes to run. ``waiting_on_user`` says the turn waits on the user: the entry
    arrived as a RESUME, which Rails sends from its awaiting statuses. It stands in for the tip's pending interrupt
    writes, the authoritative record of a waiting question, which the tip decoded from GraphQL doesn't carry until the
    engine reads the paused questions at entry (epic gitlab-org&24616).
    """
    if ended_early := _ENDED_EARLY.get(rails_status or ""):
        return ended_early

    if tip.pre_run_input:
        # The input checkpoint still carries the previous turn's state, and on
        # the entry path its queued input is not visible, so it reads like the
        # boundary. Its run is in progress, and nothing in it can be waiting.
        return TipState.RUNNING

    return TipState.WAITING if waiting_on_user else TipState.RUNNING


_NO_CHECKPOINTS = "The session has no checkpoints yet; send a message to start it."
_STALE_DECISION = "The session is not waiting on an approval; the decision is stale."
_AWAITING_MESSAGE = "The session is waiting for your next message."
_PIN_NEEDS_MESSAGE = (
    "A pinned checkpoint takes a new message, not an approval or a reconnect."
)

# The dispatch table of ``docs/flow_registry/chat_engine.md``, "Where a turn
# begins": tip state and client event in, mode out. A string is a REJECT with
# the reason the client sees. Every pair has a row.
_DISPATCH_TABLE: Final[dict[tuple[TipState, EntryEventKind], EntryMode | str]] = {
    (TipState.NONE, EntryEventKind.MESSAGE): EntryMode.START,
    (TipState.NONE, EntryEventKind.DECISION): _NO_CHECKPOINTS,
    (TipState.NONE, EntryEventKind.RECONNECT): _NO_CHECKPOINTS,
    (TipState.BOUNDARY, EntryEventKind.MESSAGE): EntryMode.TURN,
    (TipState.BOUNDARY, EntryEventKind.DECISION): _STALE_DECISION,
    (TipState.BOUNDARY, EntryEventKind.RECONNECT): _AWAITING_MESSAGE,
    (TipState.WAITING, EntryEventKind.MESSAGE): EntryMode.RESUME,
    (TipState.WAITING, EntryEventKind.DECISION): EntryMode.RESUME,
    (TipState.WAITING, EntryEventKind.RECONNECT): EntryMode.RETRY,
    # Workhorse's lock keeps an entry out while a run streams, so the run of a turn that reads as running is gone. Its
    # tip goes on as after a stop, and from the pre-run input checkpoint the message starts the turn instead.
    (TipState.RUNNING, EntryEventKind.MESSAGE): EntryMode.RECOVER_TURN,
    (TipState.RUNNING, EntryEventKind.DECISION): _STALE_DECISION,
    (TipState.RUNNING, EntryEventKind.RECONNECT): EntryMode.RETRY,
    (TipState.STOPPED, EntryEventKind.MESSAGE): EntryMode.RECOVER_TURN,
    (TipState.STOPPED, EntryEventKind.DECISION): _STALE_DECISION,
    (TipState.STOPPED, EntryEventKind.RECONNECT): _AWAITING_MESSAGE,
    (TipState.FAILED, EntryEventKind.MESSAGE): EntryMode.RECOVER_TURN,
    (TipState.FAILED, EntryEventKind.DECISION): _STALE_DECISION,
    (TipState.FAILED, EntryEventKind.RECONNECT): EntryMode.RETRY,
    (TipState.RECOVERING, EntryEventKind.MESSAGE): EntryMode.RECOVER_TURN,
    (TipState.RECOVERING, EntryEventKind.DECISION): _STALE_DECISION,
    # The message a recovery was for lived only in its run's inbox, which isn't durable until an agent claims it, so
    # a replay would recover the turn with no message. Fail the entry and ask the user for a new direction until the
    # Rails mailbox delivers: then a session under recovery already has its messages in the inbox, and this row
    # becomes RECOVER_TURN.
    (TipState.RECOVERING, EntryEventKind.RECONNECT): _AWAITING_MESSAGE,
    (TipState.LEGACY, EntryEventKind.MESSAGE): LEGACY_SESSION_MESSAGE,
    (TipState.LEGACY, EntryEventKind.DECISION): LEGACY_SESSION_MESSAGE,
    (TipState.LEGACY, EntryEventKind.RECONNECT): LEGACY_SESSION_MESSAGE,
}


def classify_entry(
    tip: Optional[EntryTip],
    event: EntryEvent,
    *,
    waiting_on_user: bool,
    rails_status: Optional[str] = None,
) -> EntryDispatch:
    """Classify a session entry from the checkpoint it continues from and the client event.

    A message on a turn in progress recovers the turn, as after a stop. Workhorse holds the session's lock while a
    run streams, so an entry that reaches dispatch finds no live run, and a turn Rails still reports running is one
    whose run ended without telling it, such as one cut off with its connection. A decision there has nothing paused
    to answer, and a reconnect replays the turn through ``Flow``'s retry.

    A turn that stopped, failed or lost its run is over where it ended, so a message recovers the turn from there:
    what the tip still had to run runs again, and the message is the turn's input. A stop also ends whatever the
    turn waited for: a decision is stale, and nothing is left to replay. A failed turn still replays on a reconnect. A
    recovery that ended before an agent claimed its message takes a message as well, whatever Rails reports, and nothing
    else.

    A pinned checkpoint is never waiting and never where a turn ended, because nothing is live there. It takes a
    message only, as a TURN that forks from it: a decision or a reconnect on it is rejected. A legacy session is
    rejected as legacy, pinned or not.
    """
    live = not event.pinned
    state = classify_tip(
        tip,
        waiting_on_user=waiting_on_user and live,
        rails_status=rails_status if live else None,
    )
    outcome: EntryMode | str

    if event.pinned and state is TipState.NONE:
        outcome = _NO_CHECKPOINTS
    elif event.pinned and state is not TipState.LEGACY:
        outcome = (
            EntryMode.TURN
            if event.kind is EntryEventKind.MESSAGE
            else _PIN_NEEDS_MESSAGE
        )
    else:
        outcome = _DISPATCH_TABLE[state, event.kind]

    if isinstance(outcome, EntryMode):
        return EntryDispatch(outcome, state)
    return EntryDispatch(EntryMode.REJECT, state, outcome)
