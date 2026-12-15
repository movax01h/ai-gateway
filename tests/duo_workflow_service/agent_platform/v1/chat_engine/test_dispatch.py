from itertools import product

import pytest

from duo_workflow_service.agent_platform.v1.chat_engine.dispatch import (
    _DISPATCH_TABLE,
    LEGACY_SESSION_MESSAGE,
    EntryDispatch,
    EntryEvent,
    EntryEventKind,
    EntryMode,
    EntryRejectedException,
    EntryTip,
    TipState,
    classify_entry,
    classify_tip,
)
from duo_workflow_service.errors.typing import InvalidRequestException

_FLOW_CHANNELS = frozenset(
    {"status", "conversation_history", "ui_chat_log", "context", "agent_context_limits"}
)
_LANGGRAPH_CHANNELS = frozenset({"__start__", "branch:to:chat_agent#agent"})


def _tip(
    *next_nodes: str,
    channels: frozenset[str] = _FLOW_CHANNELS | _LANGGRAPH_CHANNELS,
    pre_run_input: bool = False,
    status: str | None = None,
) -> EntryTip:
    return EntryTip(
        next_nodes=next_nodes,
        channels=channels,
        pre_run_input=pre_run_input,
        status=status,
    )


BOUNDARY = _tip()
IN_TURN = _tip("chat_agent#tool_approval_fetch")
INPUT_CHECKPOINT = _tip("__start__", pre_run_input=True)
LEGACY = _tip(channels=_FLOW_CHANNELS | {"plan", "last_human_input"})
# A recovery that saved a step, the tool node stepping aside, and ended before its agent claimed the message.
RECOVERING = _tip("chat_agent#agent", status="recovery")

MESSAGE = EntryEvent(EntryEventKind.MESSAGE)
DECISION = EntryEvent(EntryEventKind.DECISION)
RECONNECT = EntryEvent(EntryEventKind.RECONNECT)
PINNED_MESSAGE = EntryEvent(EntryEventKind.MESSAGE, pinned=True)


@pytest.mark.parametrize(
    "has_user_content,decision,pinned,expected",
    [
        (True, None, False, EntryEvent(EntryEventKind.MESSAGE)),
        (True, "approval", False, EntryEvent(EntryEventKind.DECISION)),
        (False, "rejection", False, EntryEvent(EntryEventKind.DECISION)),
        (True, "rejection", False, EntryEvent(EntryEventKind.DECISION)),
        (False, None, False, EntryEvent(EntryEventKind.RECONNECT)),
        (True, None, True, EntryEvent(EntryEventKind.MESSAGE, pinned=True)),
    ],
    ids=[
        "content_is_a_message",
        "a_decision_outranks_content",
        "a_decision_without_content",
        "a_rejection_with_feedback_is_a_decision",
        "neither_is_a_reconnect",
        "a_pin_is_carried",
    ],
)
def test_entry_event_from_request(has_user_content, decision, pinned, expected):
    assert (
        EntryEvent.from_request(
            has_user_content=has_user_content, decision=decision, pinned=pinned
        )
        == expected
    )


@pytest.mark.parametrize(
    "tip,waiting_on_user,rails_status,expected",
    [
        (None, False, "stopped", TipState.NONE),
        (BOUNDARY, True, "idle", TipState.BOUNDARY),
        (BOUNDARY, False, "running", TipState.BOUNDARY),
        (BOUNDARY, False, "stopped", TipState.BOUNDARY),
        (BOUNDARY, False, "failed", TipState.BOUNDARY),
        (IN_TURN, True, "tool_call_approval_required", TipState.WAITING),
        (IN_TURN, False, "running", TipState.RUNNING),
        (_tip("developer", "tester"), True, "input_required", TipState.WAITING),
        (_tip("design_gate#fetch"), True, "input_required", TipState.WAITING),
        (_tip("chat_agent#tools"), False, "running", TipState.RUNNING),
        (INPUT_CHECKPOINT, True, "idle", TipState.RUNNING),
        (_tip("chat_agent#tools"), False, "stopped", TipState.STOPPED),
        (IN_TURN, False, "stopped", TipState.STOPPED),
        (INPUT_CHECKPOINT, False, "stopped", TipState.STOPPED),
        (_tip("chat_agent#tools"), False, "failed", TipState.FAILED),
        (INPUT_CHECKPOINT, False, "failed", TipState.FAILED),
        (
            _tip("chat_agent#tools", status="execution"),
            False,
            "stopped",
            TipState.STOPPED,
        ),
        (RECOVERING, False, "running", TipState.RECOVERING),
        (RECOVERING, False, "stopped", TipState.RECOVERING),
        (RECOVERING, False, "failed", TipState.RECOVERING),
        (RECOVERING, True, "tool_call_approval_required", TipState.RECOVERING),
        (_tip(status="recovery"), False, "running", TipState.BOUNDARY),
        (LEGACY, True, "idle", TipState.LEGACY),
        (
            _tip(channels=_FLOW_CHANNELS | {"plan"}, pre_run_input=True),
            False,
            "stopped",
            TipState.LEGACY,
        ),
        (
            _tip(channels=frozenset({"__start__"}), pre_run_input=True),
            False,
            "running",
            TipState.RUNNING,
        ),
        (
            _tip(channels=_FLOW_CHANNELS - {"agent_context_limits"}),
            False,
            "running",
            TipState.BOUNDARY,
        ),
        (
            _tip(channels=_FLOW_CHANNELS | {"pregel_tasks"}),
            False,
            "running",
            TipState.BOUNDARY,
        ),
    ],
    ids=[
        "no_checkpoint",
        "nothing_next_is_the_boundary_whatever_rails_says",
        "nothing_next_is_the_boundary",
        "a_stop_at_the_boundary_is_the_boundary",
        "a_failure_at_the_boundary_is_the_boundary",
        "a_turn_rails_says_waits_on_the_user",
        "a_turn_rails_says_is_running",
        "subagents_wait_without_the_engine_knowing_them",
        "a_gate_waits_without_the_engine_knowing_it",
        "a_running_node",
        "the_input_checkpoint_at_the_tip_is_a_run_in_progress",
        "a_turn_rails_says_stopped",
        "a_stop_ends_what_the_turn_waited_for",
        "a_turn_stopped_before_its_first_node",
        "a_turn_rails_says_failed",
        "a_turn_that_failed_before_its_first_node",
        "a_status_the_checkpoint_does_not_say_leaves_it_to_rails",
        "a_recovery_rails_says_is_running",
        "a_recovery_the_user_stopped",
        "a_recovery_that_failed",
        "a_recovery_rails_says_waits_on_the_user",
        "nothing_next_is_the_boundary_whatever_the_status",
        "a_channel_only_legacy_chat_declares_is_legacy",
        "legacy_outranks_a_stop",
        "the_first_turn_input_checkpoint_stores_only_langgraph_channels",
        "a_session_from_before_flow_state_gained_a_channel",
        "a_channel_legacy_chat_does_not_declare_is_not_legacy",
    ],
)
def test_classify_tip(tip, waiting_on_user, rails_status, expected):
    assert (
        classify_tip(tip, waiting_on_user=waiting_on_user, rails_status=rails_status)
        == expected
    )


def test_every_tip_state_and_event_has_a_row():
    assert set(_DISPATCH_TABLE) == set(product(TipState, EntryEventKind))


@pytest.mark.parametrize(
    "tip,event,waiting_on_user,rails_status,mode,tip_state",
    [
        (None, MESSAGE, False, "created", EntryMode.START, TipState.NONE),
        (BOUNDARY, MESSAGE, True, "idle", EntryMode.TURN, TipState.BOUNDARY),
        (
            IN_TURN,
            MESSAGE,
            True,
            "tool_call_approval_required",
            EntryMode.RESUME,
            TipState.WAITING,
        ),
        (
            IN_TURN,
            DECISION,
            True,
            "tool_call_approval_required",
            EntryMode.RESUME,
            TipState.WAITING,
        ),
        (
            IN_TURN,
            RECONNECT,
            True,
            "tool_call_approval_required",
            EntryMode.RETRY,
            TipState.WAITING,
        ),
        (IN_TURN, RECONNECT, False, "running", EntryMode.RETRY, TipState.RUNNING),
        (BOUNDARY, PINNED_MESSAGE, False, "idle", EntryMode.TURN, TipState.BOUNDARY),
        (
            IN_TURN,
            PINNED_MESSAGE,
            True,
            "tool_call_approval_required",
            EntryMode.TURN,
            TipState.RUNNING,
        ),
        (
            INPUT_CHECKPOINT,
            PINNED_MESSAGE,
            False,
            "idle",
            EntryMode.TURN,
            TipState.RUNNING,
        ),
        (IN_TURN, MESSAGE, False, "stopped", EntryMode.RECOVER_TURN, TipState.STOPPED),
        (
            INPUT_CHECKPOINT,
            MESSAGE,
            False,
            "stopped",
            EntryMode.RECOVER_TURN,
            TipState.STOPPED,
        ),
        (BOUNDARY, MESSAGE, False, "stopped", EntryMode.TURN, TipState.BOUNDARY),
        (IN_TURN, MESSAGE, False, "failed", EntryMode.RECOVER_TURN, TipState.FAILED),
        (
            INPUT_CHECKPOINT,
            MESSAGE,
            False,
            "failed",
            EntryMode.RECOVER_TURN,
            TipState.FAILED,
        ),
        (IN_TURN, RECONNECT, False, "failed", EntryMode.RETRY, TipState.FAILED),
        (IN_TURN, PINNED_MESSAGE, False, "stopped", EntryMode.TURN, TipState.RUNNING),
    ],
    ids=[
        "first_message_starts",
        "message_at_the_boundary_is_a_turn",
        "message_while_waiting_goes_to_whatever_waits",
        "decision_while_waiting_goes_to_whatever_waits",
        "reconnect_while_waiting_replays",
        "reconnect_while_running_replays",
        "pinned_boundary_takes_a_message_as_a_turn",
        "a_pinned_checkpoint_is_never_waiting",
        "a_pinned_input_checkpoint_takes_a_message_as_a_turn",
        "a_message_after_a_stop_is_a_turn_from_where_it_stopped",
        "a_message_after_a_stop_before_the_first_node_is_a_turn",
        "a_message_after_a_stop_at_the_boundary_is_a_turn",
        "a_message_after_a_failure_is_a_turn_from_where_it_failed",
        "a_message_after_a_failure_before_the_first_node_is_a_turn",
        "a_reconnect_after_a_failure_replays",
        "a_pin_on_a_stopped_session_is_not_where_it_stopped",
    ],
)
def test_classify_entry_accepts(
    tip, event, waiting_on_user, rails_status, mode, tip_state
):
    dispatch = classify_entry(
        tip, event, waiting_on_user=waiting_on_user, rails_status=rails_status
    )

    assert dispatch == EntryDispatch(mode, tip_state)


@pytest.mark.parametrize(
    "tip,event,reason",
    [
        (None, DECISION, "no checkpoints yet"),
        (None, RECONNECT, "no checkpoints yet"),
        (BOUNDARY, DECISION, "decision is stale"),
        (BOUNDARY, RECONNECT, "waiting for your next message"),
        (LEGACY, MESSAGE, LEGACY_SESSION_MESSAGE),
        (LEGACY, DECISION, LEGACY_SESSION_MESSAGE),
        (LEGACY, RECONNECT, LEGACY_SESSION_MESSAGE),
        (LEGACY, PINNED_MESSAGE, LEGACY_SESSION_MESSAGE),
        (
            LEGACY,
            EntryEvent(EntryEventKind.DECISION, pinned=True),
            LEGACY_SESSION_MESSAGE,
        ),
        (
            LEGACY,
            EntryEvent(EntryEventKind.RECONNECT, pinned=True),
            LEGACY_SESSION_MESSAGE,
        ),
        (None, PINNED_MESSAGE, "no checkpoints yet"),
        (
            IN_TURN,
            EntryEvent(EntryEventKind.DECISION, pinned=True),
            "takes a new message",
        ),
        (
            IN_TURN,
            EntryEvent(EntryEventKind.RECONNECT, pinned=True),
            "takes a new message",
        ),
    ],
    ids=[
        "decision_without_checkpoints",
        "reconnect_without_checkpoints",
        "decision_at_the_boundary",
        "reconnect_at_the_boundary",
        "message_on_a_legacy_session",
        "decision_on_a_legacy_session",
        "reconnect_on_a_legacy_session",
        "pinned_message_on_a_legacy_session",
        "pinned_decision_on_a_legacy_session",
        "pinned_reconnect_on_a_legacy_session",
        "pin_without_checkpoints",
        "decision_on_a_pin",
        "reconnect_on_a_pin",
    ],
)
def test_classify_entry_rejects(tip, event, reason):
    dispatch = classify_entry(tip, event, waiting_on_user=True)

    assert dispatch.mode is EntryMode.REJECT
    assert reason in dispatch.reason


@pytest.mark.parametrize(
    "tip",
    [IN_TURN, _tip("chat_agent#tools"), INPUT_CHECKPOINT],
    ids=["at_an_approval", "while_a_tool_ran", "a_run_that_never_started"],
)
def test_a_message_on_a_running_turn_recovers_it(tip):
    """Workhorse's lock keeps an entry out while a run streams, so the turn's run is gone.

    Rails still reports it running when the run ended without telling it, as a dropped connection does.
    """
    dispatch = classify_entry(
        tip, MESSAGE, waiting_on_user=False, rails_status="running"
    )

    assert dispatch == EntryDispatch(EntryMode.RECOVER_TURN, TipState.RUNNING)


@pytest.mark.parametrize(
    "tip",
    [IN_TURN, INPUT_CHECKPOINT],
    ids=["a_turn_in_progress", "a_run_that_never_started"],
)
def test_a_decision_on_a_running_turn_is_stale(tip):
    """The run that would have asked is gone, so nothing paused waits for the answer."""
    dispatch = classify_entry(
        tip, DECISION, waiting_on_user=False, rails_status="running"
    )

    assert dispatch.mode is EntryMode.REJECT
    assert dispatch.tip_state is TipState.RUNNING
    assert "decision is stale" in dispatch.reason


@pytest.mark.parametrize(
    "rails_status,event,reason",
    [
        ("stopped", DECISION, "decision is stale"),
        ("stopped", RECONNECT, "waiting for your next message"),
        ("failed", DECISION, "decision is stale"),
    ],
    ids=[
        "decision_after_a_stop",
        "reconnect_after_a_stop",
        "decision_after_a_failure",
    ],
)
@pytest.mark.parametrize(
    "tip",
    [IN_TURN, INPUT_CHECKPOINT],
    ids=["mid_turn", "before_the_first_node"],
)
def test_a_turn_that_ended_early_takes_a_message_only(tip, rails_status, event, reason):
    """A stop ends what the turn waited for, and a failure left nothing paused to answer."""
    dispatch = classify_entry(
        tip, event, waiting_on_user=False, rails_status=rails_status
    )

    assert dispatch.mode is EntryMode.REJECT
    assert reason in dispatch.reason


_ANY_RAILS_STATUS = pytest.mark.parametrize(
    "rails_status",
    ["running", "stopped", "failed", "tool_call_approval_required", None],
)


@_ANY_RAILS_STATUS
def test_a_message_recovers_a_recovery_that_ended_whatever_rails_says(rails_status):
    """The checkpoint says a recovery is under way, and a status Rails reports can be stale."""
    dispatch = classify_entry(
        RECOVERING,
        MESSAGE,
        waiting_on_user=rails_status == "tool_call_approval_required",
        rails_status=rails_status,
    )

    assert dispatch == EntryDispatch(EntryMode.RECOVER_TURN, TipState.RECOVERING)


@_ANY_RAILS_STATUS
@pytest.mark.parametrize(
    "event,reason",
    [
        (DECISION, "decision is stale"),
        (RECONNECT, "waiting for your next message"),
    ],
    ids=["a_decision_is_stale", "a_reconnect_asks_for_a_message"],
)
def test_a_recovery_that_ended_rejects_anything_but_a_message(
    rails_status, event, reason
):
    """A reconnect would replay the recovery without the message it was for, which only its run's inbox held."""
    dispatch = classify_entry(
        RECOVERING,
        event,
        waiting_on_user=rails_status == "tool_call_approval_required",
        rails_status=rails_status,
    )

    assert dispatch.mode is EntryMode.REJECT
    assert dispatch.tip_state is TipState.RECOVERING
    assert reason in dispatch.reason


def test_a_reject_is_an_invalid_request_not_a_failure():
    assert issubclass(EntryRejectedException, InvalidRequestException)
