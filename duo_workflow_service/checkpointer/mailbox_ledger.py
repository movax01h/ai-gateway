"""Which mailbox messages each checkpoint save reports to GitLab as consumed.

GitLab consumes the rows a save names in the transaction that stores the checkpoint. The LangGraph ordering this rests
on is in ADR-003 section 4, held by guard tests. It also relies on `GitLabWorkflow` storing only a task's interrupts, so
a resumed step runs its finished tasks again and they park their rows again.
"""

from typing import Any, Callable, Optional, Sequence

from langgraph.checkpoint.base import ERROR, INTERRUPT, RESUME

__all__ = ["MAX_CONSUMED_MESSAGES_PER_SAVE", "MailboxLedger"]

# GitLab refuses a save that names more.
MAX_CONSUMED_MESSAGES_PER_SAVE = 100

# A task with one of these writes didn't finish, so no checkpoint holds what it rendered.
_UNFINISHED_TASK_CHANNELS = frozenset({ERROR, INTERRUPT})
_LOOP_SOURCE = "loop"


def _finished(writes: Sequence[tuple[str, Any]]) -> bool:
    channels = {channel for channel, _ in writes}
    # LangGraph gives a finished task at least one output write (`__no_writes__` if it wrote nothing), and a resume
    # value isn't output.
    return not channels & _UNFINISHED_TASK_CHANNELS and bool(channels - {RESUME})


class MailboxLedger:
    """The rows that finished tasks claimed, from the task's end until GitLab stores a save that names them.

    Every method runs without an `await`, so each call is atomic on the run's event loop.
    """

    def __init__(self) -> None:
        self._rows_claimed_by: Optional[Callable[[str], Sequence[str]]] = None
        # By namespace and the checkpoint the claiming task ran on.
        self._parked: dict[tuple[str, Optional[str]], list[str]] = {}
        # By namespace: named by a save that GitLab didn't confirm, or not named yet.
        self._due: dict[str, list[str]] = {}

    def bind(self, rows_claimed_by: Callable[[str], Sequence[str]]) -> None:
        """Set how the ledger learns which rows a task claimed; until then it parks nothing."""
        self._rows_claimed_by = rows_claimed_by

    def park(
        self,
        checkpoint_ns: str,
        checkpoint_id: Optional[str],
        task_id: str,
        writes: Sequence[tuple[str, Any]],
    ) -> None:
        """Park the rows a finished task claimed under the checkpoint it ran on.

        Call it before `aput_writes` awaits anything. After an `await`, the save of the checkpoint that holds the
        task's render can start first and name nothing.
        """
        if self._rows_claimed_by is None or not _finished(writes):
            return
        if claimed := self._rows_claimed_by(task_id):
            self._parked.setdefault((checkpoint_ns, checkpoint_id), []).extend(claimed)

    def due(
        self,
        checkpoint_ns: str,
        parent_checkpoint_id: Optional[str],
        source: Optional[str],
    ) -> list[str]:
        """The rows a save built on `parent_checkpoint_id` names, oldest first, at most the cap; the rest stay due.

        Only a loop save names rows. Any other save, such as a state update, lacks the writes of the step that ran on
        its parent, so naming a row there would consume a message no checkpoint holds.
        """
        if source != _LOOP_SOURCE:
            return []
        parked = self._parked.pop((checkpoint_ns, parent_checkpoint_id), None)
        if parked:
            self._due.setdefault(checkpoint_ns, []).extend(parked)
        due = dict.fromkeys(self._due.get(checkpoint_ns, ()))
        return list(due)[:MAX_CONSUMED_MESSAGES_PER_SAVE]

    def settle(self, checkpoint_ns: str, row_ids: Sequence[str]) -> None:
        """Forget the rows of a save that GitLab stored."""
        if not row_ids:
            return
        stored = set(row_ids)
        still_due = [
            row for row in self._due.get(checkpoint_ns, ()) if row not in stored
        ]
        if still_due:
            self._due[checkpoint_ns] = still_due
        else:
            self._due.pop(checkpoint_ns, None)
