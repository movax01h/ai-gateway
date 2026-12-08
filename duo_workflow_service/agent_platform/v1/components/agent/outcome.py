"""How a subagent's last delegation ended, which its agent reads to tell that a new delegation starts.

A subagent bound to a supervisor writes it next to its ``final_answer``, and its supervisor reads it when the subagent
hands back. The agent clears it when it renders a delegation, so an outcome in state means the delegation that wrote it
is over and the next entry into the agent starts a new one. A subagent a supervisor dispatches as a run of its own
writes it in that run's state. Each run is one delegation, so nothing outside the run reads it there.

Only a subagent whose prompt renders messages writes it, and only in a run with an inbox, so a session that delivers its
input as it did before the inbox never stores one.
"""

from enum import StrEnum

__all__ = ["SubagentOutcome"]


class SubagentOutcome(StrEnum):
    """How a delegation to a subagent ended."""

    ANSWERED = "answered"
    """The subagent gave its final answer."""

    INTERRUPTED = "interrupted"
    """The turn was recovered before the subagent answered."""

    UNDELIVERED = "undelivered"
    """A delegation started and the subagent's agent had nothing to claim or to read from its goal, so the task never
    reached the model."""
