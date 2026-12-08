"""Prometheus metrics for events sent to the events proxy."""

from enum import StrEnum
from typing import Iterable

from prometheus_client import Counter

__all__ = [
    "NO_REASON",
    "UNIFIED_EVENTS_COUNTER",
    "ProxyRoutedFallbackReason",
    "UnifiedEventOutcome",
    "initialize_series",
]

NO_REASON = "none"


class UnifiedEventOutcome(StrEnum):
    """What happened to an event handed to the events proxy.

    Keep this set bounded: it is used as a Prometheus label value.
    """

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DROPPED = "dropped"
    FALLBACK = "fallback"


class ProxyRoutedFallbackReason(StrEnum):
    """Why a routed event went through the Snowplow SDK instead of the proxy.

    Keep this set bounded: it is used as a Prometheus label value.
    """

    AI_CONTEXT = "ai_context"
    INVALID = "invalid"
    QUEUE_FULL = "queue_full"
    NOT_QUEUED = "not_queued"


UNIFIED_EVENTS_COUNTER = Counter(
    "unified_events_total",
    "Count of events sent to the events proxy, by outcome",
    ["event_name", "outcome", "reason"],
)


def initialize_series(event_names: Iterable[str]) -> None:
    """Create every series of the given events at 0.

    A counter series only exists after its first increment. Without this, the first ``dropped`` or ``rejected`` event
    of a name would show as a new series and not as an increase.

    Args:
        event_names: Names of the events whose series are created.
    """
    for event_name in event_names:
        for outcome in (
            UnifiedEventOutcome.ACCEPTED,
            UnifiedEventOutcome.REJECTED,
            UnifiedEventOutcome.DROPPED,
        ):
            UNIFIED_EVENTS_COUNTER.labels(
                event_name=event_name, outcome=outcome, reason=NO_REASON
            )
        for reason in ProxyRoutedFallbackReason:
            UNIFIED_EVENTS_COUNTER.labels(
                event_name=event_name,
                outcome=UnifiedEventOutcome.FALLBACK,
                reason=reason,
            )
