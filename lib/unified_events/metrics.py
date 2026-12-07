"""Types for events routed only through the events proxy."""

from enum import StrEnum

__all__ = ["ProxyRoutedFallbackReason"]


class ProxyRoutedFallbackReason(StrEnum):
    """Why a routed event went through the Snowplow SDK instead of the proxy."""

    INVALID = "invalid"
    QUEUE_FULL = "queue_full"
    NOT_QUEUED = "not_queued"
