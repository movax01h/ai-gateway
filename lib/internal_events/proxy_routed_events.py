"""Internal events that go only through the events proxy, per environment."""

__all__ = ["PROXY_ROUTED_EVENTS", "proxy_routed_events_for"]

PROXY_ROUTED_EVENTS: dict[str, frozenset[str]] = {
    "staging": frozenset({"request_duo_classic_chat", "request_documentation_search"}),
    "production": frozenset({"request_duo_classic_chat"}),
}


def proxy_routed_events_for(environment: str) -> frozenset[str]:
    """Return the events routed only through the events proxy in an environment.

    An environment that is not listed returns an empty set, so nothing is routed. A listed event also needs internal
    events and the events sidecar enabled to be routed.

    Args:
        environment: The value of ``AIGW_ENVIRONMENT``, for example ``staging`` or ``production``.

    Returns:
        The names of the routed internal events.
    """
    return PROXY_ROUTED_EVENTS.get(environment, frozenset())
