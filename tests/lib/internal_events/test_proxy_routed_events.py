from pathlib import Path

import pytest

from lib.internal_events.proxy_routed_events import (
    PROXY_ROUTED_EVENTS,
    proxy_routed_events_for,
)

_EVENTS_DIR = Path(__file__).parents[3] / "config" / "events"


def test_every_routed_event_is_a_defined_internal_event():
    defined = {path.stem for path in _EVENTS_DIR.glob("*.yml")}
    assert defined

    for environment, events in PROXY_ROUTED_EVENTS.items():
        assert events <= defined, f"unknown events for {environment}"


def test_production_routes_only_events_routed_on_staging():
    assert PROXY_ROUTED_EVENTS["production"] <= PROXY_ROUTED_EVENTS["staging"]


@pytest.mark.parametrize("environment", ["development", "staging-ref", ""])
def test_unlisted_environment_routes_nothing(environment):
    assert proxy_routed_events_for(environment) == frozenset()


@pytest.mark.parametrize("environment", sorted(PROXY_ROUTED_EVENTS))
def test_listed_environment_returns_its_events(environment):
    assert proxy_routed_events_for(environment) == PROXY_ROUTED_EVENTS[environment]
