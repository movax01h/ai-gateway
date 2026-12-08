from unittest.mock import patch

import pytest
from prometheus_client import REGISTRY

from lib.internal_events import ContainerInternalEvent

_ENABLED = {"enabled": True, "endpoint": "http://127.0.0.1:9"}
_ROUTED = {"staging": frozenset({"request_duo_classic_chat"})}


@pytest.fixture(name="routed_events", autouse=True)
def routed_events_fixture():
    with patch.dict(
        "lib.internal_events.proxy_routed_events.PROXY_ROUTED_EVENTS",
        _ROUTED,
        clear=True,
    ):
        yield


def _container(environment="staging", **overrides):
    container = ContainerInternalEvent(environment=environment)
    container.config.from_dict(
        {
            "enabled": False,
            "batch_size": 1,
            "thread_count": 1,
            "endpoint": None,
            "app_id": "app",
            "namespace": "gl",
            "api_key": None,
            "sidecar_enabled": True,
            "sidecar_url": "http://localhost:8130",
            **overrides,
        }
    )
    return container


def test_client_receives_the_service_and_routed_events():
    container = _container(**_ENABLED)

    client = container.client()

    assert client._unified_event_service is container.unified_event_service()
    assert client.routes_to_proxy("request_duo_classic_chat")
    assert not client.routes_to_proxy("other_event")


def test_other_environment_routes_nothing():
    client = _container(environment="production", **_ENABLED).client()

    assert not client.routes_to_proxy("request_duo_classic_chat")


def test_environment_defaults_to_routing_nothing():
    container = ContainerInternalEvent()
    container.config.from_dict(_container(**_ENABLED).config())

    assert not container.client().routes_to_proxy("request_duo_classic_chat")


def test_routing_is_inactive_when_the_sidecar_is_disabled():
    container = _container(**_ENABLED, sidecar_enabled=False)

    assert not container.client().routes_to_proxy("request_duo_classic_chat")


def test_routing_is_inactive_when_internal_events_are_disabled():
    container = _container()

    assert not container.client().routes_to_proxy("request_duo_classic_chat")


def test_routed_event_series_start_at_zero_when_the_service_is_built():
    routed = {"staging": frozenset({"container_zero_event"})}
    with patch.dict(
        "lib.internal_events.proxy_routed_events.PROXY_ROUTED_EVENTS",
        routed,
        clear=True,
    ):
        _container().unified_event_service()

    assert (
        REGISTRY.get_sample_value(
            "unified_events_total",
            {
                "event_name": "container_zero_event",
                "outcome": "dropped",
                "reason": "none",
            },
        )
        == 0
    )
