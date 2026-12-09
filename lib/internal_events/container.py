from dependency_injector import containers, providers

from lib.internal_events.client import InternalEventsClient
from lib.internal_events.proxy_routed_events import proxy_routed_events_for
from lib.unified_events.service import UnifiedEventService

__all__ = [
    "ContainerInternalEvent",
]


class ContainerInternalEvent(containers.DeclarativeContainer):
    config = providers.Configuration(strict=True)
    environment = providers.Dependency(instance_of=str, default="")

    proxy_routed_events = providers.Callable(proxy_routed_events_for, environment)

    unified_event_service = providers.Singleton(
        UnifiedEventService,
        sidecar_url=config.sidecar_url,
        enabled=config.sidecar_enabled,
        event_names=proxy_routed_events,
    )

    client = providers.Singleton(
        InternalEventsClient,
        enabled=config.enabled,
        batch_size=config.batch_size,
        thread_count=config.thread_count,
        endpoint=config.endpoint,
        app_id=config.app_id,
        namespace=config.namespace,
        api_key=config.api_key,
        unified_event_service=unified_event_service,
        proxy_routed_events=proxy_routed_events,
    )
