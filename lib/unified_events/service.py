import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, cast

import requests
import structlog
from pydantic import ValidationError

from lib.internal_events.ai_context import (
    AI_CONTEXT_SCHEMA,
    MAX_VALUE_LENGTH,
    AIContext,
)
from lib.internal_events.context import (
    EventContext,
    InternalEventAdditionalProperties,
    current_event_context,
    merge_request_url_context,
    pipeline_source_context,
    tracked_internal_events,
)
from lib.unified_events.context import DeploymentType, EventConstructContext, Realm
from lib.unified_events.metrics import (
    NO_REASON,
    UNIFIED_EVENTS_COUNTER,
    ProxyRoutedFallbackReason,
    UnifiedEventOutcome,
    initialize_series,
)

__all__ = ["UnifiedEventService"]


# Used when the X-Gitlab-Deployment-Type header is missing (GitLab < 18.6).
_DEPLOYMENT_TYPE_BY_REALM: Dict[str, DeploymentType] = {
    "self-managed": "self-managed",
    "saas": ".com",
    # GitLab sends realm only as saas or self-managed, so Dedicated < 18.6 maps to
    # self-managed. This row only covers a dedicated realm, should one be sent.
    "dedicated": "dedicated",
}


class UnifiedEventService:
    """Sends events with the unified event construct to the events sidecar."""

    DEFAULT_SIDECAR_URL = "http://localhost:8130"
    ENDPOINT_PATH = "/v1/events"
    DRAIN_PATH = "/v1/drain"
    REQUEST_TIMEOUT = (5.0, 10.0)  # requests' (connect, read) timeouts, in seconds
    SHUTDOWN_FLUSH_TIMEOUT = 2.0
    SHUTDOWN_DRAIN_TIMEOUT = 3.0
    MAX_SE_FIELD_LENGTH = 255
    MAX_PENDING_EVENTS = 1000
    STANDARD_FIELD_KWARGS = frozenset(EventContext.model_fields) - {
        "extra",
        "context_generated_at",
        "billing_subject_id",
        "billing_subject_global_user_id",
    }

    def __init__(
        self,
        sidecar_url: str = DEFAULT_SIDECAR_URL,
        enabled: bool = False,
        event_names: Iterable[str] = (),
    ) -> None:
        """Create the service.

        Args:
            sidecar_url: Base URL of the events sidecar.
            enabled: Whether the events sidecar is enabled.
            event_names: Events whose ``unified_events_total`` series start at 0, so their first failure shows as an
                increase.
        """
        self._sidecar_url = sidecar_url
        self._enabled = enabled
        if enabled:
            initialize_series(event_names)
        self._logger = structlog.stdlib.get_logger("unified_event_service")
        self._session = requests.Session()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="unified_events"
        )
        self._pending = threading.BoundedSemaphore(self.MAX_PENDING_EVENTS)
        self._shutting_down = False

    @property
    def enabled(self) -> bool:
        """Whether the events sidecar is enabled."""
        return self._enabled

    def record_fallback(
        self, event_name: str, reason: ProxyRoutedFallbackReason
    ) -> None:
        """Count a routed event that was not queued and went through the SDK."""
        self._count(event_name, UnifiedEventOutcome.FALLBACK, reason)

    def track(
        self,
        event_name: str,
        additional_properties: Optional[InternalEventAdditionalProperties] = None,
        category: Optional[str] = "default_category",
        **kwargs: Any,
    ) -> Optional[ProxyRoutedFallbackReason]:
        """Track an event by POSTing it to the events sidecar.

        Never raises: a failure here must not fail the request being tracked. The send outcome of every submitted
        event is counted in ``unified_events_total``.

        Returns:
            None if the event was submitted to the executor. Otherwise why it
            was not (disabled, validation failed, too many sends pending, or
            anything raised before the submit). Callers
            use a reason to fall back to another path, so one must never be
            returned after a submit.
        """
        if not self._enabled or self._shutting_down:
            return ProxyRoutedFallbackReason.NOT_QUEUED

        try:
            reason = self._track(event_name, additional_properties, category, **kwargs)
        except Exception as e:
            self._logger.error(
                "Failed to track unified event",
                event_name=event_name,
                error=str(e),
            )
            return ProxyRoutedFallbackReason.NOT_QUEUED

        if reason is None:
            try:
                tracked_internal_events.get().add(event_name)
            except Exception as e:
                self._logger.error(
                    "Failed to record tracked unified event",
                    event_name=event_name,
                    error=str(e),
                )
        return reason

    def shutdown(self) -> None:
        """Flush queued events and drain the proxy before the process exits.

        Stops accepting new events, waits up to ``SHUTDOWN_FLUSH_TIMEOUT`` for
        already-queued posts to reach the proxy, then asks the proxy to deliver
        everything it has accepted via ``POST /v1/drain`` within
        ``SHUTDOWN_DRAIN_TIMEOUT``. Both bounds stay well inside the platform's
        shutdown grace period. Best-effort: it never raises and is a no-op when
        the service is disabled, so a slow or failing proxy cannot hold up or
        break shutdown. The HTTP session is closed only after a complete flush:
        after a flush timeout a worker thread may still be sending on it.
        """
        if not self._enabled or self._shutting_down:
            return

        self._shutting_down = True
        self._logger.info("Shutting down unified event service, flushing queued events")

        flushed = self._flush_pending(self.SHUTDOWN_FLUSH_TIMEOUT)
        if not flushed:
            self._logger.warning(
                "Unified events did not flush before the shutdown timeout",
                timeout=self.SHUTDOWN_FLUSH_TIMEOUT,
            )

        self._drain_proxy(self.SHUTDOWN_DRAIN_TIMEOUT)

        if not flushed:
            return

        try:
            self._session.close()
        except Exception as e:
            self._logger.warning("Failed to close unified event session", error=str(e))

    def _track(
        self,
        event_name: str,
        additional_properties: Optional[InternalEventAdditionalProperties],
        category: Optional[str],
        **kwargs: Any,
    ) -> Optional[ProxyRoutedFallbackReason]:
        if additional_properties is None:
            additional_properties = InternalEventAdditionalProperties()

        overrides = {k: v for k, v in kwargs.items() if k in self.STANDARD_FIELD_KWARGS}
        context: EventContext = current_event_context.get().model_copy(update=overrides)
        extra = {
            **(context.extra or {}),
            **{k: v for k, v in kwargs.items() if k not in overrides},
            **additional_properties.extra,
        }
        mr_url = merge_request_url_context.get(None)
        if mr_url:
            extra["merge_request_url"] = mr_url
        p_source = pipeline_source_context.get(None)
        if p_source:
            extra["pipeline_source"] = p_source

        session_id = additional_properties.value
        event_property = _truncate(
            additional_properties.property, self.MAX_SE_FIELD_LENGTH
        )

        ai_context = AIContext(
            session_id=str(session_id) if session_id is not None else None,
            workflow_id=extra.get("workflow_id"),
            flow_type=extra.get("workflow_type"),
            agent_name=extra.get("agent_name"),
            input_tokens=context.input_tokens,
            output_tokens=context.output_tokens,
            total_tokens=context.total_tokens,
            ephemeral_5m_input_tokens=extra.get("ephemeral_5m_input_tokens"),
            ephemeral_1h_input_tokens=extra.get("ephemeral_1h_input_tokens"),
            cache_read=extra.get("cache_read"),
            cache_creation=extra.get("cache_creation"),
        )

        event_construct = self._build_event_construct(event_name, context, extra)
        if event_construct is None:
            return ProxyRoutedFallbackReason.INVALID

        body = event_construct.model_dump(exclude_none=True)
        body["category"] = _truncate(
            category or "default_category", self.MAX_SE_FIELD_LENGTH
        )
        if additional_properties.label is not None:
            body["label"] = _truncate(
                additional_properties.label, self.MAX_SE_FIELD_LENGTH
            )
        if event_property is not None:
            body["property"] = event_property
        if additional_properties.value is not None:
            body["value"] = additional_properties.value
        body["contexts"] = [
            {"schema": AI_CONTEXT_SCHEMA, "data": asdict(ai_context)},
        ]

        if not self._pending.acquire(blocking=False):
            self._logger.error(
                "Dropped unified event, too many pending sidecar requests",
                event_name=event_name,
                max_pending=self.MAX_PENDING_EVENTS,
            )
            return ProxyRoutedFallbackReason.QUEUE_FULL

        try:
            self._logger.info("Tracking unified event", event_name=event_name)
            self._executor.submit(self._post_event, event_name, body)
        except Exception:
            self._pending.release()
            raise
        return None

    def _post_event(self, event_name: str, body: Dict[str, Any]) -> None:
        try:
            self._send(event_name, body)
        except Exception as e:
            self._logger.error(
                "Failed to send unified event to sidecar",
                event_name=event_name,
                error=str(e),
            )
            self._count(event_name, UnifiedEventOutcome.DROPPED)
        finally:
            self._pending.release()

    @staticmethod
    def _count(
        event_name: str,
        outcome: UnifiedEventOutcome,
        reason: str = NO_REASON,
    ) -> None:
        try:
            UNIFIED_EVENTS_COUNTER.labels(
                event_name=event_name, outcome=outcome, reason=reason
            ).inc()
        except Exception as e:
            structlog.stdlib.get_logger("unified_event_service").warning(
                "Failed to record unified event metric",
                event_name=event_name,
                outcome=str(outcome),
                reason=str(reason),
                error=str(e),
            )

    def _send(self, event_name: str, body: Dict[str, Any]) -> None:
        url = f"{self._sidecar_url}{self.ENDPOINT_PATH}"
        response = self._session.post(url, json=body, timeout=self.REQUEST_TIMEOUT)

        if response.status_code == 202:
            self._logger.info(
                "Unified event accepted by sidecar",
                event_name=event_name,
                event_id=body.get("event_id"),
            )
            self._count(event_name, UnifiedEventOutcome.ACCEPTED)
        else:
            self._logger.error(
                "Unified event rejected by sidecar",
                event_name=event_name,
                event_id=body.get("event_id"),
                status_code=response.status_code,
                response_body=_truncate(response.text),
            )
            self._count(event_name, UnifiedEventOutcome.REJECTED)

    def _flush_pending(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for queued posts to finish.

        Runs the executor's blocking shutdown on a helper thread so the wait is bounded. Returns True once every queued
        post has run, or False when the timeout is reached first.
        """
        finished = threading.Event()

        def _await_executor() -> None:
            self._executor.shutdown(wait=True)
            finished.set()

        waiter = threading.Thread(
            target=_await_executor, name="unified_events_shutdown", daemon=True
        )
        waiter.start()
        return finished.wait(timeout)

    def _drain_proxy(self, timeout: float) -> None:
        """Ask the proxy to deliver everything it has accepted.

        The proxy answers ``204`` once nothing is buffered or in flight, or ``503`` if it does not go quiet within its
        own ``GITLAB_EVENTS_DRAIN_TIMEOUT``. A client-side timeout (this bound firing first), a ``503``, any other
        request error, and any other status are each logged as their own outcome and swallowed, so a slow or failing
        proxy never breaks shutdown.
        """
        url = f"{self._sidecar_url}{self.DRAIN_PATH}"
        try:
            response = self._session.post(url, timeout=timeout)
        except requests.Timeout:
            self._logger.warning(
                "Timed out waiting for the sidecar to drain unified events",
                timeout=timeout,
            )
            return
        except requests.RequestException as e:
            self._logger.warning(
                "Failed to drain unified events from sidecar", error=str(e)
            )
            return

        if response.status_code == 204:
            self._logger.info("Unified events drained by sidecar")
        elif response.status_code == 503:
            self._logger.warning(
                "Sidecar did not drain unified events in time", status_code=503
            )
        else:
            self._logger.warning(
                "Sidecar returned an unexpected status draining unified events",
                status_code=response.status_code,
            )

    def _build_event_construct(
        self,
        event_name: str,
        context: EventContext,
        metadata: Dict[str, Any],
    ) -> Optional[EventConstructContext]:
        """Build the event_construct from the current event context."""
        try:
            return EventConstructContext(
                event_id=str(uuid.uuid4()),
                event_type=event_name,
                timestamp=datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
                environment=context.environment or "development",
                source=context.source,
                correlation_id=context.correlation_id,
                global_user_id=context.global_user_id,
                user_id=context.user_id,
                user_type=context.user_type,
                is_gitlab_team_member=context.is_gitlab_team_member,
                # GitLab sends X-Gitlab-Deployment-Type only from 18.6, so older
                # instances fall back to realm. Events with instance_version < 18.6
                # carry a realm-derived deployment_type.
                deployment_type=cast(
                    Optional[DeploymentType],
                    context.deployment_type
                    or _DEPLOYMENT_TYPE_BY_REALM.get(context.realm or ""),
                ),
                realm=cast(Optional[Realm], context.realm),
                instance_id=context.instance_id,
                unique_instance_id=context.unique_instance_id or None,
                host_name=context.host_name,
                instance_version=context.instance_version,
                client_type=context.client_type,
                client_name=context.client_name,
                client_version=context.client_version,
                interface=context.interface,
                organization_id=context.organization_id,
                root_namespace_id=context.ultimate_parent_namespace_id,
                namespace_id=context.namespace_id,
                project_id=context.project_id,
                feature_enablement_type=context.feature_enablement_type,
                feature_enabled_by_namespace_ids=context.feature_enabled_by_namespace_ids,
                plan=context.plan,
                model_engine=context.model_engine,
                model_name=context.model_name,
                model_provider=context.model_provider,
                input_tokens=context.input_tokens,
                output_tokens=context.output_tokens,
                total_tokens=context.total_tokens,
                metadata=metadata,
            )
        except ValidationError as e:
            self._logger.error(
                "Failed to build event construct, dropping event",
                event_name=event_name,
                error=str(e),
            )
            return None


def _truncate(value: str | None, max_length: int = MAX_VALUE_LENGTH) -> str | None:
    if value and len(value) > max_length:
        return value[: max_length - 3] + "..."
    return value
