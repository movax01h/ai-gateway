from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

import requests
import structlog
from pydantic import SecretStr
from snowplow_tracker import SelfDescribingJson, StructuredEvent, Tracker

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
from lib.snowplow import LoggingAsyncEmitter, set_bearer_token
from lib.unified_events.metrics import ProxyRoutedFallbackReason

if TYPE_CHECKING:
    from lib.unified_events.service import UnifiedEventService

__all__ = ["InternalEventsClient"]


class InternalEventsClient:
    """Client to handle internal events using SnowplowClient."""

    STANDARD_CONTEXT_SCHEMA = "iglu:com.gitlab/gitlab_standard/jsonschema/1-1-8"
    REQUEST_TIMEOUT = (5.0, 10.0)
    # iglu ai_context 1-0-2 constraints on the flow-registry identity fields.
    ITEM_VERSION_MAX_LENGTH = 32
    FLOW_NAME_MAX_LENGTH = 64
    VALID_ITEM_SCHEMA_VERSIONS = frozenset({"experimental", "v1"})

    def __init__(
        self,
        enabled: bool,
        endpoint: str,
        app_id: str,
        namespace: str,
        batch_size: int,
        thread_count: int,
        api_key: Optional[SecretStr] = None,
        unified_event_service: Optional["UnifiedEventService"] = None,
        proxy_routed_events: Iterable[str] = (),
    ) -> None:
        self._logger = structlog.stdlib.get_logger("internal_events_client")
        self.enabled = enabled
        self._unified_event_service = unified_event_service
        self._proxy_routed_events = frozenset(proxy_routed_events)

        if self._proxy_routed_events:
            routed = sorted(self._proxy_routed_events)
            sidecar_enabled = (
                unified_event_service is not None and unified_event_service.enabled
            )
            if not enabled:
                log = self._logger.warning if sidecar_enabled else self._logger.info
                log(
                    "proxy_routed_events is set but internal events are disabled, "
                    "so no events are sent",
                    proxy_routed_events=routed,
                )
            elif not sidecar_enabled:
                self._logger.info(
                    "proxy_routed_events is set but the events sidecar is disabled, "
                    "so events still go through Snowplow",
                    proxy_routed_events=routed,
                )
            else:
                self._logger.info(
                    "Events routed only through the events proxy",
                    proxy_routed_events=routed,
                )

        if enabled:
            self._session = requests.Session()
            set_bearer_token(self._session, api_key)
            self._emitter = LoggingAsyncEmitter(
                logger=self._logger,
                batch_size=batch_size,
                thread_count=thread_count,
                endpoint=endpoint,
                on_success=self._on_success,
                on_failure=self._on_failure,
                request_timeout=self.REQUEST_TIMEOUT,
                session=self._session,
            )

            self.snowplow_tracker = Tracker(
                app_id=app_id,
                namespace=namespace,
                emitters=[self._emitter],
            )

    def _get_emitter_stats(self) -> Tuple[int, int]:
        if not self.enabled:
            return -1, -1
        try:
            queue_size = self._emitter.queue.qsize()
        except AttributeError:
            queue_size = -1
        try:
            buffer_size = self._emitter.event_store.size()
        except AttributeError:
            buffer_size = -1
        return queue_size, buffer_size

    def shutdown(self) -> None:
        if not self.enabled:
            return

        queue_size, buffer_size = self._get_emitter_stats()
        self._logger.info(
            "Shutting down internal events client, flushing remaining events",
            emitter_queue_size=queue_size,
            emitter_buffer_size=buffer_size,
        )
        self.snowplow_tracker.flush(is_async=True)
        queue_size, buffer_size = self._get_emitter_stats()
        self._session.close()
        self._logger.info(
            "Internal events client shutdown complete",
            emitter_queue_size=queue_size,
            emitter_buffer_size=buffer_size,
        )

    def _on_success(self, sent_events: List[Dict[str, Any]]) -> None:
        self._logger.info(
            "Successfully sent internal events",
            sent_count=len(sent_events),
        )

        for event in sent_events:
            self._log_event(event, success=True)

    def _on_failure(
        self, succeeded_count: int, failed_events: List[Dict[str, Any]]
    ) -> None:
        self._logger.warning(
            "Failed to track internal events",
            succeeded_count=succeeded_count,
            failed_count=len(failed_events),
        )

        for event in failed_events:
            self._log_event(event, success=False)

    def _log_event(self, event_payload: Dict[str, Any], success: bool) -> None:
        log_method = self._logger.info if success else self._logger.error
        message = (
            "Internal event sent successfully"
            if success
            else "Internal event failed to send"
        )
        log_method(
            message,
            event_name=event_payload.get("se_ac"),
            event_id=event_payload.get("eid"),
            label=event_payload.get("se_la"),
            property=event_payload.get("se_pr"),
        )

    def routes_to_proxy(self, event_name: str) -> bool:
        """Whether the event goes only through the events proxy.

        True when internal events are enabled, the event is in
        ``proxy_routed_events`` and the unified event service is present and
        enabled.
        """
        return (
            self.enabled
            and event_name in self._proxy_routed_events
            and self._unified_event_service is not None
            and self._unified_event_service.enabled
        )

    def track_event(
        self,
        event_name: str,
        additional_properties: Optional[InternalEventAdditionalProperties] = None,
        category: Optional[str] = "default_category",
        ai_context: Optional[AIContext] = None,
        **kwargs,
    ) -> None:
        """Send internal event to Snowplow, or to the events proxy if routed there.

        When internal events are disabled nothing is sent. An event listed in
        ``proxy_routed_events`` goes only through the events proxy (when the
        proxy is enabled). If the proxy does not queue it (validation fails,
        too many sends are pending) or an
        explicit ``ai_context`` is given, it goes through the Snowplow path
        instead. Once queued it is never resent: a failed send is counted, not
        retried, to avoid duplicates.

        Args:
            event_name: The name of the event. It should follow
                <action>_<target_of_action>_<where/when>. Reference:
                https://docs.gitlab.com/ee/development/internal_analytics/internal_event_instrumentation/quick_start.html#defining-event-and-metrics
            additional_properties: Additional properties for the event.
            category: the location where the event happened ideally classname which invoked the event.
            ai_context: Optional explicit AIContext to attach to the event. When provided, its
                ``workflow_id``, ``flow_type``, and ``agent_name`` fields take precedence over
                values extracted from ``extra``/``kwargs``. Token fields (``input_tokens``,
                ``output_tokens``, ``total_tokens``, ``cache_read``, ``cache_creation``,
                ``ephemeral_5m_input_tokens``, ``ephemeral_1h_input_tokens``) on the explicit
                context also take precedence. Passing this parameter is the preferred path for
                new callers; the implicit extraction from ``extra``/``kwargs`` is retained for
                backwards compatibility. It is not forwarded to the events proxy,
                so a routed event with an explicit ``ai_context`` is sent through
                Snowplow instead (counted as ``fallback``).
        """
        if not self.enabled:
            self._logger.debug("Internal events disabled")
            return

        if self.routes_to_proxy(event_name):
            service = self._unified_event_service
            assert service is not None
            reason: Optional[ProxyRoutedFallbackReason]
            if ai_context is not None:
                reason = ProxyRoutedFallbackReason.AI_CONTEXT
            else:
                reason = service.track(
                    event_name, additional_properties, category, **kwargs
                )
                if reason is None:
                    return
            service.record_fallback(event_name, reason)

        self._track_via_sdk(
            event_name, additional_properties, category, ai_context, **kwargs
        )

    def _track_via_sdk(
        self,
        event_name: str,
        additional_properties: Optional[InternalEventAdditionalProperties],
        category: Optional[str],
        ai_context: Optional[AIContext],
        **kwargs,
    ) -> None:
        if additional_properties is None:
            additional_properties = InternalEventAdditionalProperties()

        context: EventContext = current_event_context.get()
        self._logger.info("Tracking internal event", event_name=event_name)
        new_context = {
            **context.model_dump(
                exclude={
                    "user_id",
                    "billing_subject_id",
                    "billing_subject_global_user_id",
                }
            ),
            **kwargs,
        }
        # Merge the request-scoped context extra (e.g. the client-supplied
        # x-gitlab-tracking-context fields, lsp_version) with the per-event
        # extras; per-event keys win on conflict. Build a new dict so the
        # caller's additional_properties.extra is never mutated.
        extra = {**(context.extra or {}), **additional_properties.extra}
        mr_url = merge_request_url_context.get(None)
        if mr_url:
            extra["merge_request_url"] = mr_url
        p_source = pipeline_source_context.get(None)
        if p_source:
            extra["pipeline_source"] = p_source
        new_context["extra"] = extra

        session_id = additional_properties.value
        event_property = self.truncate_string(additional_properties.property)
        resolved_session_id = str(session_id) if session_id is not None else None

        if ai_context is not None:
            resolved_ai_context = AIContext(
                session_id=resolved_session_id,
                workflow_id=ai_context.workflow_id,
                flow_type=ai_context.flow_type,
                agent_name=ai_context.agent_name,
                input_tokens=ai_context.input_tokens,
                output_tokens=ai_context.output_tokens,
                total_tokens=ai_context.total_tokens,
                ephemeral_5m_input_tokens=ai_context.ephemeral_5m_input_tokens,
                ephemeral_1h_input_tokens=ai_context.ephemeral_1h_input_tokens,
                cache_read=ai_context.cache_read,
                cache_creation=ai_context.cache_creation,
            )
        else:
            item_schema_version = extra.get("item_schema_version")
            if item_schema_version not in self.VALID_ITEM_SCHEMA_VERSIONS:
                item_schema_version = None
            resolved_ai_context = AIContext(
                session_id=resolved_session_id,
                workflow_id=extra.get("workflow_id"),
                flow_type=extra.get("workflow_type"),
                agent_name=extra.get("agent_name"),
                flow_name=self.truncate_string(
                    extra.get("flow_name"), max_length=self.FLOW_NAME_MAX_LENGTH
                ),
                item_version=self.truncate_string(
                    extra.get("item_version"), max_length=self.ITEM_VERSION_MAX_LENGTH
                ),
                item_schema_version=item_schema_version,
                input_tokens=new_context.get("input_tokens"),
                output_tokens=new_context.get("output_tokens"),
                total_tokens=new_context.get("total_tokens"),
                ephemeral_5m_input_tokens=extra.get("ephemeral_5m_input_tokens"),
                ephemeral_1h_input_tokens=extra.get("ephemeral_1h_input_tokens"),
                cache_read=extra.get("cache_read"),
                cache_creation=extra.get("cache_creation"),
            )

        self._logger.info(
            "Building AIContext",
            event_name=event_name,
            label=additional_properties.label,
            property=event_property,
            session_id=session_id,
            workflow_id=resolved_ai_context.workflow_id,
            flow_type=resolved_ai_context.flow_type,
            agent_name=resolved_ai_context.agent_name,
            flow_name=resolved_ai_context.flow_name,
            item_version=resolved_ai_context.item_version,
            item_schema_version=resolved_ai_context.item_schema_version,
            input_tokens=resolved_ai_context.input_tokens,
            input_tokens_type=type(resolved_ai_context.input_tokens).__name__,
            output_tokens=resolved_ai_context.output_tokens,
            output_tokens_type=type(resolved_ai_context.output_tokens).__name__,
            total_tokens=resolved_ai_context.total_tokens,
            total_tokens_type=type(resolved_ai_context.total_tokens).__name__,
            ephemeral_5m_input_tokens=resolved_ai_context.ephemeral_5m_input_tokens,
            ephemeral_1h_input_tokens=resolved_ai_context.ephemeral_1h_input_tokens,
            cache_read=resolved_ai_context.cache_read,
            cache_creation=resolved_ai_context.cache_creation,
            explicit_ai_context_provided=ai_context is not None,
        )

        structured_event = StructuredEvent(
            context=[
                SelfDescribingJson(self.STANDARD_CONTEXT_SCHEMA, new_context),
                SelfDescribingJson(AI_CONTEXT_SCHEMA, asdict(resolved_ai_context)),
            ],
            category=category,  # type: ignore[arg-type]
            action=event_name,
            label=additional_properties.label,
            value=additional_properties.value,
            property_=event_property,
        )

        self.snowplow_tracker.track(structured_event)
        try:
            queue_size = self._emitter.queue.qsize()
        except AttributeError:
            queue_size = -1
        try:
            buffer_size = self._emitter.event_store.size()
        except AttributeError:
            buffer_size = -1
        self._logger.info(
            "Successfully called snowplow_tracker.track()",
            event_name=event_name,
            emitter_queue_size=queue_size,
            emitter_buffer_size=buffer_size,
        )
        tracked_internal_events.get().add(event_name)

    def truncate_string(
        self, value: str | None, max_length: int = MAX_VALUE_LENGTH
    ) -> str | None:
        """Truncate a string to max_length, appending '...' if trimmed.

        Args:
            value: The string to truncate, or None. A non-string value (for
                example a client-supplied JSON extra of the wrong type) is
                treated as absent and normalises to None.
            max_length: The maximum length to allow; defaults to
                MAX_VALUE_LENGTH.
        Returns:
            The original string if it is within the length limit or None/empty,
            otherwise the string truncated to max_length characters (including
            the trailing '...'). None when value is not a string.
        """
        if not isinstance(value, str):
            return None
        if len(value) > max_length:
            return value[: max_length - 3] + "..."
        return value
