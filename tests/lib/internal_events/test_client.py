"""Tests for InternalEventsClient AIContext extraction."""

import threading
from unittest.mock import Mock, patch

import pytest
import requests
from prometheus_client import REGISTRY
from pydantic import SecretStr

from lib.internal_events.ai_context import (
    AI_CONTEXT_SCHEMA,
    MAX_VALUE_LENGTH,
    AIContext,
)
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.context import (
    EventContext,
    InternalEventAdditionalProperties,
    current_event_context,
    merge_request_url_context,
    pipeline_source_context,
    tracked_internal_events,
)
from lib.unified_events.metrics import ProxyRoutedFallbackReason
from lib.unified_events.service import UnifiedEventService


def _find_ai_context(structured_event):
    """Extract ai_context data from a structured event's context list.

    Args:
        structured_event: The Snowplow structured event object.

    Returns:
        The ai_context data dict, or None if not found.
    """
    for ctx in structured_event.context:
        if ctx.schema == AI_CONTEXT_SCHEMA:
            return ctx.data
    return None


class TestInternalEventsClientAIContext:
    """Test InternalEventsClient AIContext extraction from extra."""

    @pytest.fixture
    def mock_tracker(self):
        """Create a mock Snowplow tracker."""
        return Mock()

    @pytest.fixture
    def client(self, mock_tracker):
        """Create a client with mocked dependencies."""
        with (
            patch("lib.internal_events.client.requests.Session"),
            patch("lib.internal_events.client.LoggingAsyncEmitter"),
            patch("lib.internal_events.client.Tracker") as tracker_class,
        ):
            tracker_class.return_value = mock_tracker
            client = InternalEventsClient(
                enabled=True,
                endpoint="https://test.endpoint.com",
                app_id="test_app",
                namespace="test_namespace",
                batch_size=1,
                thread_count=1,
            )
            yield client

    @pytest.mark.parametrize(
        "cache_creation_value,expected_cache_creation",
        [
            pytest.param(20, 20, id="extracts_cache_creation_value"),
            pytest.param(None, None, id="handles_missing_cache_creation"),
            pytest.param(0, 0, id="handles_zero_cache_creation"),
        ],
    )
    def test_track_event_cache_creation_extraction(
        self, client, mock_tracker, cache_creation_value, expected_cache_creation
    ):
        """Verify cache_creation is correctly extracted from extra to AIContext."""
        current_event_context.set(EventContext())

        additional_properties_kwargs = {
            "label": "cache_details",
            "cache_read": 10,
        }
        if cache_creation_value is not None:
            additional_properties_kwargs["cache_creation"] = cache_creation_value

        additional_properties = InternalEventAdditionalProperties(
            **additional_properties_kwargs
        )

        client.track_event(
            "test_token_usage_event",
            additional_properties=additional_properties,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )

        mock_tracker.track.assert_called_once()
        call_args = mock_tracker.track.call_args
        structured_event = call_args[0][0]

        ai_context_json = _find_ai_context(structured_event)
        assert ai_context_json is not None, "AIContext not found in structured event"
        assert ai_context_json["cache_creation"] == expected_cache_creation
        assert ai_context_json["cache_read"] == 10

    def test_track_event_extracts_all_cache_fields_to_ai_context(
        self, client, mock_tracker
    ):
        """Verify all cache-related fields are extracted from extra to AIContext."""
        current_event_context.set(EventContext())

        additional_properties = InternalEventAdditionalProperties(
            label="cache_details",
            cache_read=10,
            cache_creation=20,
            ephemeral_5m_input_tokens=5,
            ephemeral_1h_input_tokens=15,
        )

        client.track_event(
            "test_token_usage_event",
            additional_properties=additional_properties,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )

        mock_tracker.track.assert_called_once()
        call_args = mock_tracker.track.call_args
        structured_event = call_args[0][0]

        ai_context_json = _find_ai_context(structured_event)
        assert ai_context_json is not None, "AIContext not found in structured event"
        assert ai_context_json["cache_creation"] == 20
        assert ai_context_json["cache_read"] == 10
        assert ai_context_json["ephemeral_5m_input_tokens"] == 5
        assert ai_context_json["ephemeral_1h_input_tokens"] == 15

    @pytest.mark.parametrize("billing_id", [None, "billing-user-87"])
    def test_track_event_standard_context_field_routing(
        self, client, mock_tracker, billing_id
    ):
        """The gitlab_standard payload defines `user_type` but not `subject_type`.

        `user_type` must be present (sourced from EventContext); `subject_type`
        must be absent (it is billing-only and lives on a dedicated ContextVar).
        """
        current_event_context.set(
            EventContext(
                user_type="service_account",
                billing_subject_id=billing_id,
                billing_subject_global_user_id=billing_id,
            )
        )

        client.track_event("some_event")

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]

        standard_context = next(
            ctx
            for ctx in structured_event.context
            if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
        )
        assert standard_context.data["user_type"] == "service_account"
        assert "subject_type" not in standard_context.data
        assert not any(k.startswith("billing_subject") for k in standard_context.data)

    def test_track_event_forwards_context_extra_into_emitted_payload(
        self, client, mock_tracker
    ):
        """The request-scoped EventContext.extra (e.g. the client-supplied x-gitlab-tracking-context fields parsed by
        the middleware/interceptor) must reach the emitted gitlab_standard payload, merged with the per-event extras —
        per-event keys win on conflict."""
        current_event_context.set(
            EventContext(
                extra={
                    "distribution": "glab",
                    "execution_environment": "gitlab_ci",
                    "lsp_version": "9.6.0",
                    "shared_key": "from_context",
                }
            )
        )
        additional_properties = InternalEventAdditionalProperties(
            label="test-label",
            workflow_id="123",
            shared_key="from_event",
        )

        client.track_event("some_event", additional_properties=additional_properties)

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        standard_context = next(
            ctx
            for ctx in structured_event.context
            if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
        )
        assert standard_context.data["extra"] == {
            "distribution": "glab",
            "execution_environment": "gitlab_ci",
            "lsp_version": "9.6.0",
            "workflow_id": "123",
            "shared_key": "from_event",
        }
        # The caller's dict must not be mutated by the merge.
        assert additional_properties.extra == {
            "workflow_id": "123",
            "shared_key": "from_event",
        }

    def test_track_event_emits_item_version_on_ai_context(self, client, mock_tracker):
        """The flow-registry identity fields mirrored into EventContext.extra by merge_event_context_extra (server.py)
        reach the emitted ai_context payload, on the bumped 1-0-2 schema."""
        current_event_context.set(
            EventContext(
                extra={
                    "flow_name": "developer",
                    "item_version": "2.0.0-interactive",
                    "item_schema_version": "v1",
                }
            )
        )

        client.track_event("request_duo_workflow")

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_context_ctx = next(
            ctx for ctx in structured_event.context if ctx.schema == AI_CONTEXT_SCHEMA
        )
        assert ai_context_ctx.schema == "iglu:com.gitlab/ai_context/jsonschema/1-0-2"
        assert ai_context_ctx.data["item_version"] == "2.0.0-interactive"
        assert ai_context_ctx.data["flow_name"] == "developer"
        assert ai_context_ctx.data["item_schema_version"] == "v1"

    def test_track_event_normalizes_poisoned_ai_context_identity_fields(
        self, client, mock_tracker
    ):
        """A client-controlled extra (e.g. from x-gitlab-tracking-context, had it
        not already been filtered upstream) must not produce a Snowplow bad
        event: an out-of-enum item_schema_version is nulled, an oversized
        item_version is truncated to the schema's 32-char maxLength, and a
        non-string value is treated as absent."""
        current_event_context.set(
            EventContext(
                extra={
                    "item_schema_version": "1.0",
                    "item_version": "x" * 100,
                    "flow_name": 12345,
                }
            )
        )

        client.track_event("some_event")

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_context_ctx = next(
            ctx for ctx in structured_event.context if ctx.schema == AI_CONTEXT_SCHEMA
        )
        assert ai_context_ctx.data["item_schema_version"] is None
        assert len(ai_context_ctx.data["item_version"]) == 32
        assert ai_context_ctx.data["item_version"].endswith("...")
        assert ai_context_ctx.data["flow_name"] is None

    def test_track_event_includes_merge_request_url_when_context_set(
        self, client, mock_tracker
    ):
        """Verify merge_request_url is injected into extra when ContextVar is set."""
        current_event_context.set(EventContext())
        token = merge_request_url_context.set(
            "https://gitlab.com/group/project/-/merge_requests/1"
        )
        try:
            client.track_event(
                "test_event",
                additional_properties=InternalEventAdditionalProperties(
                    label="test_label",
                ),
            )

            mock_tracker.track.assert_called_once()
            structured_event = mock_tracker.track.call_args[0][0]
            standard_context = next(
                ctx
                for ctx in structured_event.context
                if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
            )
            assert (
                standard_context.data["extra"]["merge_request_url"]
                == "https://gitlab.com/group/project/-/merge_requests/1"
            )
        finally:
            merge_request_url_context.reset(token)

    def test_track_event_omits_merge_request_url_when_context_not_set(
        self, client, mock_tracker
    ):
        """Verify merge_request_url is not in extra when ContextVar is unset."""
        current_event_context.set(EventContext())
        token = merge_request_url_context.set(None)
        try:
            client.track_event(
                "test_event",
                additional_properties=InternalEventAdditionalProperties(
                    label="test_label",
                ),
            )

            mock_tracker.track.assert_called_once()
            structured_event = mock_tracker.track.call_args[0][0]
            standard_context = next(
                ctx
                for ctx in structured_event.context
                if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
            )
            assert "merge_request_url" not in standard_context.data["extra"]
        finally:
            merge_request_url_context.reset(token)

    def test_track_event_includes_pipeline_source_when_context_set(
        self, client, mock_tracker
    ):
        """Verify pipeline_source is injected into extra when ContextVar is set."""
        current_event_context.set(EventContext())
        token = pipeline_source_context.set("merge_request_event")
        try:
            client.track_event(
                "test_event",
                additional_properties=InternalEventAdditionalProperties(
                    label="test_label",
                ),
            )

            mock_tracker.track.assert_called_once()
            structured_event = mock_tracker.track.call_args[0][0]
            standard_context = next(
                ctx
                for ctx in structured_event.context
                if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
            )
            assert (
                standard_context.data["extra"]["pipeline_source"]
                == "merge_request_event"
            )
        finally:
            pipeline_source_context.reset(token)

    def test_track_event_omits_pipeline_source_when_context_not_set(
        self, client, mock_tracker
    ):
        """Verify pipeline_source is not in extra when ContextVar is unset."""
        current_event_context.set(EventContext())
        token = pipeline_source_context.set(None)
        try:
            client.track_event(
                "test_event",
                additional_properties=InternalEventAdditionalProperties(
                    label="test_label",
                ),
            )

            mock_tracker.track.assert_called_once()
            structured_event = mock_tracker.track.call_args[0][0]
            standard_context = next(
                ctx
                for ctx in structured_event.context
                if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
            )
            assert "pipeline_source" not in standard_context.data["extra"]
        finally:
            pipeline_source_context.reset(token)


class TestTruncateString:
    """Test InternalEventsClient.truncate_string length validator."""

    @pytest.fixture
    def client(self):
        with (
            patch("lib.internal_events.client.requests.Session"),
            patch("lib.internal_events.client.LoggingAsyncEmitter"),
            patch("lib.internal_events.client.Tracker"),
        ):
            yield InternalEventsClient(
                enabled=True,
                endpoint="https://test.endpoint.com",
                app_id="test_app",
                namespace="test_namespace",
                batch_size=1,
                thread_count=1,
            )

    @pytest.mark.parametrize(
        "value,expected",
        [
            pytest.param(None, None, id="none_returns_none"),
            pytest.param("", "", id="empty_string_returns_empty"),
            pytest.param("short value", "short value", id="short_string_unchanged"),
            pytest.param(
                "a" * MAX_VALUE_LENGTH,
                "a" * MAX_VALUE_LENGTH,
                id="exactly_max_length_unchanged",
            ),
        ],
    )
    def test_truncate_string_does_not_truncate(self, client, value, expected):
        assert client.truncate_string(value) == expected

    def test_truncate_string_truncates_when_over_max(self, client):
        value = "a" * (MAX_VALUE_LENGTH + 50)

        result = client.truncate_string(value)

        assert result is not None
        assert len(result) == MAX_VALUE_LENGTH
        assert result.endswith("...")
        assert result == "a" * (MAX_VALUE_LENGTH - 3) + "..."

    def test_truncate_string_preserves_prefix_content(self, client):
        prefix = "important-prefix:"
        value = prefix + "x" * MAX_VALUE_LENGTH

        result = client.truncate_string(value)

        assert result is not None
        assert result.startswith(prefix)
        assert result.endswith("...")
        assert len(result) == MAX_VALUE_LENGTH


class TestInternalEventsClientExplicitAIContext:
    """Test InternalEventsClient with explicit AIContext parameter."""

    @pytest.fixture
    def mock_tracker(self):
        return Mock()

    @pytest.fixture
    def client(self, mock_tracker):
        with (
            patch("lib.internal_events.client.requests.Session"),
            patch("lib.internal_events.client.LoggingAsyncEmitter"),
            patch("lib.internal_events.client.Tracker") as tracker_class,
        ):
            tracker_class.return_value = mock_tracker
            client = InternalEventsClient(
                enabled=True,
                endpoint="https://test.endpoint.com",
                app_id="test_app",
                namespace="test_namespace",
                batch_size=1,
                thread_count=1,
            )
            yield client

    def _find_ai_context(self, structured_event):
        for ctx in structured_event.context:
            if ctx.schema == AI_CONTEXT_SCHEMA:
                return ctx.data
        return None

    def test_explicit_ai_context_workflow_fields_take_precedence_over_extra(
        self, client, mock_tracker
    ):
        """Explicit AIContext workflow_id/flow_type/agent_name override values in extra."""
        from lib.internal_events.ai_context import AIContext

        current_event_context.set(EventContext())

        explicit_ctx = AIContext(
            workflow_id="explicit-wf-id",
            flow_type="explicit_flow",
            agent_name="explicit_agent",
        )
        additional_properties = InternalEventAdditionalProperties(
            label="test",
            workflow_id="implicit-wf-id",
            workflow_type="implicit_flow",
            agent_name="implicit_agent",
        )

        client.track_event(
            "test_event",
            additional_properties=additional_properties,
            ai_context=explicit_ctx,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_ctx_data = self._find_ai_context(structured_event)

        assert ai_ctx_data is not None
        assert ai_ctx_data["workflow_id"] == "explicit-wf-id"
        assert ai_ctx_data["flow_type"] == "explicit_flow"
        assert ai_ctx_data["agent_name"] == "explicit_agent"

    def test_explicit_ai_context_token_fields_take_precedence_over_kwargs(
        self, client, mock_tracker
    ):
        """Explicit AIContext token fields override values from kwargs."""
        from lib.internal_events.ai_context import AIContext

        current_event_context.set(EventContext())

        explicit_ctx = AIContext(
            input_tokens=999,
            output_tokens=888,
            total_tokens=1887,
            cache_read=77,
            cache_creation=66,
            ephemeral_5m_input_tokens=55,
            ephemeral_1h_input_tokens=44,
        )

        client.track_event(
            "test_event",
            ai_context=explicit_ctx,
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_ctx_data = self._find_ai_context(structured_event)

        assert ai_ctx_data is not None
        assert ai_ctx_data["input_tokens"] == 999
        assert ai_ctx_data["output_tokens"] == 888
        assert ai_ctx_data["total_tokens"] == 1887
        assert ai_ctx_data["cache_read"] == 77
        assert ai_ctx_data["cache_creation"] == 66
        assert ai_ctx_data["ephemeral_5m_input_tokens"] == 55
        assert ai_ctx_data["ephemeral_1h_input_tokens"] == 44

    def test_explicit_ai_context_none_falls_back_to_implicit_extraction(
        self, client, mock_tracker
    ):
        """When ai_context=None, implicit extraction from extra/kwargs still works."""
        current_event_context.set(EventContext())

        additional_properties = InternalEventAdditionalProperties(
            label="test",
            workflow_id="implicit-wf-id",
            workflow_type="implicit_flow",
            agent_name="implicit_agent",
            cache_read=10,
            cache_creation=20,
        )

        client.track_event(
            "test_event",
            additional_properties=additional_properties,
            ai_context=None,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_ctx_data = self._find_ai_context(structured_event)

        assert ai_ctx_data is not None
        assert ai_ctx_data["workflow_id"] == "implicit-wf-id"
        assert ai_ctx_data["flow_type"] == "implicit_flow"
        assert ai_ctx_data["agent_name"] == "implicit_agent"
        assert ai_ctx_data["input_tokens"] == 100
        assert ai_ctx_data["output_tokens"] == 50
        assert ai_ctx_data["total_tokens"] == 150
        assert ai_ctx_data["cache_read"] == 10
        assert ai_ctx_data["cache_creation"] == 20

    def test_explicit_ai_context_session_id_from_additional_properties_value(
        self, client, mock_tracker
    ):
        """session_id in AIContext is always derived from additional_properties.value."""
        from lib.internal_events.ai_context import AIContext

        current_event_context.set(EventContext())

        explicit_ctx = AIContext(workflow_id="wf-123")
        additional_properties = InternalEventAdditionalProperties(
            label="test",
            value=42,
        )

        client.track_event(
            "test_event",
            additional_properties=additional_properties,
            ai_context=explicit_ctx,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_ctx_data = self._find_ai_context(structured_event)

        assert ai_ctx_data is not None
        assert ai_ctx_data["session_id"] == "42"
        assert ai_ctx_data["workflow_id"] == "wf-123"

    def test_explicit_ai_context_partial_fields_use_explicit_for_set_fields(
        self, client, mock_tracker
    ):
        """Explicit AIContext with only some fields set: set fields override implicit,
        None fields on explicit context still override implicit (explicit wins entirely)."""
        from lib.internal_events.ai_context import AIContext

        current_event_context.set(EventContext())

        # Only workflow_id is set on explicit context; flow_type and agent_name are None
        explicit_ctx = AIContext(workflow_id="explicit-wf")
        additional_properties = InternalEventAdditionalProperties(
            label="test",
            workflow_id="implicit-wf",
            workflow_type="implicit_flow",
            agent_name="implicit_agent",
        )

        client.track_event(
            "test_event",
            additional_properties=additional_properties,
            ai_context=explicit_ctx,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        ai_ctx_data = self._find_ai_context(structured_event)

        assert ai_ctx_data is not None
        # Explicit context is used entirely when provided; None fields on it stay None
        assert ai_ctx_data["workflow_id"] == "explicit-wf"
        assert ai_ctx_data["flow_type"] is None
        assert ai_ctx_data["agent_name"] is None

    def test_explicit_ai_context_standard_context_payload_unchanged(
        self, client, mock_tracker
    ):
        """Passing explicit ai_context does not alter the gitlab_standard payload."""
        from lib.internal_events.ai_context import AIContext

        current_event_context.set(EventContext())

        explicit_ctx = AIContext(workflow_id="wf-abc", flow_type="chat")
        additional_properties = InternalEventAdditionalProperties(
            label="test",
            workflow_id="wf-abc",
        )

        client.track_event(
            "test_event",
            additional_properties=additional_properties,
            ai_context=explicit_ctx,
            input_tokens=5,
            output_tokens=10,
            total_tokens=15,
        )

        mock_tracker.track.assert_called_once()
        structured_event = mock_tracker.track.call_args[0][0]
        standard_ctx = next(
            ctx
            for ctx in structured_event.context
            if ctx.schema == InternalEventsClient.STANDARD_CONTEXT_SCHEMA
        )
        # Token values still appear in the standard context (backwards compat)
        assert standard_ctx.data["input_tokens"] == 5
        assert standard_ctx.data["output_tokens"] == 10
        assert standard_ctx.data["total_tokens"] == 15
        # workflow_id still appears in extra (backwards compat)
        assert standard_ctx.data["extra"]["workflow_id"] == "wf-abc"


class TestInternalEventsClientSession:
    @pytest.mark.parametrize(
        "api_key,expected_header",
        [
            pytest.param(None, None, id="no_api_key"),
            pytest.param(SecretStr("glsa-key"), "Bearer glsa-key", id="api_key"),
        ],
    )
    def test_session_bearer_token(self, api_key, expected_header):
        with (
            patch("lib.internal_events.client.LoggingAsyncEmitter") as emitter_class,
            patch("lib.internal_events.client.Tracker"),
        ):
            client = InternalEventsClient(
                enabled=True,
                endpoint="https://test.endpoint.com",
                app_id="test_app",
                namespace="test_namespace",
                batch_size=1,
                thread_count=1,
                api_key=api_key,
            )

        assert emitter_class.call_args.kwargs["session"] is client._session
        assert client._session.headers.get("Authorization") == expected_header


class InlineExecutorStub:
    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


def _count(event_name, outcome, reason="none"):
    return (
        REGISTRY.get_sample_value(
            "unified_events_total",
            {"event_name": event_name, "outcome": outcome, "reason": reason},
        )
        or 0
    )


def _real_service(executor):
    service = UnifiedEventService(enabled=True)
    service._session = Mock()
    service._executor = executor
    return service


def _fail_validation(service):
    service._build_event_construct = Mock(return_value=None)


def _fill_queue(service):
    service._pending = threading.BoundedSemaphore(1)
    service._pending.acquire()


def _make_track_raise(service):
    service._track = Mock(side_effect=RuntimeError("boom"))


class TestInternalEventsClientProxyRouting:
    ROUTED = "request_duo_classic_chat"

    @pytest.fixture(name="tracker")
    def tracker_fixture(self):
        return Mock()

    @pytest.fixture(name="tracked")
    def tracked_fixture(self):
        token = tracked_internal_events.set(set())
        yield tracked_internal_events.get()
        tracked_internal_events.reset(token)

    @pytest.fixture(name="proxy_context")
    def proxy_context_fixture(self):
        """A request context with every field the events proxy requires."""
        token = current_event_context.set(
            EventContext(realm="saas", deployment_type=".com", instance_id="iid-1")
        )
        yield
        current_event_context.reset(token)

    @pytest.fixture(name="service")
    def service_fixture(self):
        service = Mock(spec=UnifiedEventService)
        service.enabled = True
        service.track.return_value = None
        return service

    @pytest.fixture(name="make_client")
    def make_client_fixture(self, tracker):
        def _make(enabled=True, **kwargs):
            with (
                patch("lib.internal_events.client.requests.Session"),
                patch("lib.internal_events.client.LoggingAsyncEmitter"),
                patch("lib.internal_events.client.Tracker") as tracker_class,
            ):
                tracker_class.return_value = tracker
                return InternalEventsClient(
                    enabled=enabled,
                    endpoint="https://test.endpoint.com",
                    app_id="test_app",
                    namespace="test_namespace",
                    batch_size=1,
                    thread_count=1,
                    **kwargs,
                )

        return _make

    def test_routed_event_goes_only_to_the_proxy(
        self, make_client, service, tracker, tracked
    ):
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )
        props = InternalEventAdditionalProperties(label="l")

        client.track_event(self.ROUTED, props, category="cat", workflow_id="w")

        service.track.assert_called_once_with(
            self.ROUTED, props, "cat", workflow_id="w"
        )
        service.record_fallback.assert_not_called()
        tracker.track.assert_not_called()

    def test_routed_event_with_sidecar_disabled_goes_to_the_sdk(
        self, make_client, service, tracker, tracked
    ):
        service.enabled = False
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )

        client.track_event(self.ROUTED)

        service.track.assert_not_called()
        tracker.track.assert_called_once()

    def test_routed_event_without_a_service_goes_to_the_sdk(
        self, make_client, tracker, tracked
    ):
        client = make_client(proxy_routed_events=[self.ROUTED])

        client.track_event(self.ROUTED)

        tracker.track.assert_called_once()

    def test_non_routed_event_goes_to_the_sdk(
        self, make_client, service, tracker, tracked
    ):
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )

        client.track_event("other_event")

        service.track.assert_not_called()
        tracker.track.assert_called_once()
        assert "other_event" in tracked

    def test_empty_list_is_identical_to_before(
        self, make_client, service, tracker, tracked
    ):
        client = make_client(unified_event_service=service)

        client.track_event(self.ROUTED)

        service.track.assert_not_called()
        tracker.track.assert_called_once()
        assert not client.routes_to_proxy(self.ROUTED)

    def test_routed_event_with_the_sdk_disabled_is_sent_nowhere(
        self, make_client, tracker, tracked
    ):
        service = _real_service(Mock())
        client = make_client(
            enabled=False,
            unified_event_service=service,
            proxy_routed_events=["disabled_event"],
        )
        before = _count("disabled_event", "fallback", "not_queued")

        assert client.routes_to_proxy("disabled_event") is False

        client.track_event("disabled_event")

        service._executor.submit.assert_not_called()
        tracker.track.assert_not_called()
        assert _count("disabled_event", "fallback", "not_queued") == before
        assert "disabled_event" not in tracked

    def test_explicit_ai_context_is_sent_through_the_sdk(
        self, make_client, service, tracker, tracked
    ):
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )

        client.track_event(self.ROUTED, ai_context=AIContext(workflow_id="wf"))

        service.track.assert_not_called()
        service.record_fallback.assert_called_once_with(
            self.ROUTED, ProxyRoutedFallbackReason.AI_CONTEXT
        )
        tracker.track.assert_called_once()

    def test_explicit_ai_context_counts_a_fallback_with_its_reason(
        self, make_client, tracker, tracked
    ):
        client = make_client(
            unified_event_service=_real_service(Mock()),
            proxy_routed_events=["ctx_event"],
        )
        before = _count("ctx_event", "fallback", "ai_context")

        client.track_event("ctx_event", ai_context=AIContext(workflow_id="wf"))

        assert _count("ctx_event", "fallback", "ai_context") == before + 1
        tracker.track.assert_called_once()

    def test_explicit_ai_context_on_a_non_routed_event_is_not_counted(
        self, make_client, service, tracker, tracked
    ):
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )

        client.track_event("other_event", ai_context=AIContext(workflow_id="wf"))

        service.record_fallback.assert_not_called()
        tracker.track.assert_called_once()

    def test_real_service_success_sends_only_to_the_proxy(
        self, make_client, tracker, tracked, proxy_context
    ):
        service = _real_service(InlineExecutorStub())
        service._session.post.return_value = Mock(status_code=202, text="")
        client = make_client(
            unified_event_service=service, proxy_routed_events=["proxy_ok_event"]
        )
        before = _count("proxy_ok_event", "accepted")

        client.track_event("proxy_ok_event")

        service._session.post.assert_called_once()
        tracker.track.assert_not_called()
        assert tracked == {"proxy_ok_event"}
        assert _count("proxy_ok_event", "accepted") == before + 1

    def test_startup_logs_info_when_the_sidecar_is_disabled(self, make_client, service):
        service.enabled = False
        with patch("lib.internal_events.client.structlog.stdlib.get_logger") as get:
            make_client(
                unified_event_service=service, proxy_routed_events=[self.ROUTED]
            )

        logger = get.return_value
        logger.info.assert_called_once()
        assert "events sidecar is disabled" in logger.info.call_args.args[0]
        logger.warning.assert_not_called()

    def test_startup_logs_info_when_events_and_the_sidecar_are_disabled(
        self, make_client, service
    ):
        service.enabled = False
        with patch("lib.internal_events.client.structlog.stdlib.get_logger") as get:
            make_client(
                enabled=False,
                unified_event_service=service,
                proxy_routed_events=[self.ROUTED],
            )

        logger = get.return_value
        logger.info.assert_called_once()
        assert "no events are sent" in logger.info.call_args.args[0]
        logger.warning.assert_not_called()

    def test_startup_warns_when_only_internal_events_are_disabled(
        self, make_client, service
    ):
        with patch("lib.internal_events.client.structlog.stdlib.get_logger") as get:
            make_client(
                enabled=False,
                unified_event_service=service,
                proxy_routed_events=[self.ROUTED],
            )

        logger = get.return_value
        logger.warning.assert_called_once()
        assert "internal events are disabled" in logger.warning.call_args.args[0]
        logger.info.assert_not_called()

    def test_startup_logs_when_routing_is_effective(self, make_client, service):
        with patch("lib.internal_events.client.structlog.stdlib.get_logger") as get:
            make_client(
                unified_event_service=service, proxy_routed_events=[self.ROUTED]
            )

        logger = get.return_value
        logger.info.assert_called_once()
        assert logger.info.call_args.kwargs["proxy_routed_events"] == [self.ROUTED]
        logger.warning.assert_not_called()

    def test_startup_is_silent_without_routed_events(self, make_client, service):
        with patch("lib.internal_events.client.structlog.stdlib.get_logger") as get:
            make_client(unified_event_service=service)

        get.return_value.info.assert_not_called()
        get.return_value.warning.assert_not_called()

    def test_event_not_queued_falls_back_to_the_sdk_once(
        self, make_client, service, tracker, tracked
    ):
        service.track.return_value = ProxyRoutedFallbackReason.QUEUE_FULL
        client = make_client(
            unified_event_service=service, proxy_routed_events=[self.ROUTED]
        )

        client.track_event(self.ROUTED)

        service.track.assert_called_once()
        service.record_fallback.assert_called_once_with(
            self.ROUTED, ProxyRoutedFallbackReason.QUEUE_FULL
        )
        tracker.track.assert_called_once()
        assert self.ROUTED in tracked

    @pytest.mark.parametrize(
        ("name", "break_service", "reason"),
        [
            ("fallback_validation", _fail_validation, "invalid"),
            ("fallback_full_queue", _fill_queue, "queue_full"),
            ("fallback_track_raises", _make_track_raise, "not_queued"),
        ],
    )
    def test_real_service_failure_falls_back_and_counts_the_reason(
        self, make_client, tracker, tracked, proxy_context, name, break_service, reason
    ):
        service = _real_service(Mock())
        break_service(service)
        client = make_client(unified_event_service=service, proxy_routed_events=[name])
        before = _count(name, "fallback", reason)

        client.track_event(name)

        assert _count(name, "fallback", reason) == before + 1
        service._executor.submit.assert_not_called()
        tracker.track.assert_called_once()
        assert tracked == {name}

    @pytest.mark.parametrize(
        "error",
        [
            requests.ReadTimeout("slow"),
            requests.ConnectionError("refused or reset"),
        ],
        ids=["read_timeout", "connection_error"],
    )
    def test_failed_send_is_dropped_and_not_resent(
        self, make_client, tracker, tracked, proxy_context, error
    ):
        service = _real_service(InlineExecutorStub())
        service._session.post.side_effect = error
        name = f"dropped_{type(error).__name__}"
        client = make_client(unified_event_service=service, proxy_routed_events=[name])
        before = _count(name, "dropped")

        client.track_event(name)

        service._session.post.assert_called_once()
        tracker.track.assert_not_called()
        assert _count(name, "dropped") == before + 1

    def test_status_500_is_not_resent(
        self, make_client, tracker, tracked, proxy_context
    ):
        service = _real_service(InlineExecutorStub())
        service._session.post.return_value = Mock(status_code=500, text="")
        client = make_client(
            unified_event_service=service, proxy_routed_events=["status_500"]
        )
        before = _count("status_500", "rejected")

        client.track_event("status_500")

        service._session.post.assert_called_once()
        tracker.track.assert_not_called()
        assert _count("status_500", "rejected") == before + 1
