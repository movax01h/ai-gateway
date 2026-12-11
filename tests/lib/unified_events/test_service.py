"""Tests for UnifiedEventService."""

import threading
import time
import uuid
from datetime import datetime
from unittest.mock import Mock, patch

import pytest
import requests
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from lib.internal_events.ai_context import AI_CONTEXT_SCHEMA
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

_STANDARD_FIELD_SAMPLES = [
    ("client_name", "claude-code", "client_name"),
    ("client_type", "cli", "client_type"),
    ("client_version", "1.2.3", "client_version"),
    ("correlation_id", "corr-override", "correlation_id"),
    ("deployment_type", "dedicated", "deployment_type"),
    ("environment", "staging", "environment"),
    ("feature_enabled_by_namespace_ids", [7, 8], "feature_enabled_by_namespace_ids"),
    ("feature_enablement_type", "duo_enterprise", "feature_enablement_type"),
    ("global_user_id", "global-override", "global_user_id"),
    ("host_name", "override.example.com", "host_name"),
    ("input_tokens", 11, "input_tokens"),
    ("instance_id", "instance-override", "instance_id"),
    ("instance_version", "19.0.0", "instance_version"),
    ("interface", "cli", "interface"),
    ("is_gitlab_team_member", True, "is_gitlab_team_member"),
    ("model_engine", "anthropic-engine", "model_engine"),
    ("model_name", "claude-sonnet-5", "model_name"),
    ("model_provider", "anthropic", "model_provider"),
    ("namespace_id", 20, "namespace_id"),
    ("organization_id", 40, "organization_id"),
    ("output_tokens", 12, "output_tokens"),
    ("plan", "premium", "plan"),
    ("project_id", 10, "project_id"),
    ("realm", "dedicated", "realm"),
    ("source", "override-source", "source"),
    ("total_tokens", 23, "total_tokens"),
    ("ultimate_parent_namespace_id", 30, "root_namespace_id"),
    ("unique_instance_id", "unique-override", "unique_instance_id"),
    ("user_id", "user-override", "user_id"),
    ("user_type", "service_account", "user_type"),
]


def _sample(event_name, outcome, reason="none"):
    return REGISTRY.get_sample_value(
        "unified_events_total",
        {"event_name": event_name, "outcome": outcome, "reason": reason},
    )


def _counter(event_name, outcome, reason="none"):
    return (
        REGISTRY.get_sample_value(
            "unified_events_total",
            {"event_name": event_name, "outcome": outcome, "reason": reason},
        )
        or 0
    )


class InlineExecutor:
    """Runs submitted work synchronously so tests can assert on the POST."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


class DeferredExecutor:
    """Queues submitted work so tests can control when it runs."""

    def __init__(self):
        self.queued = []

    def submit(self, fn, *args, **kwargs):
        self.queued.append((fn, args, kwargs))

    def run_all(self):
        while self.queued:
            fn, args, kwargs = self.queued.pop(0)
            fn(*args, **kwargs)


class ShutDownExecutor:
    def submit(self, fn, *args, **kwargs):
        raise RuntimeError("cannot schedule new futures after shutdown")


def _find_context(body, schema):
    for ctx in body["contexts"]:
        if ctx["schema"] == schema:
            return ctx["data"]
    return None


@pytest.fixture
def mock_session():
    session = Mock()
    session.post.return_value = Mock(status_code=202, text="")
    return session


@pytest.fixture
def service(mock_session):
    service = UnifiedEventService(enabled=True)
    service._session = mock_session
    service._executor = InlineExecutor()
    return service


@pytest.fixture
def posted_body(mock_session):
    def _posted_body():
        return mock_session.post.call_args.kwargs["json"]

    return _posted_body


@pytest.fixture
def event_context():
    context = EventContext(
        environment="production",
        source="ai-gateway-python",
        realm="saas",
        deployment_type=".com",
        unique_instance_id="instance-uuid",
        host_name="gitlab.example.com",
        instance_version="18.6.0",
        global_user_id="global-user-id",
        user_id="hashed-user-id",
        is_gitlab_team_member=False,
        project_id=1,
        namespace_id=2,
        ultimate_parent_namespace_id=3,
        organization_id=4,
        plan="ultimate",
        correlation_id="corr-id",
        feature_enablement_type="duo_pro",
        feature_enabled_by_namespace_ids=[3, 5],
        client_type="ide",
        client_name="vscode",
        client_version="6.12.0",
        interface="duo_chat",
    )
    token = current_event_context.set(context)
    yield context
    current_event_context.reset(token)


@pytest.fixture
def tracked_events():
    token = tracked_internal_events.set(set())
    yield tracked_internal_events.get()
    tracked_internal_events.reset(token)


class TestUnifiedEventServiceTrack:
    def test_disabled_does_not_post(self, mock_session, event_context, tracked_events):
        svc = UnifiedEventService()
        svc._session = mock_session
        svc._executor = InlineExecutor()

        svc.track("request_duo_chat")

        mock_session.post.assert_not_called()
        assert "request_duo_chat" not in tracked_events

    def test_custom_sidecar_url(self, mock_session, event_context, tracked_events):
        svc = UnifiedEventService(sidecar_url="http://custom:9999", enabled=True)
        svc._session = mock_session
        svc._executor = InlineExecutor()

        svc.track("request_duo_chat")

        url = mock_session.post.call_args.args[0]
        assert url == "http://custom:9999/v1/events"

    def test_posts_single_event_to_sidecar(
        self, service, mock_session, posted_body, event_context, tracked_events
    ):
        service.track("request_duo_chat")

        assert mock_session.post.call_count == 1
        url = mock_session.post.call_args.args[0]
        assert url == f"{UnifiedEventService.DEFAULT_SIDECAR_URL}/v1/events"
        assert (
            mock_session.post.call_args.kwargs["timeout"]
            == UnifiedEventService.REQUEST_TIMEOUT
        )
        schemas = [ctx["schema"] for ctx in posted_body()["contexts"]]
        assert schemas == [AI_CONTEXT_SCHEMA]

    def test_event_construct_envelope(
        self, service, posted_body, event_context, tracked_events
    ):
        service.track("request_duo_chat")

        body = posted_body()
        assert uuid.UUID(body["event_id"]).version == 4
        assert body["event_type"] == "request_duo_chat"
        assert body["timestamp"].endswith("Z")
        datetime.fromisoformat(body["timestamp"].replace("Z", "+00:00"))

    def test_event_construct_is_populated_from_event_context(
        self, service, posted_body, event_context, tracked_events
    ):
        service.track("request_duo_chat")

        body = posted_body()
        assert body["environment"] == "production"
        assert body["source"] == "ai-gateway-python"
        assert body["realm"] == "saas"
        assert body["deployment_type"] == ".com"
        assert body["unique_instance_id"] == "instance-uuid"
        assert body["host_name"] == "gitlab.example.com"
        assert body["instance_version"] == "18.6.0"
        assert body["global_user_id"] == "global-user-id"
        assert body["user_id"] == "hashed-user-id"
        assert body["is_gitlab_team_member"] is False
        assert body["project_id"] == 1
        assert body["namespace_id"] == 2
        assert body["root_namespace_id"] == 3
        assert body["organization_id"] == 4
        assert body["plan"] == "ultimate"
        assert body["correlation_id"] == "corr-id"
        assert body["feature_enablement_type"] == "duo_pro"
        assert body["feature_enabled_by_namespace_ids"] == [3, 5]
        assert body["client_type"] == "ide"
        assert body["client_name"] == "vscode"
        assert body["client_version"] == "6.12.0"
        assert body["interface"] == "duo_chat"

    def test_structured_event_fields_are_top_level(
        self, service, posted_body, event_context, tracked_events
    ):
        additional_properties = InternalEventAdditionalProperties(
            label="unit_primitive", property="prop", value=7, workflow_id="wf-1"
        )

        service.track(
            "request_duo_chat",
            additional_properties=additional_properties,
            category="MyClass",
        )

        body = posted_body()
        assert body["category"] == "MyClass"
        assert body["label"] == "unit_primitive"
        assert body["property"] == "prop"
        assert body["value"] == 7
        assert body["metadata"] == {"workflow_id": "wf-1"}

    def test_category_falls_back_to_default(
        self, service, posted_body, event_context, tracked_events
    ):
        service.track("request_duo_chat", category=None)

        body = posted_body()
        assert body["category"] == "default_category"
        assert "label" not in body
        assert "property" not in body
        assert "value" not in body

    def test_property_is_truncated_to_sidecar_limit(
        self, service, posted_body, event_context, tracked_events
    ):
        additional_properties = InternalEventAdditionalProperties(property="x" * 2000)

        service.track("request_duo_chat", additional_properties=additional_properties)

        assert len(posted_body()["property"]) == 255

    def test_ai_context_and_metadata_are_populated(
        self, service, posted_body, event_context, tracked_events
    ):
        additional_properties = InternalEventAdditionalProperties(
            label="unit_primitive",
            property="prop",
            value=7,
            workflow_id="wf-1",
            agent_name="agent",
        )
        mr_token = merge_request_url_context.set("https://gitlab.com/mr/1")
        pipeline_token = pipeline_source_context.set("web")
        try:
            service.track(
                "request_duo_chat",
                additional_properties=additional_properties,
                input_tokens=10,
                output_tokens=20,
                total_tokens=30,
            )
        finally:
            merge_request_url_context.reset(mr_token)
            pipeline_source_context.reset(pipeline_token)

        body = posted_body()
        assert body["metadata"] == {
            "workflow_id": "wf-1",
            "agent_name": "agent",
            "merge_request_url": "https://gitlab.com/mr/1",
            "pipeline_source": "web",
        }

        ai_context = _find_context(body, AI_CONTEXT_SCHEMA)
        assert ai_context["session_id"] == "7"
        assert ai_context["workflow_id"] == "wf-1"
        assert ai_context["agent_name"] == "agent"
        assert ai_context["input_tokens"] == 10
        assert ai_context["output_tokens"] == 20
        assert ai_context["total_tokens"] == 30

    @pytest.mark.parametrize(
        ("field", "value", "body_key"),
        _STANDARD_FIELD_SAMPLES,
        ids=[sample[0] for sample in _STANDARD_FIELD_SAMPLES],
    )
    def test_standard_field_kwarg_goes_to_its_event_construct_field(
        self,
        service,
        posted_body,
        event_context,
        tracked_events,
        field,
        value,
        body_key,
    ):
        service.track("token_usage_duo_chat", **{field: value})

        body = posted_body()
        assert body[body_key] == value
        assert field not in body["metadata"]

    def test_samples_cover_every_standard_field_kwarg(self):
        assert {sample[0] for sample in _STANDARD_FIELD_SAMPLES} == (
            UnifiedEventService.STANDARD_FIELD_KWARGS
        )

    def test_kwargs_without_an_event_construct_field_go_to_metadata(
        self, service, posted_body, event_context, tracked_events
    ):
        service.track(
            "token_usage_duo_chat",
            context_generated_at="2026-12-07T00:00:00Z",
            billing_subject_id="subject-1",
        )

        assert posted_body()["metadata"] == {
            "context_generated_at": "2026-12-07T00:00:00Z",
            "billing_subject_id": "subject-1",
        }

    def test_standard_field_kwargs_do_not_mutate_event_context(
        self, service, event_context, tracked_events
    ):
        service.track("token_usage_duo_chat", client_name="claude-code")

        assert event_context.client_name == "vscode"
        assert current_event_context.get() is event_context

    def test_invalid_standard_field_kwarg_is_not_posted(
        self, service, mock_session, event_context, tracked_events
    ):
        service.track("token_usage_duo_chat", model_name="m" * 65)

        mock_session.post.assert_not_called()
        assert "token_usage_duo_chat" not in tracked_events

    def test_callers_extra_is_not_mutated(self, service, event_context, tracked_events):
        additional_properties = InternalEventAdditionalProperties(workflow_id="wf-1")
        mr_token = merge_request_url_context.set("https://gitlab.com/mr/1")
        try:
            service.track(
                "request_duo_chat", additional_properties=additional_properties
            )
        finally:
            merge_request_url_context.reset(mr_token)

        assert additional_properties.extra == {"workflow_id": "wf-1"}

    def test_context_extra_is_merged_and_event_extra_wins(
        self, service, posted_body, tracked_events
    ):
        context = EventContext(
            extra={"lsp_version": "4.1.0", "workflow_id": "from-context"}
        )
        token = current_event_context.set(context)
        additional_properties = InternalEventAdditionalProperties(workflow_id="wf-1")
        try:
            service.track(
                "request_duo_chat", additional_properties=additional_properties
            )
        finally:
            current_event_context.reset(token)

        assert posted_body()["metadata"] == {
            "lsp_version": "4.1.0",
            "workflow_id": "wf-1",
        }

    @pytest.mark.parametrize("unique_instance_id", [None, ""])
    def test_gitlab_com_event_without_unique_instance_id_leaves_it_out(
        self, service, posted_body, tracked_events, unique_instance_id
    ):
        context = EventContext(
            realm="saas",
            instance_id="gitlab-com-uuid",
            unique_instance_id=unique_instance_id,
        )
        token = current_event_context.set(context)
        try:
            service.track("request_duo_chat")
        finally:
            current_event_context.reset(token)

        assert "unique_instance_id" not in posted_body()

    @pytest.mark.parametrize(
        ("user_type", "expected"),
        [
            ("human", "human"),
            (None, None),
        ],
    )
    def test_user_type_comes_from_context(
        self, service, posted_body, tracked_events, user_type, expected
    ):
        context = EventContext(realm="saas", user_type=user_type)
        token = current_event_context.set(context)
        try:
            service.track("request_duo_chat")
        finally:
            current_event_context.reset(token)

        assert posted_body().get("user_type") == expected
        assert "subject_type" not in posted_body()

    @pytest.mark.parametrize(
        ("instance_id", "expected"),
        [
            ("instance-uuid", "instance-uuid"),
            (None, None),
        ],
    )
    def test_instance_id_comes_from_context(
        self, service, posted_body, tracked_events, instance_id, expected
    ):
        context = EventContext(realm="saas", instance_id=instance_id)
        token = current_event_context.set(context)
        try:
            service.track("request_duo_chat")
        finally:
            current_event_context.reset(token)

        assert posted_body().get("instance_id") == expected

    @pytest.mark.parametrize(
        ("realm", "deployment_type", "expected"),
        [
            ("self-managed", None, "self-managed"),
            ("saas", None, ".com"),
            ("saas", "", ".com"),
            ("dedicated", None, "dedicated"),
            ("self-managed", "dedicated", "dedicated"),
            ("saas", ".com", ".com"),
            (None, None, None),
        ],
    )
    def test_deployment_type_falls_back_to_realm(
        self,
        service,
        posted_body,
        tracked_events,
        realm,
        deployment_type,
        expected,
    ):
        context = EventContext(realm=realm, deployment_type=deployment_type)
        token = current_event_context.set(context)
        try:
            service.track("request_duo_chat")
        finally:
            current_event_context.reset(token)

        assert posted_body().get("deployment_type") == expected

    def test_records_tracked_event_name(self, service, event_context, tracked_events):
        service.track("request_duo_chat")

        assert "request_duo_chat" in tracked_events

    def test_invalid_construct_field_drops_event(
        self, service, mock_session, tracked_events
    ):
        context = EventContext(realm="not-a-realm")
        token = current_event_context.set(context)
        try:
            service.track("request_duo_chat")
        finally:
            current_event_context.reset(token)

        mock_session.post.assert_not_called()
        assert "request_duo_chat" not in tracked_events

    def test_rejected_event_is_logged_not_raised(
        self, service, mock_session, event_context, tracked_events
    ):
        mock_session.post.return_value = Mock(
            status_code=400, text='{"error": "invalid_field", "field": "realm"}'
        )

        service.track("request_duo_chat")

        assert mock_session.post.call_count == 1

    def test_request_exception_is_logged_not_raised(
        self, service, mock_session, event_context, tracked_events
    ):
        mock_session.post.side_effect = requests.ConnectionError("sidecar down")

        service.track("request_duo_chat")

        assert mock_session.post.call_count == 1

    def test_unexpected_error_while_building_is_logged_not_raised(
        self, service, mock_session, event_context, tracked_events
    ):
        service._build_event_construct = Mock(side_effect=RuntimeError("boom"))

        service.track("request_duo_chat")

        mock_session.post.assert_not_called()
        assert "request_duo_chat" not in tracked_events

    def test_unexpected_send_error_is_logged_not_raised(
        self, service, mock_session, event_context, tracked_events
    ):
        mock_session.post.side_effect = ValueError("boom")

        service.track("request_duo_chat")
        service.track("request_duo_chat")

        assert mock_session.post.call_count == 2

    def test_shut_down_executor_is_logged_not_raised(
        self, service, mock_session, event_context, tracked_events
    ):
        service._executor = ShutDownExecutor()
        service._pending = threading.BoundedSemaphore(1)

        service.track("request_duo_chat")
        service._executor = InlineExecutor()
        service.track("request_duo_chat")

        assert mock_session.post.call_count == 1

    def test_drops_events_when_too_many_are_pending(
        self, service, mock_session, event_context, tracked_events
    ):
        executor = DeferredExecutor()
        service._executor = executor
        service._pending = threading.BoundedSemaphore(1)

        service.track("first_event")
        service.track("dropped_event")
        executor.run_all()
        service.track("after_drain_event")
        executor.run_all()

        posted = [
            c.kwargs["json"]["event_type"] for c in mock_session.post.call_args_list
        ]
        assert posted == ["first_event", "after_drain_event"]
        assert "dropped_event" not in tracked_events

    def test_failing_log_call_releases_the_pending_slot(
        self, service, mock_session, event_context, tracked_events
    ):
        service._pending = threading.BoundedSemaphore(1)
        service._logger = Mock()
        service._logger.info.side_effect = RuntimeError("bad log processor")

        service.track("request_duo_chat")

        mock_session.post.assert_not_called()
        assert service._pending.acquire(blocking=False)


class TestUnifiedEventServiceTrackResult:
    def test_enabled_property(self):
        assert UnifiedEventService(enabled=True).enabled is True
        assert UnifiedEventService().enabled is False

    def test_returns_none_when_submitted(self, service, event_context, tracked_events):
        assert service.track("request_duo_chat") is None

    def test_returns_not_queued_when_disabled(self, mock_session, event_context):
        svc = UnifiedEventService()
        svc._session = mock_session
        svc._executor = InlineExecutor()

        assert svc.track("request_duo_chat") == ProxyRoutedFallbackReason.NOT_QUEUED

    def test_returns_invalid_on_validation_failure(
        self, service, mock_session, event_context, tracked_events
    ):
        service._build_event_construct = Mock(return_value=None)

        assert service.track("request_duo_chat") == ProxyRoutedFallbackReason.INVALID
        mock_session.post.assert_not_called()

    def test_returns_queue_full_when_too_many_are_pending(
        self, service, event_context, tracked_events
    ):
        service._executor = DeferredExecutor()
        service._pending = threading.BoundedSemaphore(1)

        assert service.track("first_event") is None
        assert service.track("dropped_event") == ProxyRoutedFallbackReason.QUEUE_FULL

    def test_returns_not_queued_on_error_before_submit(
        self, service, event_context, tracked_events
    ):
        service._build_event_construct = Mock(side_effect=RuntimeError("boom"))

        assert service.track("request_duo_chat") == ProxyRoutedFallbackReason.NOT_QUEUED

    def test_returns_not_queued_when_submit_raises(
        self, service, event_context, tracked_events
    ):
        service._executor = ShutDownExecutor()

        assert service.track("request_duo_chat") == ProxyRoutedFallbackReason.NOT_QUEUED

    def test_returns_none_when_a_step_after_submit_raises(
        self, service, mock_session, event_context, monkeypatch
    ):
        broken = Mock()
        broken.get.side_effect = RuntimeError("no context")
        monkeypatch.setattr(
            "lib.unified_events.service.tracked_internal_events", broken
        )

        assert service.track("request_duo_chat") is None
        assert mock_session.post.call_count == 1

    def test_returns_none_when_the_send_fails(
        self, service, mock_session, event_context, tracked_events
    ):
        mock_session.post.side_effect = requests.ConnectionError("down")

        assert service.track("request_duo_chat") is None


class TestUnifiedEventServiceShutdown:
    """Shutdown flushes queued posts, then drains the proxy, best-effort."""

    @staticmethod
    def _session(events_status=202, drain_status=204, drain_error=None):
        session = Mock()

        def post(url, *args, **kwargs):
            if url.endswith("/v1/drain"):
                if drain_error is not None:
                    raise drain_error
                return Mock(status_code=drain_status, text="")
            return Mock(status_code=events_status, text="")

        session.post.side_effect = post
        return session

    def test_disabled_shutdown_is_a_noop(self):
        session = self._session()
        svc = UnifiedEventService()
        svc._session = session

        svc.shutdown()

        session.post.assert_not_called()

    def test_flushes_queued_event_before_returning(self, event_context, tracked_events):
        session = self._session()
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        svc.track("request_duo_chat")
        svc.shutdown()

        urls = [call.args[0] for call in session.post.call_args_list]
        assert urls == [
            f"{UnifiedEventService.DEFAULT_SIDECAR_URL}/v1/events",
            f"{UnifiedEventService.DEFAULT_SIDECAR_URL}/v1/drain",
        ]

    def test_drain_runs_after_every_queued_event(self, event_context, tracked_events):
        session = self._session()
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        svc.track("first_event")
        svc.track("second_event")
        svc.shutdown()

        urls = [call.args[0] for call in session.post.call_args_list]
        assert len(urls) == 3
        assert urls[-1].endswith("/v1/drain")
        assert all(url.endswith("/v1/events") for url in urls[:-1])

    def test_second_shutdown_is_a_noop(self, event_context, tracked_events):
        session = self._session()
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        svc.track("request_duo_chat")
        svc.shutdown()
        first_call_count = session.post.call_count

        svc.shutdown()

        assert session.post.call_count == first_call_count

    @pytest.mark.parametrize(
        ("drain_error", "expected_event"),
        [
            (
                requests.Timeout("drain timed out"),
                "Timed out waiting for the sidecar to drain unified events",
            ),
            (
                requests.ConnectionError("sidecar down"),
                "Failed to drain unified events from sidecar",
            ),
        ],
    )
    def test_drain_request_error_is_logged_and_swallowed(
        self, event_context, tracked_events, drain_error, expected_event
    ):
        session = self._session(drain_error=drain_error)
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        with capture_logs() as logs:
            svc.track("request_duo_chat")
            svc.shutdown()

        assert any(log.get("event") == expected_event for log in logs)

    def test_drain_503_is_logged_and_swallowed(self, event_context, tracked_events):
        session = self._session(drain_status=503)
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        with capture_logs() as logs:
            svc.track("request_duo_chat")
            svc.shutdown()

        assert any(
            log.get("event") == "Sidecar did not drain unified events in time"
            and log.get("status_code") == 503
            for log in logs
        )

    def test_drain_unexpected_status_is_logged_and_swallowed(
        self, event_context, tracked_events
    ):
        session = self._session(drain_status=500)
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        with capture_logs() as logs:
            svc.track("request_duo_chat")
            svc.shutdown()

        assert any(
            log.get("event")
            == "Sidecar returned an unexpected status draining unified events"
            and log.get("status_code") == 500
            for log in logs
        )

    def test_shutdown_is_bounded_when_a_send_hangs(self, event_context, tracked_events):
        release = threading.Event()
        session = Mock()

        def post(url, *args, **kwargs):
            if url.endswith("/v1/drain"):
                return Mock(status_code=204, text="")
            release.wait()
            return Mock(status_code=202, text="")

        session.post.side_effect = post

        svc = UnifiedEventService(enabled=True)
        svc._session = session
        svc.SHUTDOWN_FLUSH_TIMEOUT = 0.2

        svc.track("request_duo_chat")
        try:
            started = time.monotonic()
            with capture_logs() as logs:
                svc.shutdown()
            elapsed = time.monotonic() - started
        finally:
            release.set()
            svc._executor.shutdown(wait=True)

        assert elapsed < 2.0
        assert session.post.call_args_list[-1].args[0].endswith("/v1/drain")
        session.close.assert_not_called()
        assert any(
            log.get("event")
            == "Unified events did not flush before the shutdown timeout"
            for log in logs
        )

    def test_no_new_events_are_queued_after_shutdown(
        self, event_context, tracked_events
    ):
        session = self._session()
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        svc.shutdown()
        result = svc.track("request_duo_chat")

        assert result == ProxyRoutedFallbackReason.NOT_QUEUED
        assert all(
            not call.args[0].endswith("/v1/events")
            for call in session.post.call_args_list
        )

    def test_session_close_error_is_logged_and_swallowed(
        self, event_context, tracked_events
    ):
        session = self._session()
        session.close.side_effect = RuntimeError("close boom")
        svc = UnifiedEventService(enabled=True)
        svc._session = session

        with capture_logs() as logs:
            svc.track("request_duo_chat")
            svc.shutdown()

        assert any(
            log.get("event") == "Failed to close unified event session" for log in logs
        )


class TestUnifiedEventServiceCounter:
    @pytest.mark.parametrize(
        ("status_code", "outcome"),
        [(202, "accepted"), (400, "rejected"), (500, "rejected"), (200, "rejected")],
    )
    def test_http_status_outcomes(
        self, service, mock_session, event_context, tracked_events, status_code, outcome
    ):
        name = f"counted_status_{status_code}"
        mock_session.post.return_value = Mock(status_code=status_code, text="")
        before = {o: _counter(name, o) for o in ("accepted", "rejected", "dropped")}

        service.track(name)

        deltas = {o: _counter(name, o) - value for o, value in before.items()}
        assert deltas == {**dict.fromkeys(before, 0), outcome: 1}

    @pytest.mark.parametrize(
        "error",
        [requests.ConnectionError("sidecar down"), requests.Timeout("slow")],
        ids=["connection_error", "timeout"],
    )
    def test_exception_while_sending_is_dropped(
        self, service, mock_session, event_context, tracked_events, error
    ):
        name = f"counted_dropped_{type(error).__name__}"
        mock_session.post.side_effect = error
        before = _counter(name, "dropped")

        service.track(name)

        assert mock_session.post.call_count == 1
        assert _counter(name, "dropped") == before + 1

    def test_series_of_named_events_start_at_zero(self):
        UnifiedEventService(enabled=True, event_names=["zero_event"])

        for outcome in ("accepted", "rejected", "dropped"):
            assert _sample("zero_event", outcome) == 0
        for reason in ProxyRoutedFallbackReason:
            assert _sample("zero_event", "fallback", reason) == 0

    def test_series_are_not_created_when_the_sidecar_is_disabled(self):
        UnifiedEventService(enabled=False, event_names=["zero_disabled_event"])

        assert _sample("zero_disabled_event", "dropped") is None

    @pytest.mark.parametrize("reason", list(ProxyRoutedFallbackReason))
    def test_record_fallback_counts_the_reason(self, service, reason):
        before = _counter("routed_fallback", "fallback", reason)

        service.record_fallback("routed_fallback", reason)

        assert _counter("routed_fallback", "fallback", reason) == before + 1

    def test_failing_counter_does_not_break_record_fallback(self, service):
        broken = Mock()
        broken.labels.side_effect = RuntimeError("registry broken")

        with (
            patch("lib.unified_events.service.UNIFIED_EVENTS_COUNTER", broken),
            capture_logs() as logs,
        ):
            service.record_fallback(
                "routed_fallback_broken", ProxyRoutedFallbackReason.QUEUE_FULL
            )

        assert {
            "event": "Failed to record unified event metric",
            "event_name": "routed_fallback_broken",
            "outcome": "fallback",
            "reason": "queue_full",
            "error": "registry broken",
            "log_level": "warning",
        } in logs
