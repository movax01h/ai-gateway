import asyncio
import importlib
import os
import socket
from contextlib import contextmanager
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute, RouteContext, iter_route_contexts
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException
from structlog.testing import capture_logs

from ai.apps.aigw import server
from ai.apps.aigw.server import (
    assume_role_exception_handler,
    create_fast_api_server,
    custom_http_exception_handler,
    model_api_exception_handler,
    model_boundary_refusal_handler,
    prompt_too_long_exception_handler,
    restricted_model_access_exception_handler,
    setup_custom_exception_handlers,
    setup_gcp_service_account,
    validation_exception_handler,
)
from ai.serving.rest.routes import mount_routes
from ai_gateway.api.client_disconnect import (
    ClientDisconnectedError,
    client_disconnected_exception_handler,
)
from ai_gateway.api.feature_category import get_feature_categories
from ai_gateway.api.middleware import (
    ActorLimitMiddleware,
    MiddlewareAuthentication,
    ModelConfigMiddleware,
    RequestBodyLimitMiddleware,
)
from ai_gateway.code_suggestions.processing.pre import PromptTooLongError
from ai_gateway.config import (
    Config,
    ConfigAuth,
    ConfigGoogleCloudPlatform,
    ConfigInternalEvent,
    ConfigRequestBodyLimit,
)
from ai_gateway.container import ContainerApplication
from ai_gateway.model_selection import ModelBoundaryRefusal, RestrictedModelAccessError
from ai_gateway.models import ModelAPIError
from ai_gateway.models.base import ModelAPICallError
from ai_gateway.structured_logging import setup_logging
from lib.aws_assume_role import AssumeRoleError


def _flatten_routes(app: FastAPI) -> list[RouteContext]:
    """fastapi>=0.130 no longer flattens included routers into `app.routes` directly; `iter_route_contexts` walks them
    and resolves each route's final (prefix-applied) `path`/`methods`."""
    return [ctx for ctx in iter_route_contexts(app.routes) if ctx.methods]


_ROUTES_V1 = [
    ("/v1/embeddings/code_embeddings", ["POST"]),
]

_ROUTES_V2 = [
    ("/v2/code/completions", ["POST"]),
    ("/v2/completions", ["POST"]),  # legacy path
    ("/v2/code/generations", ["POST"]),
    ("/v2/chat/agent", ["POST"]),
]

_ROUTES_V3 = [
    ("/v3/code/completions", ["POST"]),
]

_ROUTES_V4 = [
    ("/v4/code/suggestions", ["POST"]),
]

# Infrastructure routes that don't belong to a product feature
_ROUTES_WITHOUT_FEATURE_CATEGORY = {
    "/monitoring/healthz",
    "/monitoring/ready",
}


@pytest.fixture(scope="module")
def unused_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return port


@pytest.fixture(name="config")
def config_fixture(vertex_project: str):
    return Config(
        google_cloud_platform=ConfigGoogleCloudPlatform(project=vertex_project)
    )


@pytest.fixture(name="app")
def app_fixture():
    return FastAPI()


@pytest.fixture(name="auth_enabled", scope="session")
def auth_enabled_fixture():
    # pylint: disable=direct-environment-variable-reference
    return os.environ.get("AIGW_AUTH__BYPASS_EXTERNAL", "False") == "False"
    # pylint: enable=direct-environment-variable-reference


@pytest.fixture(name="fastapi_server_app", scope="session")
def fastapi_server_app_fixture(auth_enabled) -> FastAPI:
    config = Config(_env_file=None, auth=ConfigAuth(bypass_external=not auth_enabled))
    fast_api_container = ContainerApplication()
    fast_api_container.wire(
        modules=[
            "ai_gateway.api.v1.search.docs",
            "ai_gateway.api.v2.code.completions",
            "ai_gateway.api.v3.code.completions",
            "ai_gateway.api.v4.code.suggestions",
            "ai.apps.aigw.server",
            "ai_gateway.api.monitoring",
            "ai_gateway.async_dependency_resolver",
        ],
    )

    fast_api_container.config.from_dict(config.model_dump())
    setup_logging(
        config.logging, custom_models_enabled=False, cache_logger_on_first_use=False
    )
    return create_fast_api_server(config)


@pytest.mark.parametrize(
    "routes_expected", [_ROUTES_V1, _ROUTES_V2, _ROUTES_V3, _ROUTES_V4]
)
class TestServerRoutes:
    def test_routes_available(
        self,
        fastapi_server_app: FastAPI,
        routes_expected: list,
    ):
        routes_expected = [
            (path, method) for path, methods in routes_expected for method in methods
        ]

        routes_actual = [
            (route.path, method)
            for route in _flatten_routes(fastapi_server_app)
            for method in route.methods or []
        ]

        assert set(routes_expected).issubset(routes_actual)

    def test_routes_reachable(
        self,
        fastapi_server_app: FastAPI,
        auth_enabled: bool,
        routes_expected: list,
    ):
        client = TestClient(fastapi_server_app)

        routes_expected = [
            (path, method) for path, methods in routes_expected for method in methods
        ]

        for path, method in routes_expected:
            res = client.request(method, path)
            if auth_enabled:
                assert res.status_code == 401
            elif method == "POST":
                # We're checking the route availability only
                assert res.status_code == 422
            else:
                assert False


def test_mount_routes():
    app = FastAPI()
    mount_routes(app)

    routes = _flatten_routes(app)
    assert any(route.path == "/v2/code/completions" for route in routes)
    assert any(route.path == "/v1/models/definitions" for route in routes)
    assert any(route.path == "/v3/code/completions" for route in routes)
    assert any(route.path == "/v4/code/suggestions" for route in routes)
    assert any(route.path == "/monitoring/healthz" for route in routes)


def test_every_route_has_feature_category():
    app = FastAPI()
    mount_routes(app)

    # Built-in docs routes (/docs, /openapi.json, ...) are plain Starlette routes, not APIRoute
    api_routes = [
        route
        for route in _flatten_routes(app)
        if isinstance(route.original_route, APIRoute)
    ]

    # Keep the exemption list free of stale entries
    assert _ROUTES_WITHOUT_FEATURE_CATEGORY <= {route.path for route in api_routes}

    missing = sorted(
        route.path
        for route in api_routes
        if route.path not in _ROUTES_WITHOUT_FEATURE_CATEGORY
        and not get_feature_categories(route.endpoint)
    )

    assert not missing, (
        f"Add @feature_category or @feature_categories to these routes: {missing}"
    )


def test_actor_limits_run_after_authentication(fastapi_server_app):
    middleware = fastapi_server_app.user_middleware
    authentication = next(
        i for i, m in enumerate(middleware) if isinstance(m, MiddlewareAuthentication)
    )
    body_limit = next(
        i for i, m in enumerate(middleware) if m.cls is RequestBodyLimitMiddleware
    )
    actor_limits = [
        i for i, m in enumerate(middleware) if m.cls is ActorLimitMiddleware
    ]
    model_config = next(
        i for i, m in enumerate(middleware) if m.cls is ModelConfigMiddleware
    )

    assert authentication < body_limit < min(actor_limits)
    assert max(actor_limits) < model_config


def test_each_route_group_has_its_own_actor_limit(fastapi_server_app):
    controls = [
        (m.kwargs["control_name"], m.kwargs["path_prefixes"], m.kwargs["limits"])
        for m in fastapi_server_app.user_middleware
        if m.cls is ActorLimitMiddleware
    ]
    config = fastapi_server_app.state.config

    assert controls == [
        (
            "code_suggestions_actor_limit",
            ("/v2/completions", "/v2/code/", "/v3/code/", "/v4/code/"),
            config.code_suggestions,
        ),
        (
            "prompts_actor_limit",
            ("/v1/prompts/", "/v2/prompts/"),
            config.prompts,
        ),
        (
            "proxy_actor_limit",
            ("/v1/proxy/",),
            config.proxy_endpoints,
        ),
    ]


def test_body_cap_applies_only_to_code_suggestion_routes(fastapi_server_app):
    # Prompt bodies may exceed 600 KB, so the body cap must not inherit the prompt prefixes.
    (body_limit,) = [
        m.kwargs
        for m in fastapi_server_app.user_middleware
        if m.cls is RequestBodyLimitMiddleware
    ]

    assert body_limit == {
        "max_bytes": 600_000,
        "path_prefixes": ("/v2/completions", "/v2/code/", "/v3/code/", "/v4/code/"),
    }


@pytest.mark.parametrize(
    ("max_bytes", "general_limits"),
    [
        (0, []),
        (
            16_777_216,
            [
                {
                    "max_bytes": 16_777_216,
                    "path_prefixes": ("/",),
                    "excluded_prefixes": ("/v1/proxy/",),
                }
            ],
        ),
    ],
    ids=["off by default", "set"],
)
def test_request_body_limit_covers_every_route_except_the_proxy_routes(
    max_bytes, general_limits
):
    config = Config(
        _env_file=None, request_body_limit=ConfigRequestBodyLimit(max_bytes=max_bytes)
    )

    app = create_fast_api_server(config)

    body_limits = [
        m.kwargs for m in app.user_middleware if m.cls is RequestBodyLimitMiddleware
    ]
    code_suggestions_limit = {
        "max_bytes": 600_000,
        "path_prefixes": ("/v2/completions", "/v2/code/", "/v3/code/", "/v4/code/"),
    }
    assert body_limits == [code_suggestions_limit, *general_limits]


def test_request_body_limit_reads_its_environment_variable(monkeypatch):
    monkeypatch.setenv("AIGW_REQUEST_BODY_LIMIT__MAX_BYTES", "16777216")

    assert Config(_env_file=None).request_body_limit.max_bytes == 16_777_216


def test_setup_prometheus_fastapi_instrumentator():
    app = FastAPI()
    server.setup_prometheus_fastapi_instrumentator(app)

    assert any(
        "Prometheus" in middleware.cls.__name__ for middleware in app.user_middleware
    )


@pytest.mark.asyncio
async def test_lifespan(config, app, unused_port, monkeypatch, vertex_project):
    mock_credentials = MagicMock()
    mock_credentials.client_id = "mocked_client_id"

    def mock_default(*_args, **_kwargs):
        return (mock_credentials, "mocked_project_id")

    monkeypatch.setattr("google.auth.default", mock_default)

    mock_container_app = MagicMock(spec=ContainerApplication)
    # Mock the usage_quota service chain for cleanup
    mock_service = MagicMock()
    mock_service.aclose = AsyncMock()
    mock_container_app.return_value.usage_quota.service.return_value = mock_service

    monkeypatch.setattr("ai.apps.aigw.server.ContainerApplication", mock_container_app)
    monkeypatch.setattr(asyncio, "get_running_loop", MagicMock())

    config.fastapi.metrics_port = unused_port

    app.state.config = config

    async with server.lifespan(app):
        mock_container_app.assert_called_once()
        mock_container_app.return_value.config.from_dict.assert_called_once_with(
            config.model_dump()
        )

        if config.instrumentator.thread_monitoring_enabled:
            asyncio.get_running_loop.assert_called_once()

        assert litellm.vertex_project == vertex_project

    # Verify cleanup was called after lifespan exits
    mock_service.aclose.assert_called_once()


def test_cloud_connector_auth_provider_in_app_state():
    config = Config(_env_file=None, auth=ConfigAuth(bypass_external=True))

    with patch("gitlab_cloud_connector.cloud_connector_ready", return_value=True):
        app = create_fast_api_server(config)

    assert hasattr(app.state, "cloud_connector_auth_provider")
    assert app.state.cloud_connector_auth_provider is not None


@pytest.mark.parametrize(
    ("custom_models_enabled", "portal_url", "expects_customers_dot"),
    [
        pytest.param("false", None, True, id="saas_default_url"),
        pytest.param("false", "https://cdot.example.com", True, id="saas_explicit"),
        pytest.param("true", None, False, id="self_hosted_default_url"),
        pytest.param("true", "", False, id="self_hosted_empty_url"),
        pytest.param(
            "true", "https://cdot.example.com", True, id="self_hosted_explicit"
        ),
        pytest.param(
            "true",
            "https://customers.gitlab.com",
            True,
            id="self_hosted_explicit_default_value",
        ),
    ],
)
def test_cloud_connector_customers_dot_provider(
    monkeypatch, custom_models_enabled, portal_url, expects_customers_dot
):
    monkeypatch.setenv("AIGW_CUSTOM_MODELS__ENABLED", custom_models_enabled)
    if portal_url is None:
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
    else:
        monkeypatch.setenv("AIGW_CUSTOMER_PORTAL_URL", portal_url)

    config = Config(_env_file=None, auth=ConfigAuth(bypass_external=True))
    app = create_fast_api_server(config)

    expected = {"Gitlab": config.gitlab_url}
    if expects_customers_dot:
        expected["CustomersDot"] = portal_url or "https://customers.gitlab.com"

    providers = app.state.cloud_connector_auth_provider.providers
    assert providers[1].oidc_providers == expected


def test_middleware_authentication(fastapi_server_app: FastAPI, auth_enabled: bool):
    client = TestClient(fastapi_server_app)

    response = client.post("/v2/chat/agent")
    if auth_enabled:
        assert response.status_code == 401
    else:
        assert response.status_code == 422

    response = client.get("/monitoring/healthz")
    assert response.status_code == 200

    response = client.get("/v1/models/definitions")
    assert response.status_code == 200


def test_middleware_log_request(fastapi_server_app: FastAPI):
    client = TestClient(fastapi_server_app)

    with capture_logs() as cap_logs:
        client.post("/v2/chat/agent")
        correlation_ids = [log.get("correlation_id") for log in cap_logs]
        assert len(correlation_ids) > 0


@pytest.mark.usefixtures("fastapi_server_app", "custom_models_gateway")
@pytest.mark.parametrize(
    "test_path,expected", [("/v2/chat/agent", True), ("/monitoring/healthz", False)]
)
def test_middleware_model_config(test_path, expected):
    config = Config(_env_file=None, auth=ConfigAuth(bypass_external=True))
    app = create_fast_api_server(config)
    client = TestClient(app)

    with patch(
        "ai_gateway.api.middleware.model_config.current_model_metadata_context"
    ) as mock_model_metadata_context:
        client.post(
            test_path,
            json={
                "model_metadata": {
                    "name": "gpt",
                    "provider": "custom_openai",
                    "endpoint": "http://test_model.com/",
                    "api_key": "test_api_key",
                    "identifier": "test_model_identifier",
                }
            },
        )
        if expected:
            mock_model_metadata_context.set.assert_called_once()
        else:
            mock_model_metadata_context.set.assert_not_called()


@pytest.mark.usefixtures("fastapi_server_app")
# The context must be built even when events are off: the proxy reads
# it on every request (#3222). internal_event.enabled only gates
# sending, in track_event.
@pytest.mark.parametrize("internal_events_enabled", [True, False])
@pytest.mark.parametrize(
    "test_path,expected", [("/v2/chat/agent", True), ("/monitoring/healthz", False)]
)
def test_middleware_internal_event(test_path, expected, internal_events_enabled):
    config = Config(
        _env_file=None,
        auth=ConfigAuth(bypass_external=True),
        internal_event=ConfigInternalEvent(enabled=internal_events_enabled),
    )
    app = create_fast_api_server(config)
    client = TestClient(app)

    with patch(
        "ai_gateway.api.middleware.internal_event.current_event_context"
    ) as mock_event_context:
        client.post(test_path)
        if expected:
            mock_event_context.set.assert_called_once()
        else:
            mock_event_context.set.assert_not_called()


@pytest.mark.usefixtures("fastapi_server_app")
@pytest.mark.parametrize(
    "test_path,expected", [("/v2/chat/agent", True), ("/monitoring/healthz", False)]
)
def test_middleware_distributed_trace_in_development(test_path, expected):
    """Test that distributed tracing works in development environment with langsmith-trace header."""
    config = Config(
        _env_file=None,
        auth=ConfigAuth(bypass_external=True),
        environment="development",
    )
    # pylint: disable=direct-environment-variable-reference
    with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"}):
        app = create_fast_api_server(config)
        client = TestClient(app)
        with patch(
            "ai_gateway.api.middleware.distributed_trace.tracing_context"
        ) as mock_tracing_context:
            client.post(
                test_path,
                headers={
                    "langsmith-trace": "20240808T090953171943Z18dfa1db-1dfc-4a48-aaf8-a139960955ce"
                },
            )
            # pylint: enable=direct-environment-variable-reference
            if expected:
                # Should be called with enabled=True in development
                mock_tracing_context.assert_called_once()
                call_args = mock_tracing_context.call_args
                assert call_args.kwargs["enabled"] is True
            else:
                mock_tracing_context.assert_not_called()


@pytest.mark.usefixtures("fastapi_server_app")
@pytest.mark.parametrize("test_path", ["/v2/chat/agent", "/monitoring/healthz"])
def test_middleware_distributed_trace_disabled_in_non_development(test_path):
    """Test that distributed tracing is disabled in non-development environments."""
    config = Config(
        _env_file=None,
        auth=ConfigAuth(bypass_external=True),
        environment="production",
    )
    # pylint: disable=direct-environment-variable-reference
    with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"}):
        app = create_fast_api_server(config)
        client = TestClient(app)
        with patch(
            "ai_gateway.api.middleware.distributed_trace.tracing_context"
        ) as mock_tracing_context:
            client.post(
                test_path,
                headers={
                    "langsmith-trace": "20240808T090953171943Z18dfa1db-1dfc-4a48-aaf8-a139960955ce"
                },
            )
            # pylint: enable=direct-environment-variable-reference
            if test_path == "/v2/chat/agent":
                # tracing_context should be called but with enabled=False in non-development environments
                mock_tracing_context.assert_called_once()
                call_args = mock_tracing_context.call_args
                assert call_args.kwargs["enabled"] is False
            else:
                # Health endpoint should skip tracing entirely
                mock_tracing_context.assert_not_called()


@pytest.mark.usefixtures("fastapi_server_app")
@pytest.mark.parametrize("test_path", ["/v2/chat/agent", "/monitoring/healthz"])
def test_middleware_distributed_trace_disabled_without_header(test_path):
    """Test that distributed tracing is disabled without langsmith-trace header."""
    config = Config(
        _env_file=None,
        auth=ConfigAuth(bypass_external=True),
        environment="development",
    )
    # pylint: disable=direct-environment-variable-reference
    with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"}):
        app = create_fast_api_server(config)
        client = TestClient(app)
        with patch(
            "ai_gateway.api.middleware.distributed_trace.tracing_context"
        ) as mock_tracing_context:
            client.post(test_path)  # No langsmith-trace header
            # pylint: enable=direct-environment-variable-reference
            if test_path == "/v2/chat/agent":
                # tracing_context should be called but with enabled=True and parent=None in development
                mock_tracing_context.assert_called_once_with(parent=None, enabled=True)
            else:
                # Health endpoint should skip tracing entirely
                mock_tracing_context.assert_not_called()


@pytest.mark.usefixtures("fastapi_server_app")
def test_middleware_feature_flag():
    config = Config(
        _env_file=None,
        auth=ConfigAuth(bypass_external=True),
    )
    app = create_fast_api_server(config)
    client = TestClient(app)

    with patch(
        "ai_gateway.api.middleware.feature_flag.current_feature_flag_context"
    ) as mock_feature_flag_context:
        client.post(
            "/v2/chat/agent",
            headers={"x-gitlab-enabled-feature-flags": "feature_a,feature_b"},
        )
        mock_feature_flag_context.set.assert_called_once_with(
            {"feature_a", "feature_b"}
        )


def test_setup_custom_exception_handlers(app, monkeypatch):
    mock_add_exception_handler = MagicMock()
    monkeypatch.setattr(app, "add_exception_handler", mock_add_exception_handler)

    setup_custom_exception_handlers(app)

    assert mock_add_exception_handler.mock_calls == [
        mock.call(StarletteHTTPException, custom_http_exception_handler),
        mock.call(PromptTooLongError, prompt_too_long_exception_handler),
        mock.call(ModelAPIError, model_api_exception_handler),
        mock.call(AssumeRoleError, assume_role_exception_handler),
        mock.call(RequestValidationError, validation_exception_handler),
        mock.call(
            RestrictedModelAccessError, restricted_model_access_exception_handler
        ),
        mock.call(ModelBoundaryRefusal, model_boundary_refusal_handler),
        mock.call(ClientDisconnectedError, client_disconnected_exception_handler),
    ]


def test_custom_http_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise StarletteHTTPException(status_code=400, detail="Test Exception")

    setup_custom_exception_handlers(app)

    client = TestClient(app)

    with patch("ai.apps.aigw.server.context") as mock_context:
        response = client.get("/test")

        mock_context.__setitem__.assert_called_once_with(
            "http_exception_details", "400: Test Exception"
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "Test Exception"}


def test_model_boundary_refusal_handler_logs_the_refusal_as_fields(app):
    @app.get("/test")
    def test_route():
        raise ModelBoundaryRefusal(
            "boundary.model", "acme", 7, "claude_opus_5", "acme doesn't allow it."
        )

    setup_custom_exception_handlers(app)

    with patch("ai.apps.aigw.server.context") as mock_context:
        response = TestClient(app).get("/test")

    mock_context.__setitem__.assert_called_once_with(
        "http_exception_details", "acme doesn't allow it."
    )
    mock_context.update.assert_called_once_with(
        {
            "model_boundary_outcome": "refused",
            "model_boundary_rule": "boundary.model",
            "model_boundary_set_by": "acme",
            "model_boundary_policy_version": 7,
            "model_boundary_requested_model": "claude_opus_5",
        }
    )
    assert response.status_code == 403


def test_client_disconnected_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise ClientDisconnectedError()

    setup_custom_exception_handlers(app)

    response = TestClient(app).get("/test")

    assert response.status_code == 499
    assert response.content == b""


def test_prompt_too_long_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise PromptTooLongError("the prompt size exceeds overall maximum length")

    setup_custom_exception_handlers(app)

    response = TestClient(app).get("/test")

    assert response.status_code == 422
    assert response.json() == {
        "detail": "the prompt size exceeds overall maximum length"
    }


def test_restricted_model_access_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise RestrictedModelAccessError()

    setup_custom_exception_handlers(app)

    response = TestClient(app).get("/test")

    assert response.status_code == 403
    assert response.json() == {"detail": "Model not available for this flow"}


def test_model_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise ModelAPIError("model call failed")

    setup_custom_exception_handlers(app)

    client = TestClient(app)
    response = client.get("/test")

    assert response.status_code == 503
    assert response.json() == {"detail": "Inference failed"}


def test_assume_role_exception_handler(app):
    @app.get("/test")
    def test_route():
        raise AssumeRoleError(
            "Failed to assume IAM role arn:aws:iam::123456789012:role/r: AccessDenied",
            role_arn="arn:aws:iam::123456789012:role/r",
            error_code="AccessDenied",
        )

    setup_custom_exception_handlers(app)

    response = TestClient(app).get("/test")

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Failed to assume the requested IAM role: AccessDenied"
    }
    assert "123456789012" not in response.text


def test_model_exception_handler_with_429_error(app):
    @app.get("/test")
    def test_route():
        class TestTooManyRequestsError(ModelAPICallError):
            code = 429

        error = TestTooManyRequestsError("Too many requests")
        raise error

    setup_custom_exception_handlers(app)

    client = TestClient(app)
    response = client.get("/test")

    assert response.status_code == 429
    assert response.json() == {"detail": "Too many requests. Please try again later."}


def test_model_exception_handler_propagates_retry_after_header(app):
    @app.get("/test")
    def test_route():
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {"retry-after": "30"}

        original_error = MagicMock()
        original_error.response = mock_response

        class TestTooManyRequestsError(ModelAPICallError):
            code = 429

        too_many_requests_error = TestTooManyRequestsError(
            "Too many requests", errors=(original_error,)
        )
        raise too_many_requests_error

    setup_custom_exception_handlers(app)

    client = TestClient(app)
    response = client.get("/test")

    assert "Retry-After" in response.headers
    assert response.headers["Retry-After"] == "30"


@pytest.mark.parametrize(
    ("service_account_json_key", "should_create_cred_file"),
    [
        (
            "",
            False,
        ),
        (
            '{ "type": "service_account" }',
            True,
        ),
    ],
)
def test_setup_gcp_service_account(service_account_json_key, should_create_cred_file):
    config = MagicMock(Config)
    google_cloud_platform = ConfigGoogleCloudPlatform
    config.google_cloud_platform = google_cloud_platform
    google_cloud_platform.service_account_json_key = service_account_json_key
    setup_gcp_service_account(config=config)

    if should_create_cred_file:
        # pylint: disable=direct-environment-variable-reference
        with open("/tmp/gcp-service-account.json", "r") as f:
            assert f.read() == service_account_json_key
        assert (
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
            == "/tmp/gcp-service-account.json"
        )
        # Cleanup
        os.remove("/tmp/gcp-service-account.json")
        del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
        # pylint: enable=direct-environment-variable-reference
    else:
        assert not os.path.exists("/tmp/gcp-service-account.json")


@patch("ai.apps.aigw.server.context")
@patch("ai.apps.aigw.server.can_log_request_data")
def test_validation_exception_handler_without_log_request_data(
    mock_can_log_request_data, mock_context, app
):
    @app.post("/test")
    def test_route(_required_field: str):
        return {"message": "success"}

    setup_custom_exception_handlers(app)
    mock_can_log_request_data.return_value = False
    client = TestClient(app)

    response = client.post("/test", json={})
    assert response.status_code == 422
    assert response.json() == {"detail": "Validation error"}
    assert not mock_context.__setitem__.called


@patch("ai.apps.aigw.server.context")
@patch("ai.apps.aigw.server.can_log_request_data")
def test_validation_exception_handler_with_log_request_data(
    mock_can_log_request_data, mock_context, app
):
    @app.post("/test")
    def test_route(_required_field: str):
        return {"message": "success"}

    setup_custom_exception_handlers(app)
    mock_can_log_request_data.return_value = True
    client = TestClient(app)

    response = client.post("/test", json={})
    assert response.status_code == 422
    assert "required_field" in str(response.json()["detail"])
    mock_context.__setitem__.assert_called_once()
    error_message = mock_context.__setitem__.call_args[0][1]
    assert "required_field" in error_message


@pytest.mark.asyncio
async def test_lifespan_wires_and_validates():
    # Pin that AIGW boots through wire_and_validate with the explicit module
    # list; a revert to bare wire() would silently drop the unresolved-marker
    # escalation.
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate") as mock_wire,
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        async with server.lifespan(app):
            pass

    mock_wire.assert_called_once_with(
        mock_container.return_value, modules=server.CONTAINER_APPLICATION_MODULES
    )


@contextmanager
def _lifespan_dependencies(load_model_catalog_side_effect=None):
    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
        patch(
            "ai.apps.aigw.server.load_model_catalog",
            side_effect=load_model_catalog_side_effect,
        ) as load_model_catalog,
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        yield load_model_catalog


def _lifespan_app() -> MagicMock:
    app = MagicMock()
    app.state.config.instrumentator.thread_monitoring_enabled = False
    return app


@pytest.mark.asyncio
async def test_lifespan_loads_the_model_catalog_before_serving():
    with _lifespan_dependencies() as load_model_catalog:
        async with server.lifespan(_lifespan_app()):
            load_model_catalog.assert_called_once_with()


@pytest.mark.asyncio
async def test_lifespan_does_not_serve_with_an_invalid_model_catalog():
    served = False

    with _lifespan_dependencies(ValueError("invalid catalog")):
        with pytest.raises(ValueError, match="invalid catalog"):
            async with server.lifespan(_lifespan_app()):
                served = True

    assert not served


@pytest.mark.asyncio
async def test_lifespan_snowplow_shutdown():
    """Verify that snowplow.client().shutdown() is called during lifespan teardown."""
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        async with server.lifespan(app):
            pass

    mock_container.return_value.snowplow.client.return_value.shutdown.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_snowplow_shutdown_exception():
    """Verify that an exception from snowplow.client().shutdown() is logged and swallowed."""
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        mock_container.return_value.snowplow.client.return_value.shutdown.side_effect = RuntimeError(
            "snowplow unavailable"
        )

        with capture_logs() as cap_logs:
            # Should not raise despite the shutdown() exception
            async with server.lifespan(app):
                pass

    warning_logs = [
        log
        for log in cap_logs
        if log.get("log_level") == "warning"
        and log.get("event") == "Failed to shutdown Snowplow client"
    ]
    assert len(warning_logs) == 1
    assert warning_logs[0]["error"] == "snowplow unavailable"


@pytest.mark.asyncio
async def test_lifespan_shutdown_order():
    """Verify that the unified event service shuts down after billing and before the Snowplow-based clients."""
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config
    order = []

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        container = mock_container.return_value
        container.usage_quota.service.return_value.aclose = AsyncMock()
        container.billing_event.client.return_value.shutdown.side_effect = lambda: (
            order.append("billing_event")
        )
        container.internal_event.unified_event_service.return_value.shutdown.side_effect = (
            lambda: order.append("unified_event_service")
        )
        container.internal_event.client.return_value.shutdown.side_effect = lambda: (
            order.append("internal_event")
        )
        container.snowplow.client.return_value.shutdown.side_effect = lambda: (
            order.append("snowplow")
        )
        async with server.lifespan(app):
            pass

    assert order == [
        "billing_event",
        "unified_event_service",
        "internal_event",
        "snowplow",
    ]


@pytest.mark.asyncio
async def test_lifespan_unified_event_service_shutdown_exception():
    """Verify that an exception from the unified event service shutdown is logged and swallowed."""
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        mock_container.return_value.internal_event.unified_event_service.return_value.shutdown.side_effect = RuntimeError(
            "sidecar unavailable"
        )

        with capture_logs() as cap_logs:
            async with server.lifespan(app):
                pass

    warning_logs = [
        log
        for log in cap_logs
        if log.get("log_level") == "warning"
        and log.get("event") == "Failed to shutdown unified event service"
    ]
    assert len(warning_logs) == 1
    assert warning_logs[0]["error"] == "sidecar unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client", "event"),
    [
        ("billing_event", "Failed to shutdown billing events client"),
        ("internal_event", "Failed to shutdown internal events client"),
    ],
)
async def test_lifespan_client_shutdown_exception(client, event):
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = False
    app = MagicMock()
    app.state.config = config

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        shutdown = getattr(mock_container.return_value, client).client.return_value
        shutdown.shutdown.side_effect = RuntimeError("unavailable")

        with capture_logs() as cap_logs:
            async with server.lifespan(app):
                pass

    assert [log["error"] for log in cap_logs if log.get("event") == event] == [
        "unavailable"
    ]


@pytest.mark.asyncio
async def test_lifespan_starts_thread_monitoring():
    config = MagicMock()
    config.instrumentator.thread_monitoring_enabled = True
    config.instrumentator.thread_monitoring_interval = 7
    app = MagicMock()
    app.state.config = config
    loop = MagicMock()

    with (
        patch("ai.apps.aigw.server.ContainerApplication") as mock_container,
        patch("ai.apps.aigw.server.wire_and_validate"),
        patch("ai.apps.aigw.server.discover_feature_prompts"),
        patch("ai.apps.aigw.server.setup_litellm"),
        patch("ai.apps.aigw.server.asyncio.get_running_loop", return_value=loop),
        patch(
            "ai.apps.aigw.server.monitor_threads", new_callable=MagicMock
        ) as mock_monitor_threads,
    ):
        mock_container.return_value.usage_quota.service.return_value.aclose = (
            AsyncMock()
        )
        async with server.lifespan(app):
            pass

    mock_monitor_threads.assert_called_once_with(loop, interval=7)
    loop.create_task.assert_called_once_with(mock_monitor_threads.return_value)


def test_deprecated_paths_reexport_create_fast_api_server():
    import ai_gateway.api  # pylint: disable=import-outside-toplevel
    import ai_gateway.api.server  # pylint: disable=import-outside-toplevel

    with pytest.warns(DeprecationWarning, match="ai.apps.aigw.server"):
        deprecated = importlib.reload(ai_gateway.api.server)
    with pytest.warns(DeprecationWarning, match="ai.apps.aigw.server"):
        from_package = ai_gateway.api.create_fast_api_server

    assert deprecated.create_fast_api_server is create_fast_api_server
    assert from_package is create_fast_api_server
    assert (
        deprecated.CONTAINER_APPLICATION_MODULES is server.CONTAINER_APPLICATION_MODULES
    )
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        getattr(ai_gateway.api, "missing")
