from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, GitLabUnitPrimitive, UserClaims
from starlette.middleware import Middleware
from starlette_context.middleware import RawContextMiddleware

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.middleware import (
    AccessLogMiddleware,
    InternalEventMiddleware,
    MiddlewareAuthentication,
)
from ai_gateway.api.middleware.model_config import ModelConfigMiddleware
from ai_gateway.api.v1.proxy.request import (
    EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS,
)
from ai_gateway.proxy.clients import ProxyModel
from lib.billing_events.client import BillingEvent
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
)
from tests.api.v1.proxy.conftest import (
    SM_PROXY_ANTHROPIC_MESSAGE,
    SM_PROXY_CUSTOMERS_DOT,
    SM_PROXY_INSTANCE_UID,
    SelfManagedProxyApp,
    SelfManagedProxyCliTokenCases,
    sm_proxy_post_route,
)


@pytest.fixture(name="mock_proxy_model")
def mock_proxy_model_fixture():
    """Mock ProxyModel for testing."""
    return ProxyModel(
        base_url="https://api.anthropic.com",
        model_name="claude-3-5-haiku-20241022",
        upstream_path="/v1/messages",
        stream=False,
        upstream_service="anthropic",
        headers_to_upstream={"x-api-key": "test"},
        allowed_upstream_models=["claude-3-5-haiku-20241022"],
        allowed_headers_to_upstream=[],
        allowed_headers_to_downstream=[],
    )


@pytest.fixture(name="proxy_upstream_response")
def proxy_upstream_response_fixture() -> dict:
    return {
        "model": "claude-3-5-haiku-20241022",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": "Hello!",
            }
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 1,
            "cache_creation_input_tokens": 2,
            "cache_read_input_tokens": 3,
            "output_tokens": 4,
        },
    }


class TestProxyAnthropic:
    def test_successful_request(
        self,
        mock_client,
        mock_track_internal_event,
        unit_primitive,
        mock_proxy_model,
    ):
        with (
            patch(
                "ai_gateway.proxy.clients.ProxyClient.proxy",
                return_value={"response": "test"},
            ),
            patch(
                "ai_gateway.proxy.clients.AnthropicProxyModelFactory.factory",
                new_callable=AsyncMock,
                return_value=mock_proxy_model,
            ),
        ):
            response = mock_client.post(
                "/proxy/anthropic/",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-Gitlab-Unit-Primitive": unit_primitive,
                    "X-Gitlab-Instance-Id": "1",
                    "X-Gitlab-Project-Id": "1",
                    "X-Gitlab-Namespace-Id": "1",
                    "x-gitlab-root-namespace-id": "1",
                },
                json={
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Hi, how are you?"}],
                    "stream": "true",
                },
            )

        assert response.status_code == 200
        assert response.json() == {"response": "test"}

        mock_track_internal_event.assert_called_once_with(
            f"request_{unit_primitive}",
            category="ai_gateway.api.v1.proxy.anthropic",
        )

    @pytest.mark.usefixtures("mock_proxy_async_client")
    def test_billing_event(
        self,
        mock_client,
        mock_send_billing_event,
        unit_primitive,
        mock_proxy_model,
    ):
        with (
            patch(
                "ai_gateway.proxy.clients.AnthropicProxyModelFactory.factory",
                new_callable=AsyncMock,
                return_value=mock_proxy_model,
            ),
        ):
            response = mock_client.post(
                "/proxy/anthropic/",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-Gitlab-Unit-Primitive": unit_primitive,
                    "X-Gitlab-Instance-Id": "1",
                    "X-Gitlab-Project-Id": "1",
                    "X-Gitlab-Namespace-Id": "1",
                    "x-gitlab-root-namespace-id": "1",
                },
                json={
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Hi, how are you?"}],
                    "stream": False,
                },
            )

        assert response.status_code == 200

        mock_send_billing_event.assert_called_once_with(
            ANY,
            BillingEvent.AIGW_PROXY_USE,
            "ai_gateway.proxy.clients.base",
            unit_of_measure="request",
            quantity=1,
            metadata={
                "feature_qualified_name": "ai_gateway_proxy_use",
                "feature_ai_catalog_item": False,
                "execution_environment": "duo_agent_platform",
                "llm_operations": [
                    {
                        "token_count": 10,
                        "model_id": "claude-3-5-haiku-20241022",
                        "model_engine": "anthropic",
                        "model_provider": "anthropic",
                        "model_vendor": "anthropic",
                        "prompt_tokens": 6,
                        "completion_tokens": 4,
                        "agent_name": None,
                        "cache_read_tokens": 3,
                        "cache_write_tokens": 2,
                        "operation_type": "standard",
                        "completed_at": ANY,
                    }
                ],
                "tool_names": [],
                "orbit_called": False,
            },
        )


class TestUnauthorizedScopes:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(scopes=["unauthorized_scope"]),
        )

    def test_failed_authorization_scope(
        self, mock_client, proxy_headers, mock_proxy_model
    ):
        with (
            patch("ai_gateway.proxy.clients.ProxyClient.proxy"),
            patch(
                "ai_gateway.proxy.clients.AnthropicProxyModelFactory.factory",
                new_callable=AsyncMock,
                return_value=mock_proxy_model,
            ),
        ):
            headers = {
                **proxy_headers,
                "X-Gitlab-Unit-Primitive": GitLabUnitPrimitive.EXPLAIN_VULNERABILITY,
            }
            response = mock_client.post(
                "/proxy/anthropic/",
                headers=headers,
                json={
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Hi, how are you?"}],
                    "stream": "true",
                },
            )

        assert response.status_code == 403
        assert response.json() == {
            "detail": "Unauthorized to access explain_vulnerability"
        }


class TestDataMismatch:
    @pytest.mark.parametrize(
        "header_key,header_value,expected_status,expected_detail",
        [
            (
                "X-Gitlab-Instance-Id",
                "999",
                401,
                "Header mismatch",
            ),
            (
                "X-Gitlab-Project-Id",
                "999",
                403,
                "Gitlab project id mismatch",
            ),
            (
                "X-Gitlab-Namespace-Id",
                "999",
                403,
                "Gitlab namespace id mismatch",
            ),
            (
                "x-gitlab-root-namespace-id",
                "999",
                403,
                "Gitlab root namespace id mismatch",
            ),
        ],
    )
    def test_header_mismatch(
        self,
        mock_client,
        proxy_headers,
        header_key,
        header_value,
        expected_status,
        expected_detail,
        mock_proxy_model,
    ):
        """Test that mismatched headers are rejected with appropriate status codes."""
        with (
            patch("ai_gateway.proxy.clients.ProxyClient.proxy"),
            patch(
                "ai_gateway.proxy.clients.AnthropicProxyModelFactory.factory",
                new_callable=AsyncMock,
                return_value=mock_proxy_model,
            ),
        ):
            headers = {
                **proxy_headers,
                "X-Gitlab-Unit-Primitive": GitLabUnitPrimitive.ASK_BUILD,
            }
            # Override the header with mismatched value
            headers[header_key] = header_value

            response = mock_client.post(
                "/proxy/anthropic/",
                headers=headers,
                json={
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Hi, how are you?"}],
                    "stream": "true",
                },
            )

            assert response.status_code == expected_status
            response_json = response.json()
            if expected_status == 401:
                assert expected_detail in response_json["error"]
            else:
                assert response_json == {"detail": expected_detail}


class TestUsageQuotaWithModelName:
    """Tests for usage quota integration with model_name parameter."""

    @pytest.mark.parametrize(
        "model_name",
        [
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
        ],
    )
    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_passes_model_name_to_usage_quota_service(
        self,
        mock_client,
        proxy_headers,
        unit_primitive,
        model_name,
    ):
        """Test that model_name from ProxyModel is passed to usage quota service."""
        mock_proxy_model = ProxyModel(
            base_url="https://api.anthropic.com",
            model_name=model_name,
            upstream_path="/v1/messages",
            stream=False,
            upstream_service="anthropic",
            headers_to_upstream={"x-api-key": "test"},
            allowed_upstream_models=[model_name],
            allowed_headers_to_upstream=[],
            allowed_headers_to_downstream=[],
        )

        with (
            patch(
                "ai_gateway.proxy.clients.ProxyClient.proxy",
                return_value={"response": "test"},
            ),
            patch(
                "ai_gateway.proxy.clients.AnthropicProxyModelFactory.factory",
                new_callable=AsyncMock,
                return_value=mock_proxy_model,
            ),
            patch(
                "lib.usage_quota.service.UsageQuotaService.execute",
                new_callable=AsyncMock,
            ) as mock_usage_quota_execute,
        ):
            headers = {**proxy_headers, "X-Gitlab-Unit-Primitive": unit_primitive}
            response = mock_client.post(
                "/proxy/anthropic/",
                headers=headers,
                json={
                    "model": model_name,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )

            assert response.status_code == 200

            # Verify usage quota service was called with model metadata
            mock_usage_quota_execute.assert_called_once()
            call_args = mock_usage_quota_execute.call_args
            model_metadata = call_args[1]["model_metadata"]
            assert model_metadata is not None
            assert model_metadata.name == model_name


COM_PROXY_HEADERS = (
    "x-gitlab-model",
    "x-gitlab-model-provider",
    "x-gitlab-policy-version",
)


COM_PROXY_BOUNDARY = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [
        {
            "set_by": "acme",
            "policy_version": 3776,
            "countries": ["CN"],
            "models": ["claude_opus_5"],
            "reasons": {"claude_opus_5": "cost"},
        }
    ],
}


def _com_proxy_post(client, proxy_headers, unit_primitive, model="claude-sonnet-4-6"):
    return client.post(
        "/proxy/anthropic/v1/messages",
        headers={
            **proxy_headers,
            "X-Gitlab-Unit-Primitive": unit_primitive.value,
            "X-Gitlab-Realm": "saas",
        },
        json={
            "model": model,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )


def _com_proxy_ran(response) -> dict[str, list[str]]:
    return {name: response.headers.get_list(name) for name in COM_PROXY_HEADERS}


COM_PROXY_SAYS_WHAT_RAN = {
    "x-gitlab-model": ["claude_sonnet_4_6"],
    "x-gitlab-model-provider": ["Anthropic"],
    "x-gitlab-policy-version": ["3776"],
}


class TestComProxyBoundaryHeaders:
    """What ran, on ``/v1/proxy/*`` on GitLab.com, through the app, the real proxy router and the real catalog.

    The token is the one the gateway mints for a .com client: issuer ``gitlab-ai-gateway``, realm ``saas``, and the boundary
    in its ``gitlab_model_boundary`` claim.
    """

    @pytest.fixture(autouse=True)
    def anthropic_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    @pytest.fixture(name="test_client", scope="class")
    def test_client_fixture(self, fast_api_router, stub_auth_provider):
        app = FastAPI(
            middleware=[
                Middleware(RawContextMiddleware),
                Middleware(AccessLogMiddleware, skip_endpoints=[]),
                MiddlewareAuthentication(stub_auth_provider, False, None),
                Middleware(
                    InternalEventMiddleware, skip_endpoints=[], environment="test"
                ),
                Middleware(ModelConfigMiddleware),
            ]
        )
        setup_custom_exception_handlers(app)
        app.include_router(fast_api_router)
        return TestClient(app)

    @pytest.fixture(name="claims_extra")
    def claims_extra_fixture(self) -> dict[str, Any]:
        return {MODEL_BOUNDARY_CLAIM: COM_PROXY_BOUNDARY}

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self, claims_extra):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys(),
                gitlab_realm="saas",
                issuer="gitlab-ai-gateway",
                extra={
                    "gitlab_project_id": "1",
                    "gitlab_namespace_id": "1",
                    "gitlab_root_namespace_id": "1",
                    **claims_extra,
                },
            ),
        )

    @pytest.mark.usefixtures("mock_track_internal_event", "mock_send_billing_event")
    class TestComProxyWithMockedModelResponses:
        """The proxy client is the mock that never reaches an upstream."""

        @pytest.fixture(name="config_values")
        def config_values_fixture(self):
            return {"mock_model_responses": True}

        def test_names_the_catalog_entry(
            self, mock_client, proxy_headers, unit_primitive
        ):
            response = _com_proxy_post(mock_client, proxy_headers, unit_primitive)

            assert response.status_code == 200
            assert response.json() == {"response": "mocked"}
            assert _com_proxy_ran(response) == COM_PROXY_SAYS_WHAT_RAN

        def test_a_refusal_names_nothing(
            self, mock_client, proxy_headers, unit_primitive
        ):
            response = _com_proxy_post(
                mock_client, proxy_headers, unit_primitive, "claude-opus-5"
            )

            assert response.status_code == 403
            assert _com_proxy_ran(response) == {name: [] for name in COM_PROXY_HEADERS}

        @pytest.mark.parametrize("claims_extra", [{}])
        def test_no_boundary_names_nothing(
            self, mock_client, proxy_headers, unit_primitive
        ):
            response = _com_proxy_post(mock_client, proxy_headers, unit_primitive)

            assert response.status_code == 200
            assert _com_proxy_ran(response) == {name: [] for name in COM_PROXY_HEADERS}

    @pytest.mark.usefixtures(
        "mock_proxy_async_client",
        "mock_track_internal_event",
        "mock_send_billing_event",
    )
    class TestComProxyWithTheRealClient:
        """The real proxy client, against a mocked HTTP client."""

        def test_names_the_catalog_entry(
            self, mock_client, proxy_headers, unit_primitive
        ):
            response = _com_proxy_post(mock_client, proxy_headers, unit_primitive)

            assert response.status_code == 200
            assert _com_proxy_ran(response) == COM_PROXY_SAYS_WHAT_RAN

    @pytest.mark.usefixtures(
        "mock_proxy_async_client",
        "mock_track_internal_event",
        "mock_send_billing_event",
    )
    class TestComProxyUpstreamError:
        """A provider's error is no answer, so it names no model; the boundary confirmation still goes out."""

        @pytest.mark.parametrize("status_code", [429, 503])
        def test_names_no_model(
            self,
            mock_client,
            mock_proxy_async_client,
            proxy_headers,
            unit_primitive,
            status_code,
        ):
            error = httpx.Response(
                status_code=status_code,
                json={"type": "error", "error": {"type": "overloaded_error"}},
                request=Mock(),
            )
            mock_proxy_async_client.send.return_value = error
            mock_proxy_async_client.request.return_value = error

            response = _com_proxy_post(mock_client, proxy_headers, unit_primitive)

            assert response.status_code == status_code
            assert response.headers.get_list("x-gitlab-model-boundary-applied") == [
                "v1:3776"
            ]
            assert _com_proxy_ran(response) == {name: [] for name in COM_PROXY_HEADERS}


class TestSelfManagedProxyBoundaryRoutes(SelfManagedProxyApp):
    """The model boundary on ``/v1/proxy/*`` for a self-managed instance, through the app and the real proxy router.

    The token is shaped like the one Rails gets from CustomersDot: issuer CustomersDot, realm ``self-managed`` and a
    ``gitlab_instance_uid``. CustomersDot tokens can't carry the boundary, so it travels in ``x-gitlab-model-boundary``
    beside the token. The router's ``verify_project_namespace_metadata`` is not patched: it compares the token's uid with
    ``X-Gitlab-Instance-Id``. The upstream HTTP client is mocked, so nothing leaves the process.
    """

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys(),
                gitlab_realm="self-managed",
                gitlab_instance_uid=SM_PROXY_INSTANCE_UID,
                issuer=SM_PROXY_CUSTOMERS_DOT,
                extra={},
            ),
        )

    @pytest.fixture(name="proxy_upstream_response")
    def proxy_upstream_response_fixture(self) -> dict:
        return SM_PROXY_ANTHROPIC_MESSAGE

    @pytest.mark.usefixtures(
        "mock_proxy_async_client",
        "mock_track_internal_event",
        "mock_send_billing_event",
    )
    class TestSelfManagedProxyBoundary:
        def test_self_managed_proxy_boundary_refuses_a_blocked_model(
            self, mock_client, headers, mock_proxy_async_client
        ):
            response = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-opus-5"
            )

            assert response.status_code == 403
            body = response.json()
            assert "detail" not in body
            assert body["error"] == "model_not_allowed"
            assert body["rule"] == "boundary.model"
            assert body["set_by"] == "acme"
            assert body["policy_version"] == 7
            assert body["requested_model"] == "claude_opus_5"
            mock_proxy_async_client.send.assert_not_called()

        def test_self_managed_proxy_boundary_lets_an_allowed_model_reach_the_upstream(
            self, mock_client, headers, mock_proxy_async_client
        ):
            response = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-sonnet-4-6"
            )

            assert response.status_code == 200
            assert response.json()["content"][0]["text"] == "Hello!"
            mock_proxy_async_client.send.assert_called_once()

        def test_self_managed_proxy_boundary_confirms_the_boundary_it_applied(
            self, mock_client, headers
        ):
            refused = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-opus-5"
            )
            allowed = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-sonnet-4-6"
            )

            assert refused.status_code == 403
            assert refused.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == [
                "v1:11,7"
            ]
            assert allowed.status_code == 200
            assert allowed.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == [
                "v1:11,7"
            ]

        def test_self_managed_proxy_boundary_confirms_a_streamed_response(
            self, mock_client, headers, mock_proxy_async_client
        ):
            response = mock_client.post(
                "/proxy/anthropic/v1/messages",
                headers=headers,
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )

            assert response.status_code == 200
            assert mock_proxy_async_client.send.call_args.kwargs.get("stream") is True
            assert "Hello!" in response.text
            assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == [
                "v1:11,7"
            ]

        def test_self_managed_proxy_boundary_keeps_the_upstream_instance_uid_check(
            self, mock_client, headers, mock_proxy_async_client
        ):
            headers = {**headers, "X-Gitlab-Instance-Id": "another-instance"}

            response = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-opus-5"
            )

            assert response.status_code == 403
            assert response.json() == {"detail": "Gitlab instance uid mismatch"}
            mock_proxy_async_client.send.assert_not_called()

    @pytest.mark.usefixtures(
        "mock_proxy_async_client",
        "mock_track_internal_event",
        "mock_send_billing_event",
    )
    class TestSelfManagedProxyBoundaryUpstreamConfirmation:
        """A provider can't confirm the boundary for the gateway: its copy of the header never reaches the client.

        The pass-through doesn't forward it today; the middleware also drops any copy
        (``TestModelBoundaryConfirmation`` in ``test_authentication.py``).
        """

        @pytest.fixture(name="proxy_proxy_upstream_response_headers")
        def proxy_proxy_upstream_response_headers_fixture(self) -> dict:
            return {MODEL_BOUNDARY_APPLIED_HEADER: "v1:11,7"}

        def test_self_managed_proxy_boundary_upstream_copy_never_reaches_the_client(
            self, mock_client, headers
        ):
            with_boundary = sm_proxy_post_route(
                mock_client, headers, "anthropic", "claude-sonnet-4-6"
            )
            without = sm_proxy_post_route(
                mock_client,
                {k: v for k, v in headers.items() if k != MODEL_BOUNDARY_HEADER},
                "anthropic",
                "claude-sonnet-4-6",
            )

            assert with_boundary.status_code == 200
            assert with_boundary.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == [
                "v1:11,7"
            ]
            assert without.status_code == 200
            assert without.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == []


SM_HEADERS_HEADERS = (
    "x-gitlab-model",
    "x-gitlab-model-provider",
    "x-gitlab-policy-version",
)


def _sm_headers_post(client, headers: dict[str, str], model: str):
    return client.post(
        "/proxy/anthropic/v1/messages",
        headers=headers,
        json={
            "model": model,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )


def _sm_headers_ran(response) -> dict[str, list[str]]:
    return {name: response.headers.get_list(name) for name in SM_HEADERS_HEADERS}


class TestSelfManagedProxyServedHeaders(SelfManagedProxyApp):
    """What ran, on ``/v1/proxy/*`` for a self-managed instance, through the app and the real proxy router.

    The token is shaped like the one Rails gets from CustomersDot (issuer CustomersDot, realm ``self-managed``, a
    ``gitlab_instance_uid``), with the boundary in ``x-gitlab-model-boundary`` beside it, and the router's pinned instance
    check is not patched. An end-to-end check against an instance that self-signs its tokens can't reach this path, so these tests
    are the proof of the three headers on it. The upstream HTTP client is mocked, so nothing leaves the process.
    """

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys(),
                gitlab_realm="self-managed",
                gitlab_instance_uid=SM_PROXY_INSTANCE_UID,
                issuer=SM_PROXY_CUSTOMERS_DOT,
                extra={},
            ),
        )

    @pytest.fixture(name="proxy_upstream_response")
    def proxy_upstream_response_fixture(self) -> dict:
        return SM_PROXY_ANTHROPIC_MESSAGE

    @pytest.mark.usefixtures(
        "mock_proxy_async_client",
        "mock_track_internal_event",
        "mock_send_billing_event",
    )
    class TestSelfManagedProxyBoundaryHeaders:
        def test_self_managed_proxy_boundary_says_what_ran(self, mock_client, headers):
            response = _sm_headers_post(mock_client, headers, "claude-sonnet-4-6")

            assert response.status_code == 200
            assert _sm_headers_ran(response) == {
                "x-gitlab-model": ["claude_sonnet_4_6"],
                "x-gitlab-model-provider": ["Anthropic"],
                "x-gitlab-policy-version": ["11,7"],
            }

        def test_self_managed_proxy_boundary_refusal_says_nothing_ran(
            self, mock_client, headers
        ):
            response = _sm_headers_post(mock_client, headers, "claude-opus-5")

            assert response.status_code == 403
            assert response.json()["rule"] == "boundary.model"
            assert _sm_headers_ran(response) == {
                name: [] for name in SM_HEADERS_HEADERS
            }

        def test_self_managed_proxy_boundary_without_a_boundary_sends_no_headers(
            self, mock_client, headers
        ):
            headers = {k: v for k, v in headers.items() if k != MODEL_BOUNDARY_HEADER}

            response = _sm_headers_post(mock_client, headers, "claude-sonnet-4-6")

            assert response.status_code == 200
            assert _sm_headers_ran(response) == {
                name: [] for name in SM_HEADERS_HEADERS
            }

        def test_self_managed_proxy_boundary_keeps_the_instance_uid_check(
            self, mock_client, headers
        ):
            headers = {**headers, "X-Gitlab-Instance-Id": "another-instance"}

            response = _sm_headers_post(mock_client, headers, "claude-sonnet-4-6")

            assert response.status_code == 403
            assert response.json() == {"detail": "Gitlab instance uid mismatch"}
            assert _sm_headers_ran(response) == {
                name: [] for name in SM_HEADERS_HEADERS
            }


@pytest.mark.usefixtures(
    "mock_proxy_async_client",
    "mock_track_internal_event",
    "mock_send_billing_event",
)
@pytest.mark.parametrize("route", ["anthropic"])
class TestSelfManagedProxyBoundaryWithTheCliAgentToken(SelfManagedProxyCliTokenCases):
    pass
