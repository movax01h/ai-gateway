import json
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from starlette.middleware import Middleware
from starlette_context.middleware import RawContextMiddleware

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.middleware import (
    AccessLogMiddleware,
    InternalEventMiddleware,
    MiddlewareAuthentication,
)
from ai_gateway.api.middleware.model_config import ModelConfigMiddleware
from ai_gateway.api.v1 import api_router
from ai_gateway.api.v1.proxy.request import (
    EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS,
)
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
)


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


@pytest.fixture(name="auth_user")
def auth_user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys(),
            gitlab_instance_id="1",
            extra={
                "gitlab_project_id": "1",
                "gitlab_namespace_id": "1",
                "gitlab_root_namespace_id": "1",
            },
        ),
    )


@pytest.fixture(name="unit_primitive")
def unit_primitive_fixture():
    return next(iter(EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys()))


@pytest.fixture(name="proxy_headers")
def proxy_headers_fixture():
    """Common headers for proxy requests."""
    return {
        "Authorization": "Bearer 12345",
        "X-Gitlab-Authentication-Type": "oidc",
        "X-Gitlab-Instance-Id": "1",
        "X-Gitlab-Project-Id": "1",
        "X-Gitlab-Namespace-Id": "1",
        "x-gitlab-root-namespace-id": "1",
    }


SM_PROXY_CUSTOMERS_DOT = "https://customers.gitlab.com"


SM_PROXY_INSTANCE_UID = "7a0b0c1e-5d4f-4a7e-9f3a-1c2d3e4f5a6b"


SM_PROXY_ACME = {"set_by": "acme", "policy_version": 7}


SM_PROXY_INSTANCE = {"set_by": "instance", "policy_version": 11}


SM_PROXY_BOUNDARY = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [
        SM_PROXY_INSTANCE,
        {
            **SM_PROXY_ACME,
            "models": ["claude_opus_5"],
            "reasons": {"claude_opus_5": "cost"},
        },
    ],
}


def sm_proxy_header(boundary: dict[str, Any]) -> str:
    return json.dumps({MODEL_BOUNDARY_CLAIM: boundary}, separators=(",", ":"))


# The token the CLI agent holds on self-managed: the gateway issued it, so the boundary is in its claim, and an
# x-gitlab-model-boundary header beside it counts for nothing.
SM_PROXY_CLI_BOUNDARY = {
    **SM_PROXY_BOUNDARY,
    "levels": [
        SM_PROXY_INSTANCE,
        {
            **SM_PROXY_ACME,
            "models": ["claude_opus_5", "gpt_6_astra"],
            "reasons": {"claude_opus_5": "cost", "gpt_6_astra": "cost"},
        },
    ],
}


# A header that, if it were read, would block what the claim allows and allow what it blocks.
SM_PROXY_CLI_IGNORED_HEADER = sm_proxy_header(
    {
        **SM_PROXY_BOUNDARY,
        "levels": [
            {
                **SM_PROXY_ACME,
                "models": ["claude_sonnet_4_6", "gpt_6_1_sol"],
                "reasons": {"claude_sonnet_4_6": "cost", "gpt_6_1_sol": "cost"},
            }
        ],
    }
)


SM_PROXY_VERTEX_ROUTE = "/proxy/vertex-ai/v1/projects/p/locations/us-east5/publishers/anthropic/models/{model}:streamRawPredict"


SM_PROXY_CLI_ROUTES = {
    "anthropic": (
        "/proxy/anthropic/v1/messages",
        "claude-opus-5",
        "claude_opus_5",
        "claude-sonnet-4-6",
    ),
    "openai": (
        "/proxy/openai/v1/chat/completions",
        "gpt-6-astra",
        "gpt_6_astra",
        "gpt-6.1-sol",
    ),
    "vertex": (
        SM_PROXY_VERTEX_ROUTE,
        "claude-opus-5",
        "claude_opus_5_vertex",
        "claude-sonnet-4-6",
    ),
}


SM_PROXY_ANTHROPIC_MESSAGE = {
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-6",
    "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "Hello!"}],
    "usage": {"input_tokens": 1, "output_tokens": 4},
}


SM_PROXY_CLI_UPSTREAM_BODIES: dict[str, dict[str, Any]] = {
    "anthropic": SM_PROXY_ANTHROPIC_MESSAGE,
    "vertex": SM_PROXY_ANTHROPIC_MESSAGE,
    "openai": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-6.1-sol",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
    },
}


def sm_proxy_cli_user() -> CloudConnectorUser:
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys(),
            gitlab_realm="self-managed",
            gitlab_instance_uid=SM_PROXY_INSTANCE_UID,
            issuer="gitlab-ai-gateway",
            extra={MODEL_BOUNDARY_CLAIM: SM_PROXY_CLI_BOUNDARY},
        ),
    )


def sm_proxy_post_route(client, headers: dict[str, str], route: str, model: str):
    path = SM_PROXY_CLI_ROUTES[route][0].format(model=model)
    with patch("ai_gateway.proxy.clients.vertex_ai.access_token", return_value="token"):
        return client.post(
            path,
            headers=headers,
            json={
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )


class SelfManagedProxyApp:
    """The app and environment of the self-managed ``/v1/proxy/*`` boundary tests."""

    @pytest.fixture(name="customers_dot", autouse=True)
    def customers_dot_fixture(self, monkeypatch):
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    @pytest.fixture(name="test_client", scope="class")
    def test_client_fixture(self, fast_api_router, stub_auth_provider):
        """The app of ``tests/conftest.py`` with the server's exception handlers, which render a boundary refusal."""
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

    @pytest.fixture(name="headers")
    def headers_fixture(self) -> dict[str, str]:
        return {
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Unit-Primitive": next(
                iter(EXTENDED_FEATURE_CATEGORIES_FOR_PROXY_ENDPOINTS.keys())
            ).value,
            "X-Gitlab-Realm": "self-managed",
            "X-Gitlab-Instance-Id": SM_PROXY_INSTANCE_UID,
            MODEL_BOUNDARY_HEADER: sm_proxy_header(SM_PROXY_BOUNDARY),
        }


class SelfManagedProxyCliTokenCases(SelfManagedProxyApp):
    """The CLI agent's token on a self-managed ``/v1/proxy/*`` route, for each provider's test file to run on its route.

    The gateway issued the token, so the boundary is in its claim, and an ``x-gitlab-model-boundary`` header beside it
    counts for nothing. The upstream HTTP client is mocked, so nothing leaves the process.
    """

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return sm_proxy_cli_user()

    @pytest.fixture(name="provider_keys", autouse=True)
    def provider_keys_fixture(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    @pytest.fixture(name="proxy_upstream_response")
    def proxy_upstream_response_fixture(self, route) -> dict:
        return SM_PROXY_CLI_UPSTREAM_BODIES[route]

    @pytest.fixture(name="cli_headers")
    def cli_headers_fixture(self, headers):
        return {k: v for k, v in headers.items() if k != MODEL_BOUNDARY_HEADER}

    def test_self_managed_proxy_boundary_cli_token_refuses_a_blocked_model(
        self, mock_client, cli_headers, mock_proxy_async_client, route
    ):
        _, blocked, identifier, _ = SM_PROXY_CLI_ROUTES[route]

        response = sm_proxy_post_route(mock_client, cli_headers, route, blocked)

        assert response.status_code == 403
        body = response.json()
        assert "detail" not in body
        assert body["error"] == "model_not_allowed"
        assert body["rule"] == "boundary.model"
        assert (body["set_by"], body["policy_version"]) == ("acme", 7)
        assert body["requested_model"] == identifier
        assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == ["v1:11,7"]
        mock_proxy_async_client.send.assert_not_called()

    def test_self_managed_proxy_boundary_cli_token_lets_an_allowed_model_reach_the_upstream(
        self, mock_client, cli_headers, mock_proxy_async_client, route
    ):
        _, _, _, allowed = SM_PROXY_CLI_ROUTES[route]

        response = sm_proxy_post_route(mock_client, cli_headers, route, allowed)

        assert response.status_code == 200
        assert response.json() == SM_PROXY_CLI_UPSTREAM_BODIES[route]
        assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == ["v1:11,7"]
        mock_proxy_async_client.send.assert_called_once()

    def test_self_managed_proxy_boundary_cli_token_ignores_a_header_beside_it(
        self, mock_client, cli_headers, mock_proxy_async_client, route
    ):
        _, blocked, identifier, allowed = SM_PROXY_CLI_ROUTES[route]
        headers = {
            **cli_headers,
            MODEL_BOUNDARY_HEADER: SM_PROXY_CLI_IGNORED_HEADER,
        }

        refused = sm_proxy_post_route(mock_client, headers, route, blocked)
        passed = sm_proxy_post_route(mock_client, headers, route, allowed)

        assert refused.status_code == 403
        assert refused.json()["requested_model"] == identifier
        assert refused.json()["rule"] == "boundary.model"
        assert refused.json()["set_by"] == "acme"
        assert passed.status_code == 200
        assert passed.json() == SM_PROXY_CLI_UPSTREAM_BODIES[route]
        mock_proxy_async_client.send.assert_called_once()

    def test_self_managed_proxy_boundary_cli_token_keeps_the_instance_uid_check(
        self, mock_client, cli_headers, mock_proxy_async_client, route
    ):
        _, _, _, allowed = SM_PROXY_CLI_ROUTES[route]
        headers = {**cli_headers, "X-Gitlab-Instance-Id": "another-instance"}

        response = sm_proxy_post_route(mock_client, headers, route, allowed)

        assert response.status_code == 403
        assert response.json() == {"detail": "Gitlab instance uid mismatch"}
        mock_proxy_async_client.send.assert_not_called()
