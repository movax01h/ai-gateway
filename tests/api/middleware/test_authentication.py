import json
from typing import Any, Optional
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from starlette.middleware import Middleware
from starlette_context.middleware import RawContextMiddleware

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.middleware import MiddlewareAuthentication
from ai_gateway.model_selection import ModelBoundaryRefusal
from ai_gateway.model_selection.boundary import check_model
from lib.context.model import (
    mark_model_boundary_checked,
)
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
)
from tests.lib.jwt.test_model_boundary import (
    _claim_with,
)

CONFIRM_INSTANCE = "https://gitlab.example.com"


CONFIRM_CUSTOMERS_DOT = "https://customers.gitlab.com"


CONFIRM_PROMPT = "/v1/prompts/explain_code"


CONFIRM_CHAT_AGENT = "/v2/chat/agent"


CONFIRM_PROXY = "/v1/proxy/anthropic/v1/messages"


CONFIRM_CODE_SUGGESTIONS = "/v4/code/suggestions"


CONFIRM_EMBEDDINGS = "/v1/embeddings/code_embeddings/index"


CONFIRM_REFUSED = "/v1/prompts/refused"


CONFIRM_UNCHECKED = "/v1/search/gitlab-docs"


CONFIRM_SYNC = "/v1/prompts/sync"


CONFIRM_CHECKED = "/v1/prompts/checked"


CONFIRM_ROUTES = [
    CONFIRM_PROMPT,
    CONFIRM_CHAT_AGENT,
    CONFIRM_PROXY,
    CONFIRM_CODE_SUGGESTIONS,
    CONFIRM_EMBEDDINGS,
]


def _confirm_claim(*levels: dict[str, Any], **switches: bool) -> dict[str, Any]:
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": switches.get("gitlab_hosted", True),
        "self_hosted_models_allowed": switches.get("self_hosted", True),
        "levels": list(levels),
    }


CONFIRM_TWO_LEVELS = _confirm_claim(
    {"set_by": "instance", "policy_version": 3},
    {"set_by": "acme", "policy_version": 5, "countries": ["CN"]},
)


async def _confirm_stream():
    yield b'{"choices": [{"text": "def '
    yield b'hello(): pass"}]}'


def _confirm_app(provider) -> FastAPI:
    app = FastAPI(
        middleware=[
            Middleware(RawContextMiddleware),
            MiddlewareAuthentication(provider, False, False),
        ]
    )
    setup_custom_exception_handlers(app)

    @app.post(CONFIRM_PROMPT)
    @app.post(CONFIRM_EMBEDDINGS)
    async def _json():
        mark_model_boundary_checked()
        return {"content": "ok"}

    # A proxied provider's response carries its own headers. One that claims to confirm the boundary must not count.
    @app.post(CONFIRM_PROXY)
    async def _proxied():
        mark_model_boundary_checked()
        return JSONResponse(
            {"content": "ok"}, headers={MODEL_BOUNDARY_APPLIED_HEADER: "v1:999"}
        )

    @app.post(CONFIRM_CHAT_AGENT)
    @app.post(CONFIRM_CODE_SUGGESTIONS)
    async def _streamed():
        mark_model_boundary_checked()
        return StreamingResponse(_confirm_stream(), media_type="text/event-stream")

    # FastAPI runs a sync route in a thread pool, where a context variable it sets doesn't reach the middleware.
    @app.post(CONFIRM_SYNC)
    def _sync():
        mark_model_boundary_checked()
        return {"content": "ok"}

    # A route that checks nothing, with a copy of the header as a provider's response could carry.
    @app.post(CONFIRM_UNCHECKED)
    async def _unchecked():
        return JSONResponse(
            {"content": "ok"}, headers={MODEL_BOUNDARY_APPLIED_HEADER: "v1:3,5"}
        )

    # A route that checks a model the catalog doesn't hold, as the legacy code generation branches do.
    @app.post(CONFIRM_CHECKED)
    async def _checked():
        check_model(None, "claude-3-haiku", uncatalogued=True)
        return {"content": "ok"}

    @app.post(CONFIRM_REFUSED)
    async def _refused():
        mark_model_boundary_checked()
        raise ModelBoundaryRefusal(
            rule="boundary.country",
            set_by="acme",
            policy_version=5,
            requested_model="claude_sonnet_5_5",
            message=(
                "acme doesn't allow models from developers based in China, "
                "so claude_sonnet_5_5 isn't available. Choose another model."
            ),
        )

    return app


class _ConfirmProvider:
    def authenticate(self, *_args):
        return None


def _confirm_post(
    path: str,
    issuer: str,
    extra: Optional[dict[str, Any]] = None,
    boundary_header: Optional[str] = None,
):
    provider = _ConfirmProvider()
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(scopes=["complete_code"], issuer=issuer, extra=extra or {}),
    )
    headers = {"Authorization": "Bearer token", "X-Gitlab-Authentication-Type": "oidc"}
    if boundary_header is not None:
        headers[MODEL_BOUNDARY_HEADER] = boundary_header

    with patch.object(provider, "authenticate", return_value=user):
        return TestClient(_confirm_app(provider)).post(path, headers=headers, json={})


def _confirm_confirmations(response) -> list[str]:
    return response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER)


class TestModelBoundaryConfirmation:
    """The model boundary acknowledgement on the HTTP gateway: ``x-gitlab-model-boundary-applied`` on every response to a
    request whose boundary the authentication middleware could read and a boundary check ran on, refusals included.

    The sender (Rails, or Workhorse for code suggestions) refuses a successful response that doesn't carry exactly the
    confirmation it expects. The routes here are stand-ins at the paths of the real ones that mark the check as the real
    ones do, because the middleware writes the header from that mark whatever else the route does.
    """

    @pytest.fixture(autouse=True)
    def instance(self, monkeypatch):
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.setattr(
            "ai_gateway.api.middleware.authentication.get_config",
            lambda: Mock(gitlab_url=CONFIRM_INSTANCE),
        )

    @pytest.mark.parametrize("path", CONFIRM_ROUTES)
    class TestConfirmed:
        def test_a_boundary_from_the_claim_is_confirmed_once(self, path):
            response = _confirm_post(
                path, CONFIRM_INSTANCE, {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS}
            )

            assert response.status_code == 200
            assert _confirm_confirmations(response) == ["v1:3,5"]

        def test_a_boundary_from_the_header_beside_a_customers_dot_token_is_confirmed(
            self, path
        ):
            header = json.dumps(
                {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS}, separators=(",", ":")
            )

            response = _confirm_post(
                path, CONFIRM_CUSTOMERS_DOT, boundary_header=header
            )

            assert response.status_code == 200
            assert _confirm_confirmations(response) == ["v1:3,5"]

        def test_a_boundary_with_no_saved_levels_confirms_the_prefix(self, path):
            response = _confirm_post(
                path,
                CONFIRM_INSTANCE,
                {MODEL_BOUNDARY_CLAIM: _confirm_claim(gitlab_hosted=False)},
            )

            assert _confirm_confirmations(response) == ["v1:"]

        def test_no_boundary_gets_no_confirmation(self, path):
            response = _confirm_post(path, CONFIRM_INSTANCE)

            assert response.status_code == 200
            assert _confirm_confirmations(response) == []

        def test_a_malformed_boundary_gets_no_confirmation(self, path):
            response = _confirm_post(
                path,
                CONFIRM_INSTANCE,
                {MODEL_BOUNDARY_CLAIM: {**CONFIRM_TWO_LEVELS, "v": 2}},
            )

            assert _confirm_confirmations(response) == []

        def test_a_malformed_header_beside_a_customers_dot_token_gets_no_confirmation(
            self, path
        ):
            response = _confirm_post(
                path, CONFIRM_CUSTOMERS_DOT, boundary_header="not json"
            )

            assert _confirm_confirmations(response) == []

    def test_a_streamed_response_carries_the_confirmation_before_its_body(self):
        response = _confirm_post(
            CONFIRM_CODE_SUGGESTIONS,
            CONFIRM_INSTANCE,
            {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS},
        )

        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text == '{"choices": [{"text": "def hello(): pass"}]}'
        assert _confirm_confirmations(response) == ["v1:3,5"]

    def test_a_boundary_refusal_is_confirmed_too(self):
        response = _confirm_post(
            CONFIRM_REFUSED,
            CONFIRM_INSTANCE,
            {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS},
        )

        assert response.status_code == 403
        assert response.json()["error"] == "model_not_allowed"
        assert _confirm_confirmations(response) == ["v1:3,5"]

    def test_a_copy_from_inside_the_app_is_replaced_by_the_gateways_own(self):
        with_boundary = _confirm_post(
            CONFIRM_PROXY, CONFIRM_INSTANCE, {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS}
        )
        without = _confirm_post(CONFIRM_PROXY, CONFIRM_INSTANCE)

        assert _confirm_confirmations(with_boundary) == ["v1:3,5"]
        assert _confirm_confirmations(without) == []

    def test_a_request_no_check_ran_on_gets_no_confirmation(self):
        response = _confirm_post(
            CONFIRM_UNCHECKED,
            CONFIRM_INSTANCE,
            {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS},
        )

        assert response.status_code == 200
        assert _confirm_confirmations(response) == []

    def test_a_check_in_a_sync_route_is_confirmed(self):
        response = _confirm_post(
            CONFIRM_SYNC, CONFIRM_INSTANCE, {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS}
        )

        assert _confirm_confirmations(response) == ["v1:3,5"]

    def test_an_authentication_failure_gets_no_confirmation(self):
        provider = _ConfirmProvider()
        app = _confirm_app(provider)

        response = TestClient(app).post(
            CONFIRM_PROMPT,
            headers={
                MODEL_BOUNDARY_HEADER: json.dumps(
                    {MODEL_BOUNDARY_CLAIM: CONFIRM_TWO_LEVELS}
                )
            },
            json={},
        )

        assert response.status_code == 401
        assert _confirm_confirmations(response) == []


class TestModelBoundaryUnexpectedValues:
    """A boundary field holding a value its documented shape doesn't expect, in the signed claim or in the header beside
    a CustomersDot token, is the malformed-boundary refusal, never a server error and never an answer: reading it as no
    boundary would run every model.

    The parser's own tests sweep every unexpected value through every field. These are the values that once ended in a
    server error.
    """

    @pytest.fixture(autouse=True)
    def instance(self, monkeypatch):
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.setattr(
            "ai_gateway.api.middleware.authentication.get_config",
            lambda: Mock(gitlab_url=CONFIRM_INSTANCE),
        )

    @pytest.mark.parametrize(
        ("transport", "field", "name"),
        [
            pytest.param("claim", "reason", "list", id="claim-reason=list"),
            pytest.param("claim", "levels", "object", id="claim-levels=object"),
            pytest.param("header", "reason", "object", id="header-reason=object"),
            pytest.param(
                "header", "policy_version", "nan", id="header-policy_version=nan"
            ),
        ],
    )
    def test_is_the_malformed_refusal(self, transport, field, name):
        claim = _claim_with(field, name)
        if transport == "claim":
            response = _confirm_post(
                CONFIRM_CHECKED, CONFIRM_INSTANCE, {MODEL_BOUNDARY_CLAIM: claim}
            )
        else:
            header = json.dumps({MODEL_BOUNDARY_CLAIM: claim}, separators=(",", ":"))
            response = _confirm_post(
                CONFIRM_CHECKED, CONFIRM_CUSTOMERS_DOT, boundary_header=header
            )

        assert response.status_code == 403, response.text
        body = json.loads(response.text)
        assert (body["error"], body["rule"]) == (
            "model_not_allowed",
            "boundary.malformed",
        )
