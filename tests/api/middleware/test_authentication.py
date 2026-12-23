import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock, patch

import pytest
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from starlette.middleware import Middleware
from starlette_context import context as starlette_context
from starlette_context.middleware import RawContextMiddleware
from structlog.testing import capture_logs

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.middleware import MiddlewareAuthentication
from ai_gateway.api.middleware.model_config import ModelConfigMiddleware
from ai_gateway.api.v1.prompts.invoke import PromptRequest, _invoke
from ai_gateway.api.v2.code.completions import _build_code_generations
from ai_gateway.config import ConfigModelLimits, get_config
from ai_gateway.model_selection import ModelBoundaryRefusal, ModelSelectionConfig
from ai_gateway.model_selection.boundary import check_model, record_uncatalogued_model
from ai_gateway.model_selection.models import ModelClassProvider
from ai_gateway.models import KindModelProvider
from ai_gateway.prompts.registry import LocalPromptRegistry
from lib.context import current_model_metadata_context
from lib.context.model import (
    mark_model_boundary_checked,
    model_boundary_reroute_ctx,
    served_model_record_ctx,
)
from lib.internal_events import InternalEventsClient
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
)
from tests.conftest import FakeModel
from tests.lib.jwt.test_model_boundary import (
    _claim_with,
)
from tests.model_selection.reroute_target import first_other_variant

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

    def test_a_lifespan_event_passes_through_with_no_record_of_a_served_model(self):
        events = []

        @asynccontextmanager
        async def lifespan(_app):
            events.append(("startup", served_model_record_ctx.get()))
            yield
            events.append(("shutdown", served_model_record_ctx.get()))

        app = FastAPI(
            lifespan=lifespan,
            middleware=[
                Middleware(RawContextMiddleware),
                MiddlewareAuthentication(_ConfirmProvider(), False, False),
            ],
        )

        with TestClient(app):
            pass

        assert events == [("startup", None), ("shutdown", None)]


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


SERVED_INSTANCE = "https://gitlab.example.com"


SERVED_PROMPT = "/v1/prompts/code_suggestions/completions"


SERVED_SONNET = "claude_sonnet_5_5"


SERVED_HEADERS = (
    "x-gitlab-model",
    "x-gitlab-model-provider",
    "x-gitlab-policy-version",
)


SERVED_INPUTS = {
    "prefix": "def add(a, b):",
    "suffix": "",
    "file_name": "app.py",
    "language": "python",
}


def _served_claim(*levels: dict[str, Any], **switches: bool) -> dict[str, Any]:
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": switches.get("gitlab_hosted", True),
        "self_hosted_models_allowed": switches.get("self_hosted", True),
        "levels": list(levels),
    }


SERVED_TWO_LEVELS = _served_claim(
    {"set_by": "instance", "policy_version": 3},
    {"set_by": "acme", "policy_version": 5, "countries": ["CN"]},
)


def _served_named(identifier: Optional[str] = None) -> dict[str, Any]:
    metadata = {"provider": "gitlab", "feature_setting": "code_completions"}
    if identifier:
        metadata["identifier"] = identifier
    return metadata


class _ServedProvider:
    def authenticate(self, *_args):
        return None


def _served_registry() -> LocalPromptRegistry:
    def factory(*_args, **kwargs):
        return FakeModel(
            model_engine="fake",
            model_name=str(kwargs.get("model", "fake")),
            responses=["return a + b"],
        )

    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories=dict.fromkeys(ModelClassProvider, factory),
        internal_event_client=Mock(spec=InternalEventsClient),
        model_limits=ConfigModelLimits(),
    )


def _served_app(provider: _ServedProvider) -> FastAPI:
    app = FastAPI(
        middleware=[
            Middleware(RawContextMiddleware),
            MiddlewareAuthentication(provider, False, False),
            Middleware(ModelConfigMiddleware),
        ]
    )
    setup_custom_exception_handlers(app)
    registry = _served_registry()

    @app.post("/v1/prompts/{prompt_id:path}")
    async def prompts(request: Request, prompt_id: str):
        body = await request.json()
        return await _invoke(
            request=request,
            config=Mock(),
            prompt_request=PromptRequest(inputs=body["inputs"]),
            prompt_id=prompt_id,
            current_user=request.user,
            prompt_registry=registry,
            process_chunk=str,
            internal_event_category=__name__,
        )

    # A route that checks the boundary but records no model, and returns copies of the headers as a proxied provider's
    # response could.
    @app.post("/stand-in")
    async def stand_in(status_code: int = 200):
        mark_model_boundary_checked()
        return JSONResponse(
            {"content": "ok"},
            status_code=status_code,
            headers={
                "x-gitlab-model": "claude_opus_5",
                "x-gitlab-model-provider": "Bedrock",
                "x-gitlab-policy-version": "999",
                MODEL_BOUNDARY_APPLIED_HEADER: "v1:999",
            },
        )

    # A route that records a model and answers with any status, such as a provider's 429 passed through.
    @app.post("/recorded")
    async def recorded(status_code: int = 200):
        mark_model_boundary_checked()
        record_uncatalogued_model("codestral-2501", "Fireworks")
        return JSONResponse({"content": "ok"}, status_code=status_code)

    def built(name: str, engine: str) -> Mock:
        return Mock(
            return_value=SimpleNamespace(
                model=SimpleNamespace(
                    metadata=SimpleNamespace(name=name, engine=engine)
                )
            )
        )

    @app.post("/v2/code/generations")
    async def generations(request: Request):
        body = await request.json()
        _build_code_generations(
            Mock(
                prompt_id=None,
                model_provider=KindModelProvider(body["model_provider"]),
                model_name=body.get("model_name"),
            ),
            request.user,
            registry,
            built("claude-sonnet-4-20250514", "anthropic"),
            built(body.get("model_name", ""), "litellm"),
            Mock(),
            Mock(),
            Mock(),
        )
        return {"ok": True}

    return app


def _served_post(path: str, body: dict[str, Any], claim: Optional[dict[str, Any]]):
    provider = _ServedProvider()
    user = CloudConnectorUser(
        authenticated=True,
        global_user_id="user-1",
        claims=UserClaims(
            scopes=["complete_code", "generate_code"],
            issuer=SERVED_INSTANCE,
            extra={MODEL_BOUNDARY_CLAIM: claim} if claim is not None else {},
        ),
    )
    with patch.object(provider, "authenticate", return_value=user):
        return TestClient(_served_app(provider)).post(
            path,
            headers={
                "Authorization": "Bearer token",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json=body,
        )


def _served_ran(response) -> dict[str, list[str]]:
    return {name: response.headers.get_list(name) for name in SERVED_HEADERS}


def _served_prompt(identifier: Optional[str] = None) -> dict[str, Any]:
    return {"inputs": SERVED_INPUTS, "model_metadata": _served_named(identifier)}


class _ServedModelError(Exception):
    status_code = 503


class TestModelBoundaryServedHeaders:
    """What ran, on every HTTP response the model boundary allowed.

    ``x-gitlab-model`` is the catalog identifier that served, ``x-gitlab-model-provider`` its catalog provider, and
    ``x-gitlab-policy-version`` every level's policy version, top first. The authentication middleware writes them when
    the response starts, from the record the place that chose the model filled in: ``Prompt.__init__`` for the prompt
    routes, the ``/v1/proxy/*`` routes (``record_proxy_model``), and the legacy code-generation branches that build no
    Prompt. These tests go through the app, the authentication middleware and ``ModelConfigMiddleware``, and build real
    Prompts with a fake chat model, so nothing leaves the process.
    """

    @pytest.fixture(autouse=True)
    def catalog(self):
        with patch.object(
            ModelSelectionConfig,
            "instance",
            return_value=ModelSelectionConfig(default_models_override={}),
        ):
            yield

    @pytest.fixture(autouse=True)
    def instance(self, monkeypatch):
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.setattr(
            "ai_gateway.api.middleware.authentication.get_config",
            lambda: Mock(gitlab_url=SERVED_INSTANCE),
        )
        current_model_metadata_context.set(None)
        model_boundary_reroute_ctx.set(None)

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    class TestPromptRoute:
        def test_a_named_model_says_what_ran(self):
            response = _served_post(
                SERVED_PROMPT, _served_prompt(SERVED_SONNET), SERVED_TWO_LEVELS
            )

            assert response.status_code == 200, response.text
            assert _served_ran(response) == {
                "x-gitlab-model": [SERVED_SONNET],
                "x-gitlab-model-provider": ["Anthropic"],
                "x-gitlab-policy-version": ["3,5"],
            }

        def test_the_gitlab_default_says_what_ran(self):
            response = _served_post(SERVED_PROMPT, _served_prompt(), SERVED_TWO_LEVELS)

            assert response.status_code == 200, response.text
            served = response.headers["x-gitlab-model"]
            definition = ModelSelectionConfig.instance().get_model(served)
            assert (
                served
                in ModelSelectionConfig.instance()
                .get_unit_primitive_config_map()["code_completions"]
                .default_model_identifiers
            )
            assert response.headers["x-gitlab-model-provider"] == definition.provider
            assert response.headers["x-gitlab-policy-version"] == "3,5"

        def test_a_reroute_names_the_variant_that_ran_not_the_one_named(self):
            claim = _served_claim(
                {"set_by": "instance", "policy_version": 3},
                {"set_by": "acme", "policy_version": 5, "providers": ["Anthropic"]},
            )

            ran = first_other_variant(SERVED_SONNET, "code_completions", {"Anthropic"})

            response = _served_post(SERVED_PROMPT, _served_prompt(SERVED_SONNET), claim)

            assert response.status_code == 200, response.text
            assert _served_ran(response) == {
                "x-gitlab-model": [ran.gitlab_identifier],
                "x-gitlab-model-provider": [ran.provider],
                "x-gitlab-policy-version": ["3,5"],
            }

        def test_no_boundary_gets_none_of_the_headers(self):
            response = _served_post(SERVED_PROMPT, _served_prompt(SERVED_SONNET), None)

            assert response.status_code == 200, response.text
            assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}
            assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == []

        def test_a_malformed_boundary_gets_none_of_the_headers(self):
            response = _served_post(
                SERVED_PROMPT,
                _served_prompt(SERVED_SONNET),
                {**SERVED_TWO_LEVELS, "v": 2},
            )

            assert response.status_code == 403
            assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}

        def test_a_refusal_says_nothing_ran(self):
            claim = _served_claim(
                {"set_by": "acme", "policy_version": 5, "models": ["claude_sonnet_5_5"]}
            )

            response = _served_post(SERVED_PROMPT, _served_prompt(SERVED_SONNET), claim)

            assert response.status_code == 403
            assert response.json()["rule"] == "boundary.model"
            assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}
            assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == ["v1:5"]

        def test_a_boundary_with_no_saved_level_reports_version_zero(self):
            response = _served_post(
                SERVED_PROMPT, _served_prompt(SERVED_SONNET), _served_claim()
            )

            assert response.status_code == 200, response.text
            assert response.headers["x-gitlab-policy-version"] == "0"

    @pytest.mark.usefixtures("cloud_gateway")
    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    def test_a_reroute_the_prompt_models_do_not_keep_is_refused(
        self, feature_allowlist_mode
    ):
        """Carry-in 1: the re-route reads the client's feature, the allowlist reads the prompt version's ``models_from``.

        The client names duo_agent_platform, whose list has another variant of Claude Sonnet 5.5 for the re-route to pick.
        The prompt's models come from code_completions. Were that variant not in that list, the allowlist's fallback would
        serve code_completions' default, another base model, while the re-route says the variant it picked ran.
        """
        claim = _served_claim(
            {"set_by": "acme", "policy_version": 5, "providers": ["Anthropic"]}
        )
        body = {
            "inputs": SERVED_INPUTS,
            "model_metadata": {
                "provider": "gitlab",
                "identifier": SERVED_SONNET,
                "feature_setting": "duo_agent_platform",
            },
        }
        config = ModelSelectionConfig.instance()
        target = first_other_variant(SERVED_SONNET, "duo_agent_platform", {"Anthropic"})
        completions = config.get_unit_primitive_config_map()["code_completions"]
        narrowed = completions.model_copy(
            update={
                "selectable_models": [
                    m
                    for m in completions.selectable_models
                    if m != target.gitlab_identifier
                ]
            }
        )
        assert (
            target.gitlab_identifier
            in config.get_resolved_unit_primitive_config_map()[
                "duo_agent_platform"
            ].allowed_model_identifiers
        )

        with patch.object(
            config,
            "get_resolved_unit_primitive_config_map",
            return_value={
                **config.get_resolved_unit_primitive_config_map(),
                "code_completions": narrowed,
            },
        ):
            response = _served_post(SERVED_PROMPT, body, claim)

        assert response.status_code == 403
        body = response.json()
        assert (body["rule"], body["set_by"], body["requested_model"]) == (
            "boundary.provider",
            "acme",
            SERVED_SONNET,
        )
        assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    class TestLegacyCodeGenerations:
        """The ``/v2/code/generations`` branches without a ``prompt_id`` build no Prompt, so they record what ran."""

        # The provider is named as the catalog names it, not by the engine ("anthropic", "vertex-ai").
        @pytest.mark.parametrize(
            ("body", "model", "provider"),
            [
                pytest.param(
                    {
                        "model_provider": "anthropic",
                        "model_name": "claude-sonnet-4-20250514",
                    },
                    "claude-sonnet-4-20250514",
                    "Anthropic",
                    id="anthropic",
                ),
                pytest.param(
                    {
                        "model_provider": "litellm",
                        "model_name": "mistral-small-3",
                        "model_endpoint": "http://models.internal:4000",
                    },
                    "mistral-small-3",
                    "self-hosted",
                    id="litellm",
                ),
            ],
        )
        def test_the_branch_says_what_ran(self, body, model, provider, monkeypatch):
            monkeypatch.setattr(get_config().custom_models, "enabled", True)
            response = _served_post(
                "/v2/code/generations",
                body,
                SERVED_TWO_LEVELS
                | {"levels": [{"set_by": "instance", "policy_version": 3}]},
            )

            assert response.status_code == 200, response.text
            assert _served_ran(response) == {
                "x-gitlab-model": [model],
                "x-gitlab-model-provider": [provider],
                "x-gitlab-policy-version": ["3"],
            }

        def test_litellm_on_a_gateway_without_custom_models_says_nothing(
            self, monkeypatch
        ):
            # There the request runs on GitLab's keys, so "self-hosted" would be wrong.
            monkeypatch.setattr(get_config().custom_models, "enabled", False)
            response = _served_post(
                "/v2/code/generations",
                {"model_provider": "litellm", "model_name": "mistral-small-3"},
                {
                    **SERVED_TWO_LEVELS,
                    "levels": [{"set_by": "instance", "policy_version": 3}],
                },
            )

            assert response.status_code == 200, response.text
            assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}

    @pytest.mark.parametrize("status_code", [200, 429, 502])
    @pytest.mark.parametrize(
        ("claim", "confirmation"),
        [(SERVED_TWO_LEVELS, ["v1:3,5"]), (None, [])],
        ids=["boundary", "no-boundary"],
    )
    def test_copies_from_inside_the_app_never_reach_the_client(
        self, claim, confirmation, status_code
    ):
        response = _served_post(f"/stand-in?status_code={status_code}", {}, claim)

        assert response.status_code == status_code
        # Nothing recorded a model, so there is nothing to say, and the route's own copies are dropped at any status.
        assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}
        assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == confirmation

    @pytest.mark.parametrize(
        ("status_code", "ran"),
        [
            (
                200,
                {
                    "x-gitlab-model": ["codestral-2501"],
                    "x-gitlab-model-provider": ["Fireworks"],
                    "x-gitlab-policy-version": ["3,5"],
                },
            ),
            (429, {name: [] for name in SERVED_HEADERS}),
            (502, {name: [] for name in SERVED_HEADERS}),
        ],
    )
    def test_only_an_answer_names_what_ran(self, status_code, ran):
        response = _served_post(
            f"/recorded?status_code={status_code}", {}, SERVED_TWO_LEVELS
        )

        assert response.status_code == status_code
        assert _served_ran(response) == ran

    def test_an_answer_with_no_record_logs_its_path(self):
        with capture_logs() as logs:
            _served_post("/stand-in", {}, SERVED_TWO_LEVELS)

        assert {
            "event": "No record of the model that ran, so the response doesn't say",
            "log_level": "info",
            "path": "/stand-in",
        } in logs

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    def test_a_model_error_after_the_prompt_is_built_names_no_model(self):
        with patch(
            "ai_gateway.prompts.base.Prompt.ainvoke",
            side_effect=_ServedModelError("overloaded"),
        ):
            response = _served_post(
                SERVED_PROMPT, _served_prompt(SERVED_SONNET), SERVED_TWO_LEVELS
            )

        assert response.status_code == 421
        assert response.headers.get_list(MODEL_BOUNDARY_APPLIED_HEADER) == ["v1:3,5"]
        assert _served_ran(response) == {name: [] for name in SERVED_HEADERS}


class TestOrganizationLogFields:
    """The verified organization UUID reaches the access log (``starlette_context``) and the structlog context."""

    ORG_UUID = "5a3c7a4e-0000-4000-8000-000000000001"

    @pytest.fixture(autouse=True)
    def clean_structlog_context(self):
        structlog.contextvars.clear_contextvars()
        yield
        structlog.contextvars.clear_contextvars()

    @pytest.fixture(autouse=True)
    def instance(self, monkeypatch):
        monkeypatch.setattr(
            "ai_gateway.api.middleware.authentication.get_config",
            lambda: Mock(gitlab_url=CONFIRM_INSTANCE),
        )

    @staticmethod
    def _post(claims: UserClaims, headers: Optional[dict[str, str]] = None):
        seen: dict[str, Any] = {}
        provider = _ConfirmProvider()
        app = FastAPI(
            middleware=[
                Middleware(RawContextMiddleware),
                MiddlewareAuthentication(provider, False, False),
            ]
        )

        @app.post(CONFIRM_PROMPT)
        async def _route():
            seen["context"] = dict(starlette_context.data)
            seen["structlog"] = structlog.contextvars.get_contextvars()
            return {"content": "ok"}

        if claims.gitlab_realm == "saas":
            # A SaaS token without a root namespace is rejected before any organization is logged.
            claims = claims._replace(
                extra={"gitlab_root_namespace_id": "3456", **(claims.extra or {})}
            )
        user = CloudConnectorUser(authenticated=True, claims=claims)
        request_headers = {
            "Authorization": "Bearer token",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Realm": claims.gitlab_realm,
            **(headers or {}),
        }
        with patch.object(provider, "authenticate", return_value=user):
            response = TestClient(app).post(
                CONFIRM_PROMPT, headers=request_headers, json={}
            )

        assert response.status_code == 200
        return seen

    @pytest.mark.parametrize(
        ("claims", "expected"),
        [
            pytest.param(
                UserClaims(
                    gitlab_realm="saas",
                    gitlab_organization_uuid=ORG_UUID,
                ),
                {"gitlab_organization_uuid": ORG_UUID},
                id="saas",
            ),
            pytest.param(
                UserClaims(
                    gitlab_realm="self-managed",
                    gitlab_instance_uid="uid",
                    gitlab_organization_uuid=ORG_UUID,
                ),
                {"gitlab_organization_uuid": ORG_UUID, "gitlab_instance_uid": "uid"},
                id="self_managed_with_instance_uid",
            ),
        ],
    )
    def test_a_verified_organization_is_logged(self, claims, expected):
        seen = self._post(claims)

        assert expected.items() <= seen["context"].items()
        assert expected.items() <= seen["structlog"].items()

    @pytest.mark.parametrize(
        "claims",
        [
            pytest.param(UserClaims(gitlab_realm="saas", extra={}), id="no_claim"),
            pytest.param(
                UserClaims(gitlab_realm="saas", gitlab_organization_uuid=""),
                id="empty_claim",
            ),
            pytest.param(
                UserClaims(
                    gitlab_realm="self-managed",
                    issuer="https://customers.gitlab.com",
                    gitlab_organization_uuid=ORG_UUID,
                ),
                id="self_managed_without_a_trusted_instance_id",
            ),
        ],
    )
    def test_an_unknown_organization_is_not_logged(self, claims):
        seen = self._post(claims)

        for logged in (seen["context"], seen["structlog"]):
            assert "gitlab_organization_uuid" not in logged
            assert "gitlab_instance_uid" not in logged

    def test_the_organization_is_never_taken_from_a_header(self):
        seen = self._post(
            UserClaims(gitlab_realm="saas", extra={}),
            headers={
                "X-Gitlab-Organization-Id": "42",
                "X-Gitlab-Organization-Uuid": self.ORG_UUID,
            },
        )

        for logged in (seen["context"], seen["structlog"]):
            assert "gitlab_organization_uuid" not in logged
            assert "gitlab_organization_id" not in logged
