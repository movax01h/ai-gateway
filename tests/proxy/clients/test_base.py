# pylint: disable=line-too-long
import json
from typing import Any, Optional
from unittest.mock import ANY, Mock, patch

import fastapi
import httpx
import litellm
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette_context.middleware import RawContextMiddleware

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.config import get_config
from ai_gateway.instrumentators.model_requests import (
    ModelRequestInstrumentator,
    init_llm_operations,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    PaidCreditsModelAccessError,
    normalize_model_name,
)
from ai_gateway.models.vertex_text import KindVertexTextModel
from ai_gateway.proxy.clients import (
    AnthropicProxyModelFactory,
    OpenAIProxyModelFactory,
    VertexAIProxyModelFactory,
)
from ai_gateway.proxy.clients.base import (
    UNNAMED_MODEL,
    ProxyClient,
    ProxyModel,
    _usage_from_raw_response,
    current_proxy_client,
    enforce_model_allowlist,
    litellm_async_success_callback,
    resolve_catalog_definition,
)
from lib.billing_events import BillingEvent
from lib.billing_events.service import ExecutionEnvironment
from lib.context.model import model_boundary_ctx, paid_credit_models_allowed_ctx
from lib.jwt.model_boundary import parse_model_boundary


@pytest.fixture(name="proxy_client")
def proxy_client_fixture(
    limits,
    internal_event_client,
    billing_event_service,
):
    """Fixture providing a ProxyClient instance backed by a real BillingEventService."""
    return ProxyClient(limits, internal_event_client, billing_event_service)


@pytest.fixture(name="stream")
def stream_fixture() -> bool:
    """Stream flag the test ProxyModel is built with; parametrize to override."""
    return False


@pytest.fixture(name="allowed_headers_to_downstream")
def allowed_headers_to_downstream_fixture() -> list[str]:
    """Response headers the test ProxyModel relays; parametrize to override."""
    return ["Content-Length"]


@pytest.fixture(name="test_proxy_model")
def test_proxy_model_fixture(stream: bool, allowed_headers_to_downstream: list[str]):
    """Fixture providing a test ProxyModel."""
    return ProxyModel(
        base_url="https://api.example.com",
        model_name="test-model",
        upstream_path="/valid_path",
        stream=stream,
        upstream_service="test_service",
        headers_to_upstream={"X-Test-Header": "test"},
        allowed_upstream_models=["test-model"],
        allowed_headers_to_upstream=["Content-Type"],
        allowed_headers_to_downstream=allowed_headers_to_downstream,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_proxy_async_client")
async def test_valid_proxy_request(
    proxy_client,
    request_factory,
    test_proxy_model,
):
    response = await proxy_client.proxy(request_factory(), test_proxy_model)

    assert isinstance(response, fastapi.Response)
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("completion_obj", "expected_llm_operations"),
    [
        (
            {
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "model": "test-model",
            },
            [
                {
                    "token_count": 15,
                    "model_id": "my-model-name",
                    "model_engine": "my-model-provider",
                    "model_provider": "my-model-provider",
                    "model_vendor": "my-model-provider",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "agent_name": None,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "operation_type": "standard",
                    "completed_at": ANY,
                }
            ],
        ),
        (
            {
                "response": '{"model": "test-model", "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}}',
            },
            [
                {
                    "token_count": 10,
                    "model_id": "my-model-name",
                    "model_engine": "my-model-provider",
                    "model_provider": "my-model-provider",
                    "model_vendor": "my-model-provider",
                    "prompt_tokens": 8,
                    "completion_tokens": 2,
                    "agent_name": None,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "operation_type": "standard",
                    "completed_at": ANY,
                }
            ],
        ),
    ],
)
async def test_valid_proxy_request_billing_event_callback(
    request_factory,
    proxy_client,
    billing_event_client,
    completion_obj,
    expected_llm_operations,
):
    """Test that the litellm callback tracks billing events with correct parameters."""
    # Reset context var and signal start of usage data collection
    init_llm_operations()

    # Set up the proxy client context and watcher
    current_proxy_client.set(proxy_client)
    proxy_client.user = request_factory().user

    proxy_client.watcher = ModelRequestInstrumentator.WatchContainer(
        model_provider="my-model-provider",
        labels={"model_engine": "my-model-engine", "model_name": "my-model-name"},
        limits=None,
        streaming=True,
    )

    # Call the callback
    await litellm_async_success_callback(
        _kwargs={},
        completion_obj=completion_obj,
        _start_time=0,
        _end_time=1,
    )

    # The service forwards to BillingEventsClient with positional event/category and
    # an enriched metadata dict (execution_environment, tool_names, orbit_called).
    billing_event_client.send_billing_event.assert_called_once_with(
        proxy_client.user,
        BillingEvent.AIGW_PROXY_USE,
        "ai_gateway.proxy.clients.base",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "feature_qualified_name": "ai_gateway_proxy_use",
            "feature_ai_catalog_item": False,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": expected_llm_operations,
            "tool_names": [],
            "orbit_called": False,
        },
    )


def test_litellm_callback_registered():
    assert litellm_async_success_callback in litellm._async_success_callback


def test_current_proxy_client_context_var_set_on_init(
    limits,
    internal_event_client,
    billing_event_service,
):
    """Test that current_proxy_client context var is set when initializing a proxy client."""
    # Reset context var to None before test
    current_proxy_client.set(None)

    # Create a proxy client
    proxy_client = ProxyClient(limits, internal_event_client, billing_event_service)

    # Verify the context var is set to the proxy client instance
    assert current_proxy_client.get() is proxy_client


@pytest.mark.asyncio
async def test_proxy_exception_code(
    mock_proxy_async_client,
    limits,
    request_factory,
    internal_event_client,
    billing_event_service,
    test_proxy_model,
):
    """A ProxyException from litellm is returned as its parsed JSON message.

    Upstream error responses no longer arrive this way, so this covers litellm's own failures only.
    """
    error_content = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "prompt is too long: 200076 tokens > 200000 maximum",
        },
    }

    http_exception = fastapi.HTTPException(
        status_code=400, detail=json.dumps(error_content)
    )

    # litellm dispatches every pass-through request through `send()`.
    mock_proxy_async_client.send.side_effect = http_exception

    proxy_client = ProxyClient(limits, internal_event_client, billing_event_service)
    response = await proxy_client.proxy(request_factory(), test_proxy_model)

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert json.loads(response.body) == error_content


@pytest.mark.asyncio
async def test_proxy_exception_code_with_malformed_json_message(
    mock_proxy_async_client,
    limits,
    request_factory,
    internal_event_client,
    billing_event_service,
    test_proxy_model,
):
    """A ProxyException message that is not JSON is wrapped in a message dict."""
    error_content = "type: invalid_request_error, message: prompt is too long: 200076 tokens > 200000 maximum"

    http_exception = fastapi.HTTPException(status_code=400, detail=error_content)

    # litellm dispatches every pass-through request through `send()`.
    mock_proxy_async_client.send.side_effect = http_exception

    proxy_client = ProxyClient(limits, internal_event_client, billing_event_service)
    response = await proxy_client.proxy(request_factory(), test_proxy_model)

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert json.loads(response.body) == {"message": error_content}


_UPSTREAM_RATE_LIMIT_BODY = b'{"type":"error","error":{"type":"rate_limit_error","message":"This request would exceed your organization\'s rate limit of 8,000,000 input tokens per minute"}}'


async def _read_body(response: fastapi.Response) -> bytes:
    """Read a proxied response body, whether it streams or arrives buffered."""
    if isinstance(response, fastapi.responses.StreamingResponse):
        return b"".join(
            [
                chunk.encode() if isinstance(chunk, str) else bytes(chunk)
                async for chunk in response.body_iterator
            ]
        )

    return bytes(response.body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "request_body", "allowed_headers_to_downstream"),
    [
        pytest.param(
            True,
            b'{"model": "model1", "stream": true}',
            ["Content-Type"],
            id="streaming",
        ),
        pytest.param(
            False,
            b'{"model": "model1"}',
            ["Content-Type"],
            id="non-streaming",
        ),
    ],
)
async def test_upstream_error_body_relayed_unchanged(
    mock_proxy_async_client,
    limits,
    request_factory,
    internal_event_client,
    billing_event_service,
    test_proxy_model,
    request_body,
):
    """An upstream error response reaches the client with its body untouched.

    A streaming upstream error used to be re-raised with the body read as
    bytes, so it arrived here as the string `b'{"type":"error",...}'`, failed
    to parse as JSON, and was served as `{"message": "b'...'"}` instead of the
    provider's own envelope. Both paths now relay the response as it came.
    """
    mock_proxy_async_client.send.return_value = httpx.Response(
        status_code=429,
        headers={"Content-Type": "application/json"},
        content=_UPSTREAM_RATE_LIMIT_BODY,
        request=Mock(),
    )

    proxy_client = ProxyClient(limits, internal_event_client, billing_event_service)
    response = await proxy_client.proxy(
        request_factory(request_body=request_body), test_proxy_model
    )

    assert response.status_code == 429
    assert response.headers["content-type"] == "application/json"
    assert await _read_body(response) == _UPSTREAM_RATE_LIMIT_BODY


class TestEnforceModelAllowlist:
    @pytest.fixture(name="request_with_claims")
    def request_with_claims_fixture(self):
        def create(extra):
            from gitlab_cloud_connector import CloudConnectorUser, UserClaims

            request = Mock(spec=fastapi.Request)
            request.user = CloudConnectorUser(
                authenticated=True, claims=UserClaims(gitlab_realm="saas", extra=extra)
            )
            return request

        return create

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param(None, id="no_extra_claims"),
            pytest.param({"gitlab_root_namespace_id": 1}, id="no_allowlist_claim"),
        ],
    )
    def test_allows_any_model_without_the_claim(self, request_with_claims, extra):
        enforce_model_allowlist(request_with_claims(extra), "claude-fable-5")

    @pytest.mark.parametrize(
        "model_name",
        [
            pytest.param("claude-haiku-4-5-20251001", id="anthropic"),
            pytest.param("claude-haiku-4-5@20251001", id="vertex_variant"),
        ],
    )
    def test_allows_models_for_allowed_refs(self, request_with_claims, model_name):
        request = request_with_claims(
            {"gitlab_allowed_model_refs": ["claude_haiku_4_5_20251001"]}
        )

        enforce_model_allowlist(request, model_name)

    @pytest.mark.parametrize(
        "refs",
        [
            pytest.param(["claude_haiku_4_5_20251001"], id="other_model_allowed"),
            pytest.param([], id="empty_allowlist"),
            pytest.param(None, id="null_claim"),
            pytest.param("claude_fable_5", id="string_claim"),
            pytest.param(42, id="non_list_claim"),
            pytest.param([42], id="non_string_refs"),
        ],
    )
    def test_rejects_models_outside_the_allowlist(self, request_with_claims, refs):
        request = request_with_claims({"gitlab_allowed_model_refs": refs})

        with pytest.raises(fastapi.HTTPException) as excinfo:
            enforce_model_allowlist(request, "claude-fable-5")

        assert excinfo.value.status_code == 403
        assert (
            excinfo.value.detail
            == "Model is not allowed by the namespace model allowlist"
        )

    def test_paid_credit_models_deny_trial_paid_model(
        self, request_with_claims, monkeypatch
    ):
        monkeypatch.setattr(
            get_config().model_selection, "paid_credit_models_gate_mode", "enforce"
        )
        token = paid_credit_models_allowed_ctx.set(False)
        try:
            with pytest.raises(PaidCreditsModelAccessError):
                enforce_model_allowlist(request_with_claims(None), "claude-opus-5-5")
        finally:
            paid_credit_models_allowed_ctx.reset(token)

    @pytest.mark.parametrize(
        ("claim", "model_name"),
        [
            pytest.param(False, "claude-haiku-4-5-20251001", id="trial_free"),
            pytest.param(True, "claude-opus-5-5", id="paid_credits"),
            pytest.param(None, "claude-opus-5-5", id="no_claim"),
        ],
    )
    def test_paid_credit_models_allow_other_cases(
        self, request_with_claims, monkeypatch, claim, model_name
    ):
        monkeypatch.setattr(
            get_config().model_selection, "paid_credit_models_gate_mode", "enforce"
        )
        token = paid_credit_models_allowed_ctx.set(claim)
        try:
            enforce_model_allowlist(request_with_claims(None), model_name)
        finally:
            paid_credit_models_allowed_ctx.reset(token)


def test_provider_variants_have_a_base_model():
    """Allowlist matching treats ``<ref>_vertex`` and ``<ref>_bedrock`` as ``<ref>``."""
    definitions = ModelSelectionConfig.instance().get_llm_definitions()

    for identifier, llm_def in definitions.items():
        for suffix in ("_vertex", "_bedrock"):
            base = identifier.removesuffix(suffix)
            if base != identifier and base in definitions:
                assert definitions[base].name == llm_def.name, identifier


def _proxy_routes_of_the_catalog():
    for definition in ModelSelectionConfig.instance().get_llm_definitions().values():
        routes = definition.proxy_provider
        for route in routes if isinstance(routes, list) else [routes] if routes else []:
            yield pytest.param(
                route,
                definition.params.model,
                definition.gitlab_identifier,
                id=f"{route}-{definition.gitlab_identifier}",
            )


@pytest.mark.parametrize(
    ("route", "name", "identifier"), list(_proxy_routes_of_the_catalog())
)
def test_every_proxy_entry_resolves_to_itself_on_its_route(route, name, identifier):
    """A catalog edit that gives two entries on one route the same upstream name would refuse that name under any
    block."""
    assert resolve_catalog_definition(route, name).gitlab_identifier == identifier


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_proxy_async_client")
@pytest.mark.parametrize(
    ("request_headers", "expected_context"),
    [
        (
            {"user-agent": "opencode/1.2.3 gitlab-ai-provider/6.0.1 (darwin; arm64)"},
            {
                "client_name": "opencode",
                "client_version": "1.2.3",
                "client_type": "cli",
            },
        ),
        (
            {"user-agent": "unknown-tool/1.0"},
            {"client_name": "other", "client_type": "other"},
        ),
        (
            {
                "user-agent": "opencode/1.2.3",
                "x-gitlab-client-name": "gitlab-ai-provider",
                "x-gitlab-client-version": "6.1.0",
            },
            {"client_name": "gitlab-ai-provider", "client_version": "6.1.0"},
        ),
        ({}, {}),
    ],
)
async def test_proxy_token_usage_event_records_caller(
    proxy_client,
    internal_event_client,
    request_factory,
    test_proxy_model,
    request_headers,
    expected_context,
):
    await proxy_client.proxy(
        request_factory(request_headers=Headers(request_headers)), test_proxy_model
    )

    proxy_client.watcher.register_token_usage(
        "test-model", {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    )

    internal_event_client.track_event.assert_called_once()
    kwargs = internal_event_client.track_event.call_args.kwargs
    for field in ("client_name", "client_version", "client_type"):
        assert kwargs.get(field) == expected_context.get(field)


@pytest.mark.parametrize(
    ("raw_usage", "expected"),
    [
        pytest.param(
            {
                "input_tokens": 8,
                "output_tokens": 2,
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 3,
            },
            UsageMetadata(
                input_tokens=16,
                output_tokens=2,
                total_tokens=18,
                input_token_details=InputTokenDetails(cache_read=5, cache_creation=3),
            ),
            id="anthropic_cache_fields_without_total_tokens",
        ),
        pytest.param(
            {"input_tokens": 8, "output_tokens": 2},
            UsageMetadata(
                input_tokens=8,
                output_tokens=2,
                total_tokens=10,
                input_token_details=InputTokenDetails(cache_read=0, cache_creation=0),
            ),
            id="anthropic_without_cache_fields",
        ),
        pytest.param(
            {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 7},
            },
            UsageMetadata(
                input_tokens=10,
                output_tokens=2,
                total_tokens=12,
                input_token_details=InputTokenDetails(cache_read=7),
            ),
            id="openai",
        ),
        pytest.param(None, None, id="no_usage"),
    ],
)
def test_usage_from_raw_response(raw_usage, expected):
    assert _usage_from_raw_response(raw_usage) == expected


@pytest.mark.asyncio
async def test_raw_response_fallback_registers_cache_tokens(
    proxy_client, request_factory
):
    init_llm_operations()
    current_proxy_client.set(proxy_client)
    proxy_client.user = request_factory().user
    proxy_client.watcher = ModelRequestInstrumentator.WatchContainer(
        model_provider="my-model-provider",
        labels={"model_engine": "my-model-engine", "model_name": "my-model-name"},
        limits=None,
        streaming=True,
    )
    register_token_usage = Mock(wraps=proxy_client.watcher.register_token_usage)
    proxy_client.watcher.register_token_usage = register_token_usage
    raw_response = json.dumps(
        {
            "usage": {
                "input_tokens": 8,
                "output_tokens": 2,
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 3,
            }
        }
    )

    await litellm_async_success_callback(
        _kwargs={},
        completion_obj={"response": raw_response},
        _start_time=0,
        _end_time=1,
    )

    register_token_usage.assert_called_once_with(
        "my-model-name",
        UsageMetadata(
            input_tokens=16,
            output_tokens=2,
            total_tokens=18,
            input_token_details=InputTokenDetails(cache_read=5, cache_creation=3),
        ),
    )


CLIENTS_INSTANCE = {"set_by": "instance", "policy_version": 11}


CLIENTS_ACME = {"set_by": "acme", "policy_version": 7}


CLIENTS_PAYMENTS = {"set_by": "acme/payments", "policy_version": 21}


CLIENTS_VERTEX_PATH = (
    "http://0.0.0.0:5052/v1/proxy/vertex-ai/v1/projects/p/locations/us-east5"
    "/publishers/anthropic/models/{model}:streamRawPredict"
)


CLIENTS_URLS = {
    "anthropic": "http://0.0.0.0:5052/v1/proxy/anthropic/v1/messages",
    "openai": "http://0.0.0.0:5052/v1/proxy/openai/v1/chat/completions",
    "vertex": CLIENTS_VERTEX_PATH,
}


# Per route: the model name the tests block, the identifier it resolves to, and the base model the block names.
CLIENTS_BLOCKED = {
    "anthropic": ("claude-opus-5", "claude_opus_5", "claude_opus_5"),
    "vertex": ("claude-opus-5", "claude_opus_5_vertex", "claude_opus_5"),
    "openai": ("gpt-6-astra", "gpt_6_astra", "gpt_6_astra"),
}


CLIENTS_BLOCKED_NAMES = {
    "anthropic": "Claude Opus 5",
    "vertex": "Claude Opus 5",
    "openai": "GPT-6 Astra",
}


CLIENTS_ALLOWED = {
    "anthropic": "claude-sonnet-4-6",
    "vertex": "claude-sonnet-4-6",
    "openai": "gpt-6.1-sol",
}


CLIENTS_ROUTES = pytest.mark.parametrize("route", ["anthropic", "openai", "vertex"])


def _clients_claim(*levels: dict[str, Any]) -> dict[str, Any]:
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": list(levels) or [CLIENTS_ACME],
    }


def _clients_blocking(base: str, level: dict[str, Any] = CLIENTS_ACME):
    return {**level, "models": [base], "reasons": {base: "cost"}}


def clients_use_boundary(
    claim: Optional[dict[str, Any]], allowed_refs: Optional[frozenset[str]] = None
):
    model_boundary_ctx.set(
        None if claim is None else parse_model_boundary(claim, allowed_refs)
    )


async def clients_refusal_of(
    call, route: str, model: str, **kwargs
) -> ModelBoundaryRefusal:
    with pytest.raises(ModelBoundaryRefusal) as error:
        await call(route, model, **kwargs)
    return error.value


class _ClientsResolvedBoundary:
    def __init__(self, app: ASGIApp, claim: Optional[dict[str, Any]]):
        self.app = app
        self.claim = claim

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope["user"] = CloudConnectorUser(authenticated=True, claims=UserClaims())
        clients_use_boundary(self.claim)
        await self.app(scope, receive, send)


class TestModelBoundary:
    """The model boundary on the ``/v1/proxy/*`` clients: applied beside ``gitlab_allowed_model_refs``, before the
    "Unsupported model" check, with the refusal body of the rest of the gateway (HTTP 403, fields at the top level)."""

    @pytest.fixture(name="catalog", autouse=True)
    def catalog_fixture(self):
        with patch.object(
            ModelSelectionConfig,
            "instance",
            return_value=ModelSelectionConfig(default_models_override={}),
        ):
            yield

    @pytest.fixture(name="two_bases")
    def two_bases_fixture(self):
        config = ModelSelectionConfig.instance()
        definitions = config.get_llm_definitions()
        sonnet = definitions["claude_sonnet_4_6"]
        opus = definitions["claude_opus_5"]
        clashing = {
            **definitions,
            "dup_a": sonnet.model_copy(
                update={
                    "gitlab_identifier": "dup_a",
                    "base_model": "dup_base_a",
                    "params": sonnet.params.model_copy(update={"model": "dup-model"}),
                }
            ),
            "dup_b": opus.model_copy(
                update={
                    "gitlab_identifier": "dup_b",
                    "base_model": "dup_base_b",
                    "params": opus.params.model_copy(update={"model": "dup-model"}),
                }
            ),
            "shadow_a": sonnet.model_copy(
                update={
                    "gitlab_identifier": "shadow_a",
                    "base_model": "shadow",
                    "proxy_provider": None,
                }
            ),
            "shadow": opus.model_copy(
                update={
                    "gitlab_identifier": "shadow",
                    "base_model": "shadow_b",
                    "proxy_provider": None,
                }
            ),
        }
        with patch.object(config, "get_llm_definitions", return_value=clashing):
            yield

    @pytest.fixture(name="served_and_unserved")
    def served_and_unserved_fixture(self):
        """The name "collide" is the base model of a variant the Anthropic route serves, and the identifier of a
        different base model it doesn't.

        No catalog entry has that shape today, so the catalog is patched.
        """
        config = ModelSelectionConfig.instance()
        definitions = config.get_llm_definitions()
        sonnet = definitions["claude_sonnet_4_6"]
        opus = definitions["claude_opus_5"]
        colliding = {
            **definitions,
            "collide_a": sonnet.model_copy(
                update={
                    "gitlab_identifier": "collide_a",
                    "base_model": "collide",
                    "proxy_provider": "anthropic",
                    "params": sonnet.params.model_copy(
                        update={"model": "collide-served"}
                    ),
                }
            ),
            "collide": opus.model_copy(
                update={
                    "gitlab_identifier": "collide",
                    "base_model": "collide_other",
                    "proxy_provider": "vertex-ai",
                    "params": opus.params.model_copy(
                        update={"model": "collide-elsewhere"}
                    ),
                }
            ),
        }
        with patch.object(config, "get_llm_definitions", return_value=colliding):
            yield

    @pytest.fixture(name="reset_boundary", autouse=True)
    def reset_boundary_fixture(self):
        token = model_boundary_ctx.set(None)
        yield
        model_boundary_ctx.reset(token)

    @pytest.fixture(name="provider_keys", autouse=True)
    def provider_keys_fixture(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    @pytest.fixture(name="factories")
    def factories_fixture(self):
        return {
            "anthropic": AnthropicProxyModelFactory(),
            "openai": OpenAIProxyModelFactory(),
            "vertex": VertexAIProxyModelFactory(
                endpoint="us-east5-aiplatform.googleapis.com",
                project="p",
                location="us-east5",
            ),
        }

    @pytest.fixture(name="call")
    def call_fixture(self, factories, request_factory):
        async def run(route: str, model: str, extra: Optional[dict[str, Any]] = None):
            request = request_factory(
                request_url=CLIENTS_URLS[route].format(model=model),
                request_body=json.dumps({"model": model, "messages": []}).encode(),
            )
            if extra is not None:
                request.user = CloudConnectorUser(
                    authenticated=True, claims=UserClaims(extra=extra)
                )
            with patch(
                "ai_gateway.proxy.clients.vertex_ai.access_token", return_value="token"
            ):
                return await factories[route].factory(request)

        return run

    @pytest.mark.asyncio
    class TestBlockedAndAllowed:
        @CLIENTS_ROUTES
        async def test_a_blocked_model_is_refused_with_the_boundary_body(
            self, call, route
        ):
            name, identifier, base = CLIENTS_BLOCKED[route]
            clients_use_boundary(
                _clients_claim(
                    CLIENTS_INSTANCE, _clients_blocking(base, CLIENTS_PAYMENTS)
                )
            )

            refusal = await clients_refusal_of(call, route, name)

            assert refusal.body() == {
                "error": "model_not_allowed",
                "rule": "boundary.model",
                "set_by": "acme/payments",
                "policy_version": 21,
                "requested_model": identifier,
                "message": refusal.message,
            }
            assert "acme/payments" in refusal.message
            assert CLIENTS_BLOCKED_NAMES[route] in refusal.message

        @CLIENTS_ROUTES
        async def test_an_allowed_model_passes_through(self, call, route):
            _, _, base = CLIENTS_BLOCKED[route]
            clients_use_boundary(
                _clients_claim(CLIENTS_INSTANCE, _clients_blocking(base))
            )

            model = await call(route, CLIENTS_ALLOWED[route])

            assert model.model_name == CLIENTS_ALLOWED[route]

        @CLIENTS_ROUTES
        async def test_an_empty_boundary_changes_nothing(self, call, route):
            clients_use_boundary(_clients_claim(CLIENTS_ACME))

            model = await call(route, CLIENTS_BLOCKED[route][0])

            assert model.model_name == CLIENTS_BLOCKED[route][0]

        @CLIENTS_ROUTES
        async def test_no_boundary_changes_nothing(self, call, route):
            model = await call(route, CLIENTS_BLOCKED[route][0])

            assert model.model_name == CLIENTS_BLOCKED[route][0]

    @pytest.mark.asyncio
    class TestRules:
        async def test_a_country_that_is_not_excluded_passes(self, call):
            clients_use_boundary(_clients_claim({**CLIENTS_ACME, "countries": ["CN"]}))

            model = await call("anthropic", "claude-sonnet-4-6")

            assert model.model_name == "claude-sonnet-4-6"

        async def test_a_provider_block_with_another_variant_the_route_cannot_reach(
            self, call
        ):
            clients_use_boundary(
                _clients_claim({**CLIENTS_ACME, "providers": ["Anthropic"]})
            )

            refusal = await clients_refusal_of(call, "anthropic", "claude-opus-5")

            assert refusal.rule == "boundary.provider"
            assert "acme" in refusal.message
            assert "Anthropic" in refusal.message
            assert "Claude Opus 5" in refusal.message
            assert "can't use another provider" in refusal.message

    class TestNameMapping:
        @pytest.mark.parametrize(
            "provider,name,identifier",
            [
                ("anthropic", "claude-opus-5", "claude_opus_5"),
                ("vertex-ai", "claude-opus-5", "claude_opus_5_vertex"),
                (
                    "vertex-ai",
                    "claude-haiku-4-5@20251001",
                    "claude_haiku_4_5_20251001_vertex",
                ),
            ],
        )
        def test_params_model_of_the_routes_provider_comes_first(
            self, provider, name, identifier
        ):
            assert (
                resolve_catalog_definition(provider, name).gitlab_identifier
                == identifier
            )

        @pytest.mark.parametrize(
            "provider,name,identifier",
            [
                ("openai", "gpt-6-1-sol", "gpt_6_1_sol"),
                ("anthropic", "claude-haiku-4-5", "claude_haiku_4_5_20251001"),
            ],
        )
        def test_the_normalised_name_matches_identifiers_and_base_models(
            self, provider, name, identifier
        ):
            assert (
                resolve_catalog_definition(provider, name).gitlab_identifier
                == identifier
            )

        def test_a_name_only_another_providers_entry_matches_resolves_to_nothing(
            self,
        ):
            # Codestral 25.01 is served on Fireworks only.
            assert resolve_catalog_definition("vertex-ai", "codestral-2501") is None

        def test_the_normalised_match_takes_the_variant_the_route_serves(self):
            assert (
                resolve_catalog_definition(
                    "vertex-ai", "claude_opus_5"
                ).gitlab_identifier
                == "claude_opus_5_vertex"
            )

        @pytest.mark.parametrize("name", ["nope", "", "gpt-nothing", "claude-opus"])
        def test_a_name_that_matches_nothing_resolves_to_nothing(self, name):
            assert resolve_catalog_definition("anthropic", name) is None

        def test_a_name_longer_than_any_catalog_name_is_not_normalized(self):
            # A request body can carry a name of any length; normalizing one runs a regex over all of it.
            with patch(
                "ai_gateway.proxy.clients.base.normalize_model_name",
                wraps=normalize_model_name,
            ) as normalize:
                assert (
                    resolve_catalog_definition(
                        "anthropic", "claude-opus-5" + "-" * 100_000
                    )
                    is None
                )
                assert (
                    resolve_catalog_definition(
                        "openai", "gpt-6-1-sol"
                    ).gitlab_identifier
                    == "gpt_6_1_sol"
                )

            normalize.assert_called_once_with("gpt-6-1-sol")

        @pytest.mark.usefixtures("two_bases")
        @pytest.mark.parametrize("name", ["dup-model", "shadow"])
        def test_a_name_that_matches_several_base_models_resolves_to_nothing(
            self, name
        ):
            assert resolve_catalog_definition("anthropic", name) is None

        @pytest.mark.usefixtures("served_and_unserved")
        def test_a_name_with_one_base_still_resolves_beside_a_collision(self):
            assert (
                resolve_catalog_definition("anthropic", "collide-a").gitlab_identifier
                == "collide_a"
            )

    @pytest.mark.asyncio
    class TestUnresolvedNames:
        @CLIENTS_ROUTES
        async def test_a_name_that_matches_nothing_gets_the_unsupported_model_error(
            self, call, route
        ):
            model_boundary_ctx.set(parse_model_boundary(_clients_claim(CLIENTS_ACME)))

            with pytest.raises(fastapi.HTTPException) as error:
                await call(route, "no-such-model")

            assert (error.value.status_code, error.value.detail) == (
                400,
                "Unsupported model",
            )

        @CLIENTS_ROUTES
        async def test_a_name_that_matches_nothing_is_refused_when_models_are_blocked(
            self, call, route
        ):
            clients_use_boundary(
                _clients_claim(
                    CLIENTS_INSTANCE,
                    _clients_blocking("claude_opus_5", CLIENTS_PAYMENTS),
                )
            )

            refusal = await clients_refusal_of(call, route, "no-such-model")

            assert (refusal.rule, refusal.set_by, refusal.policy_version) == (
                "boundary.model",
                "acme/payments",
                21,
            )
            assert refusal.requested_model == "no-such-model"
            assert "acme/payments" in refusal.message
            assert "no-such-model" in refusal.message

        @pytest.mark.parametrize(
            ("block", "rule"),
            [
                pytest.param(
                    {"families": ["GPT"]}, "boundary.family", id="family-only"
                ),
                pytest.param(
                    {"countries": ["CN"]}, "boundary.provenance", id="country-only"
                ),
                pytest.param(
                    {"providers": ["Fireworks"]},
                    "boundary.provider",
                    id="provider-only",
                ),
            ],
        )
        async def test_a_name_that_matches_nothing_is_refused_under_a_block_on_what_the_catalog_records(
            self, call, block, rule
        ):
            clients_use_boundary(_clients_claim({**CLIENTS_ACME, **block}))

            refusal = await clients_refusal_of(call, "anthropic", "no-such-model")

            assert (refusal.rule, refusal.requested_model) == (rule, "no-such-model")
            assert "acme" in refusal.message
            assert "no-such-model" in refusal.message

        @pytest.mark.parametrize(
            "provider",
            [
                pytest.param(
                    "Gemini Enterprise Agent Platform", id="the-routes-provider"
                ),
                pytest.param("Fireworks", id="the-catalog-entrys-provider"),
            ],
        )
        async def test_a_name_only_another_providers_entry_matches_is_refused_under_any_provider_block(
            self, call, provider
        ):
            name = "codestral-2501"
            clients_use_boundary(
                _clients_claim({**CLIENTS_ACME, "providers": [provider]})
            )

            refusal = await clients_refusal_of(call, "vertex", name)

            assert (refusal.rule, refusal.requested_model) == (
                "boundary.provider",
                name,
            )
            # The name has no entry on this route, so GitLab can't check it here, whatever other routes serve.
            assert f"GitLab can't check {name} on this route" in refusal.message
            assert "doesn't know" not in refusal.message

        async def test_a_google_text_model_passes_a_block_its_vertex_entry_clears(
            self, call
        ):
            name = KindVertexTextModel.TEXTEMBEDDING_005.value
            clients_use_boundary(_clients_claim(_clients_blocking("claude_opus_5")))

            assert (await call("vertex", name)).model_name == name

        async def test_a_google_text_model_is_refused_when_its_provider_is_blocked(
            self, call
        ):
            name = KindVertexTextModel.TEXTEMBEDDING_005.value
            clients_use_boundary(
                _clients_claim(
                    {**CLIENTS_ACME, "providers": ["Gemini Enterprise Agent Platform"]}
                )
            )

            refusal = await clients_refusal_of(call, "vertex", name)

            assert (refusal.rule, refusal.requested_model) == (
                "boundary.provider",
                "text_embedding_005_vertex",
            )
            assert "Gemini Enterprise Agent Platform" in refusal.message
            assert "text-embedding-005" in refusal.message
            assert "doesn't know" not in refusal.message

        @pytest.mark.usefixtures("two_bases")
        async def test_an_ambiguous_name_is_refused_rather_than_mapped_to_an_allowed_model(
            self, call
        ):
            clients_use_boundary(_clients_claim(_clients_blocking("dup_base_b")))

            refusal = await clients_refusal_of(call, "anthropic", "dup-model")

            assert refusal.rule == "boundary.model"
            assert refusal.requested_model == "dup-model"

        @pytest.mark.usefixtures("served_and_unserved")
        @pytest.mark.parametrize("blocked", ["collide_other", "collide"])
        async def test_a_cross_provider_collision_is_refused_as_unrecorded(
            self, call, blocked
        ):
            clients_use_boundary(_clients_claim(_clients_blocking(blocked)))

            refusal = await clients_refusal_of(call, "anthropic", "collide")

            assert (refusal.rule, refusal.requested_model) == (
                "boundary.model",
                "collide",
            )

        async def test_a_blocked_model_the_route_does_not_support_gets_the_403_not_the_400(
            self, call
        ):
            clients_use_boundary(_clients_claim(_clients_blocking("gpt_6_1_sol")))

            refusal = await clients_refusal_of(call, "openai", "gpt-6-1-sol")

            assert (refusal.rule, refusal.requested_model) == (
                "boundary.model",
                "gpt_6_1_sol",
            )
            assert "acme" in refusal.message

        async def test_an_allowed_model_the_route_does_not_support_keeps_the_400(
            self, call
        ):
            clients_use_boundary(_clients_claim(_clients_blocking("gpt_6_astra")))

            with pytest.raises(fastapi.HTTPException) as error:
                await call("openai", "gpt-6-1-sol")

            assert (error.value.status_code, error.value.detail) == (
                400,
                "Unsupported model",
            )

    @pytest.mark.asyncio
    class TestNoBoundary:
        async def test_the_400_still_comes_before_the_allowlist_403(self, call):
            with pytest.raises(fastapi.HTTPException) as error:
                await call(
                    "openai", "no-such-model", extra={"gitlab_allowed_model_refs": []}
                )

            assert error.value.status_code == 400

    @pytest.mark.asyncio
    class TestMalformedBoundary:
        @CLIENTS_ROUTES
        async def test_denies_every_request(self, call, route):
            model_boundary_ctx.set(parse_model_boundary("garbage"))

            for name in (
                CLIENTS_BLOCKED[route][0],
                CLIENTS_ALLOWED[route],
                "no-such-model",
            ):
                refusal = await clients_refusal_of(call, route, name)

                assert (refusal.rule, refusal.set_by, refusal.policy_version) == (
                    "boundary.malformed",
                    None,
                    0,
                )

    @pytest.mark.asyncio
    class TestBothClaims:
        @CLIENTS_ROUTES
        async def test_a_model_the_boundary_allows_and_the_allowlist_does_not_is_refused_by_the_allowlist(
            self, call, route
        ):
            _, _, base = CLIENTS_BLOCKED[route]
            clients_use_boundary(_clients_claim(_clients_blocking(base)))

            with pytest.raises(fastapi.HTTPException) as error:
                await call(
                    route,
                    CLIENTS_ALLOWED[route],
                    extra={"gitlab_allowed_model_refs": [base]},
                )

            assert (error.value.status_code, error.value.detail) == (
                403,
                "Model is not allowed by the namespace model allowlist",
            )

        @CLIENTS_ROUTES
        async def test_a_model_both_allow_passes(self, call, route):
            _, _, base = CLIENTS_BLOCKED[route]
            allowed = {
                "anthropic": "claude_sonnet_4_6",
                "vertex": "claude_sonnet_4_6",
                "openai": "gpt_6_1_sol",
            }[route]
            clients_use_boundary(_clients_claim(_clients_blocking(base)))

            model = await call(
                route,
                CLIENTS_ALLOWED[route],
                extra={"gitlab_allowed_model_refs": [allowed]},
            )

            assert model.model_name == CLIENTS_ALLOWED[route]

        async def test_the_boundary_is_named_when_both_refuse(self, call):
            clients_use_boundary(_clients_claim(_clients_blocking("claude_opus_5")))

            refusal = await clients_refusal_of(
                call,
                "anthropic",
                "claude-opus-5",
                extra={"gitlab_allowed_model_refs": []},
            )

            assert refusal.rule == "boundary.model"

    class TestHttpRefusal:
        @pytest.fixture(name="client")
        def client_fixture(self):
            claim = _clients_claim(
                CLIENTS_INSTANCE, _clients_blocking("claude_opus_5", CLIENTS_PAYMENTS)
            )
            app = FastAPI(
                middleware=[
                    Middleware(RawContextMiddleware),
                    Middleware(_ClientsResolvedBoundary, claim=claim),
                ]
            )
            setup_custom_exception_handlers(app)
            factory = AnthropicProxyModelFactory()

            @app.post("/v1/proxy/anthropic/v1/messages")
            async def messages(request: Request):
                model = await factory.factory(request)
                return {"model": model.model_name}

            return TestClient(app)

        @pytest.mark.parametrize(
            "body",
            [
                pytest.param('{"model": NaN}', id="nan"),
                pytest.param('{"model": ["claude-opus-5"]}', id="list"),
                pytest.param('{"model": {"name": "claude-opus-5"}}', id="object"),
                pytest.param('{"model": null}', id="null"),
                pytest.param('{"model": 42}', id="number"),
                # A proxy route has no body limit: a long name would fill the refusal and the access log.
                pytest.param(
                    '{"model": "' + "m" * 256 + '"}', id="unknown-name-over-255"
                ),
                # A lone surrogate parses, but the refusal body can't encode it.
                pytest.param('{"model": "\\ud800"}', id="lone-surrogate"),
            ],
        )
        def test_a_model_that_cannot_be_echoed_is_refused_with_a_string_in_its_place(
            self, client, body
        ):
            with patch("ai.apps.aigw.server.context") as access_log:
                response = client.post(
                    "/v1/proxy/anthropic/v1/messages",
                    content=body,
                    headers={"content-type": "application/json"},
                )

            assert response.status_code == 403
            assert response.json()["requested_model"] == UNNAMED_MODEL
            assert len(response.text) < 1000
            # The access log takes its fields from the same refusal, so they are bounded with the body.
            access_log.update.assert_called_once_with(
                {
                    "model_boundary_outcome": "refused",
                    "model_boundary_rule": "boundary.model",
                    "model_boundary_set_by": "acme/payments",
                    "model_boundary_policy_version": 21,
                    "model_boundary_requested_model": UNNAMED_MODEL,
                }
            )

        @pytest.mark.parametrize(
            "model",
            [
                pytest.param("", id="empty-string"),
                pytest.param("模型-é", id="non-ascii"),
                pytest.param("m" * 255, id="255-characters"),
            ],
        )
        def test_a_string_outside_the_catalog_is_refused_by_name(self, client, model):
            response = client.post(
                "/v1/proxy/anthropic/v1/messages", json={"model": model}
            )

            assert response.status_code == 403
            assert json.loads(response.text)["requested_model"] == model
