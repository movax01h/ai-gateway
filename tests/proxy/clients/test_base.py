# pylint: disable=line-too-long
import json
from unittest.mock import Mock

import fastapi
import httpx
import litellm
import pytest
from fastapi.responses import JSONResponse
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from starlette.datastructures import Headers

from ai_gateway.config import get_config
from ai_gateway.instrumentators.model_requests import (
    ModelRequestInstrumentator,
    init_llm_operations,
)
from ai_gateway.model_selection import (
    ModelSelectionConfig,
    PaidCreditsModelAccessError,
)
from ai_gateway.proxy.clients.base import (
    ProxyClient,
    ProxyModel,
    _usage_from_raw_response,
    current_proxy_client,
    enforce_model_allowlist,
    litellm_async_success_callback,
)
from lib.billing_events import BillingEvent
from lib.billing_events.service import ExecutionEnvironment
from lib.context.model import paid_credit_models_allowed_ctx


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
