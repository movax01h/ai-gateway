import functools
import json
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, NamedTuple, Optional, override

import httpx
import httpx2
import structlog
from anthropic import AsyncAnthropic
from anthropic._base_client import _DefaultAsyncHttpxClient
from anthropic.lib.credentials import AccessTokenProvider
from google.cloud.aiplatform.gapic import PredictionServiceAsyncClient
from pydantic import BaseModel

from ai_gateway.config import Config, ConfigBedrockGuardrail
from ai_gateway.instrumentators.model_requests import ModelRequestInstrumentator
from ai_gateway.model_metadata import PROVIDERS_WITHOUT_API_BASE
from ai_gateway.models.guardrails import bedrock_guardrail_params
from ai_gateway.structured_logging import can_log_request_data, get_request_logger

# TODO: The instrumentator needs the config here to know what limit needs to be
# reported for a model. This would be nicer if we dependency inject the instrumentator
# into the model itself
# https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/384
config = Config()

__all__ = [
    "ANTHROPIC_FACILITATOR_KEY_HEADER",
    "SERVER_KEYED_PROVIDERS",
    "KindModelProvider",
    "ModelAPICallError",
    "ModelAPIError",
    "ModelBase",
    "ModelMetadata",
    "TokensConsumptionMetadata",
    "grpc_connect_vertex",
    "init_anthropic_client",
    "init_google_gen_vertex_ai_http_client",
    "validate_custom_endpoint",
]

log = structlog.stdlib.get_logger("models")
request_log = get_request_logger("models")

# GitLab-managed providers whose metadata builders take the model identifier from the model
# definition and get the provider key that the server injects.
SERVER_KEYED_PROVIDERS = frozenset({"fireworks_ai", "mistral"})


def validate_custom_endpoint(
    custom_models_enabled: bool,
    api_base: Optional[str],
    api_key: Optional[str],
    allowed_api_bases: frozenset[str] = frozenset(),
    custom_llm_provider: Optional[str] = None,
) -> None:
    """Raise ValueError if a custom endpoint is not permitted.

    When custom_models_enabled is False, only endpoints explicitly listed in allowed_api_bases (operator-configured via
    env vars) are accepted. URLs are compared after stripping trailing slashes so that semantically equivalent bases are
    not rejected due to formatting differences.

    A provider in SERVER_KEYED_PROVIDERS waives the api_key check only, because those models carry a server-injected
    provider key. api_base is checked against allowed_api_bases for every provider, trusted or not.
    """
    if custom_models_enabled:
        return

    allowlisted = api_base is not None and api_base.rstrip("/") in {
        b.rstrip("/") for b in allowed_api_bases
    }

    if api_base is not None and not allowlisted:
        raise ValueError(
            "specifying custom models endpoint is disabled: api_base is not allowed"
        )
    if (
        api_key is not None
        and not allowlisted
        and custom_llm_provider not in SERVER_KEYED_PROVIDERS
    ):
        raise ValueError(
            "specifying custom models endpoint is disabled: api_key is not allowed"
        )


class KindModelProvider(StrEnum):
    ANTHROPIC = "anthropic"
    VERTEX_AI = "vertex-ai"
    LITELLM = "litellm"
    MISTRALAI = "codestral"
    FIREWORKS = "fireworks_ai"
    AMAZON_Q = "amazon_q"
    GITLAB = "gitlab"

    @property
    def is_custom_provider(self) -> bool:
        """Only custom-model (GitLab Duo Self-Hosted) traffic sends "litellm" or "codestral"."""
        return self in (KindModelProvider.LITELLM, KindModelProvider.MISTRALAI)

    @classmethod
    def from_definition_provider(cls, provider: Optional[str]) -> "KindModelProvider":
        if provider == "Anthropic":
            return KindModelProvider.ANTHROPIC
        if provider == "Gemini Enterprise Agent Platform":
            return KindModelProvider.VERTEX_AI
        if provider == "Fireworks":
            return KindModelProvider.FIREWORKS
        raise ValueError(f"Unknown provider for KindModelProvider: {provider}")


class ModelAPIError(Exception):
    def __init__(self, message: str, errors: tuple = (), details: tuple = ()):
        self.message = message
        self._errors = errors
        self._details = details

    @override
    def __str__(self):
        message = self.message

        if self.details:
            message = f"{message} {self.details}"

        return message

    @property
    def errors(self) -> list[Any]:
        return list(self._errors)

    @property
    def details(self) -> list[Any]:
        return list(self._details)


class ModelAPICallError(ModelAPIError):
    code: Optional[int] = None

    def __init__(self, message: str, errors: tuple = (), details: tuple = ()):
        super().__init__(f"{self.code} {message}", errors=errors, details=details)


class TokensConsumptionMetadata(BaseModel):
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    max_output_tokens_used: bool = False
    # number of tokens sent to AI Gateway
    context_tokens_sent: Optional[int] = None
    # number of tokens from context used in the prompt
    context_tokens_used: Optional[int] = None


class ModelMetadata(NamedTuple):
    name: str
    engine: str
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    identifier: Optional[str] = None


class ModelBase(ABC):
    @property
    def input_token_limit(self) -> int:
        # Default token limit
        return 2_048

    @property
    def instrumentator(self) -> ModelRequestInstrumentator:
        return ModelRequestInstrumentator(
            model_engine=self.metadata.engine,
            model_name=self.metadata.name,
            limits=config.model_engine_limits.for_model(
                engine=self.metadata.engine, name=self.metadata.name
            ),
        )

    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        pass

    def model_metadata_to_params(
        self,
        bedrock_guardrail_config: Optional[ConfigBedrockGuardrail] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "api_base": str(self.metadata.endpoint),
            "api_key": str(self.metadata.api_key),
            "model": self.metadata.name,
        }

        if not self.metadata.identifier:
            return params

        provider, _, model_name = self.metadata.identifier.partition("/")

        if model_name:
            params["custom_llm_provider"] = provider
            params["model"] = model_name

            if provider in PROVIDERS_WITHOUT_API_BASE:
                del params["api_base"]
        else:
            params["custom_llm_provider"] = "custom_openai"
            params["model"] = self.metadata.identifier

        params.update(
            bedrock_guardrail_params(
                params.get("custom_llm_provider"), bedrock_guardrail_config
            )
        )

        return params


def grpc_connect_vertex(client_options: dict) -> PredictionServiceAsyncClient:
    log.info("Initializing Vertex AI client", **client_options)

    # Ignore the typecheck for this line until the type is changed to Union upstream:
    # https://github.com/googleapis/python-aiplatform/pull/5272
    return PredictionServiceAsyncClient(client_options=client_options)  # type: ignore


def _request_timeout_extension(
    request: httpx.Request | httpx2.Request,
) -> dict | float | None:
    """Extract the effective per-request timeout httpx attached to the request.

    This is the ground-truth value the HTTP layer enforces (litellm's aiohttp
    transport maps the ``read`` component to an idle socket-read timeout),
    after all upstream merging of prompt params, model params and factory
    defaults.
    """
    timeout = request.extensions.get("timeout")
    if isinstance(timeout, dict):
        return dict(timeout)
    return timeout


async def log_request(request: httpx.Request | httpx2.Request):
    if can_log_request_data():
        request_log.info(
            "Request to LLM",
            source=__name__,
            request_method=request.method,
            request_url=request.url,
            request_timeout=_request_timeout_extension(request),
            request_content_json=json.loads(request.content.decode("utf8")),
        )
    else:
        log.info(
            "Request to LLM",
            source=__name__,
            request_method=request.method,
            request_url=request.url,
            request_timeout=_request_timeout_extension(request),
            request_content_json={},
        )


ANTHROPIC_FACILITATOR_KEY_HEADER = "anthropic-facilitator-key"


@functools.cache
def _warn_facilitator_key_missing() -> None:
    # Once per process, so a half-configured deployment is visible without a line per request.
    log.warning(
        "ANTHROPIC_FACILITATOR_KEY is not configured; Anthropic API requests "
        "are sent without the facilitator header"
    )


def anthropic_facilitator_headers() -> dict[str, str]:
    """Return the facilitator header, or an empty dict when no key is configured.

    Apply this only where the destination is guaranteed to be the Anthropic API. Do not add it to
    Bedrock, Vertex or custom-endpoint requests, and do not bake it into the shared
    `init_anthropic_client` singleton, since `with_options()` merges rather than replaces headers.
    """
    key = config.anthropic_facilitator_key
    if not key:
        _warn_facilitator_key_missing()
        return {}

    return {ANTHROPIC_FACILITATOR_KEY_HEADER: key.get_secret_value()}


def init_anthropic_client(
    credentials: Optional[AccessTokenProvider] = None,
) -> AsyncAnthropic:
    """Build an `AsyncAnthropic` client with the gateway's connection pool and request logging.

    Without `credentials` the SDK resolves `ANTHROPIC_API_KEY` from the environment. With them, it
    authenticates through that provider instead (e.g. workload identity federation) and does not
    consult the environment, so a static key cannot shadow the federated token.
    """
    # Setting 30 seconds to the keep-alive expiry to avoid TLS handshake on every request.
    # See https://www.python-httpx.org/advanced/resource-limits/ for more information.
    limits: httpx2.Limits = httpx2.Limits(
        max_connections=1000, max_keepalive_connections=100, keepalive_expiry=30
    )

    http_client: httpx2.AsyncClient = _DefaultAsyncHttpxClient(
        limits=limits, event_hooks={"request": [log_request]}
    )

    if credentials is not None:
        return AsyncAnthropic(credentials=credentials, http_client=http_client)

    return AsyncAnthropic(http_client=http_client)


def init_google_gen_vertex_ai_http_client() -> httpx.AsyncClient:
    # Shared, pooled connection pool for all Vertex Gemini requests (see
    # `ai_gateway.models.v2.chat_google_genai.connect_google_gen_vertex_ai`). Safe to share despite
    # each resolution getting its own `Client`: google-genai never closes a caller-provided
    # `httpx_async_client` itself.
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=1000),
        event_hooks={"request": [log_request]},
    )
