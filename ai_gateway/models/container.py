import httpx
from dependency_injector import containers, providers
from openai import AsyncOpenAI

from ai_gateway.config import ConfigModelLimits
from ai_gateway.models import mock
from ai_gateway.models.agent_model import AgentModel
from ai_gateway.models.amazon_q import AmazonQModel
from ai_gateway.models.anthropic import AnthropicChatModel, AnthropicModel
from ai_gateway.models.base import init_anthropic_client
from ai_gateway.models.litellm import LiteLlmChatModel, LiteLlmTextGenModel
from ai_gateway.proxy.clients import (
    AnthropicProxyModelFactory,
    OpenAIProxyModelFactory,
    ProxyClient,
    VertexAIProxyModelFactory,
)

__all__ = [
    "ContainerModels",
]


def _init_async_fireworks_client(
    model_keys: dict, fireworks_api_base_url: str
) -> AsyncOpenAI | None:
    api_key = model_keys.get("fireworks_provider_api_key")
    if api_key and fireworks_api_base_url:
        return AsyncOpenAI(
            api_key=api_key,
            base_url=fireworks_api_base_url,
            http_client=httpx.AsyncClient(),
        )

    return None


class ContainerModels(containers.DeclarativeContainer):
    # We need to resolve the model based on the model name provided by the upstream container.
    # Hence, `AnthropicModel.from_model_name` is only partially applied here.

    config = providers.Configuration(strict=True)
    integrations = providers.DependenciesContainer()
    internal_event = providers.DependenciesContainer()
    billing_event = providers.DependenciesContainer()

    _mock_selector = providers.Callable(
        lambda mock_model_responses: "mocked" if mock_model_responses else "original",
        config.mock_model_responses,
    )

    async_fireworks_client = providers.Singleton(
        _init_async_fireworks_client,
        model_keys=config.model_keys,
        fireworks_api_base_url=config.fireworks_api_base_url,
    )

    http_client_anthropic = providers.Singleton(init_anthropic_client)

    anthropic_claude = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            AnthropicModel.from_model_name, client=http_client_anthropic
        ),
        mocked=providers.Factory(mock.LLM),
    )

    anthropic_claude_chat = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            AnthropicChatModel.from_model_name,
            client=http_client_anthropic,
        ),
        mocked=providers.Factory(mock.ChatModel),
    )

    litellm = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            LiteLlmTextGenModel.from_model_name,
            custom_models_enabled=config.custom_models.enabled,
            user_id_header=config.custom_models.user_id_header,
            disable_streaming=config.custom_models.disable_streaming,
            provider_keys=config.model_keys,
            async_fireworks_client=async_fireworks_client,
            vertex_model_location=config.vertex_text_model.location,
            fireworks_api_base_url=config.fireworks_api_base_url,
            bedrock_guardrail_config=config.bedrock_guardrail_config,
        ),
        mocked=providers.Factory(mock.LLM),
    )

    litellm_chat = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            LiteLlmChatModel.from_model_name,
            custom_models_enabled=config.custom_models.enabled,
            user_id_header=config.custom_models.user_id_header,
            disable_streaming=config.custom_models.disable_streaming,
            provider_keys=config.model_keys,
            async_fireworks_client=async_fireworks_client,
            fireworks_api_base_url=config.fireworks_api_base_url,
            bedrock_guardrail_config=config.bedrock_guardrail_config,
        ),
        mocked=providers.Factory(mock.ChatModel),
    )

    agent_model = providers.Factory(AgentModel)

    amazon_q_model = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            AmazonQModel,
            client_factory=integrations.amazon_q_client_factory,
        ),
        mocked=providers.Factory(mock.LLM),
    )

    proxy_client = providers.Selector(
        _mock_selector,
        original=providers.Factory(
            ProxyClient,
            limits=providers.Factory(ConfigModelLimits, config.model_engine_limits),
            internal_event_client=internal_event.client,
            billing_event_service=billing_event.service,
        ),
        mocked=providers.Factory(mock.ProxyClient),
    )

    anthropic_proxy_model_factory = providers.Factory(AnthropicProxyModelFactory)
    vertexai_proxy_model_factory = providers.Factory(
        VertexAIProxyModelFactory,
        endpoint=config.vertex_text_model.endpoint,
        project=config.vertex_text_model.project,
        location=config.vertex_text_model.location,
    )
    openai_proxy_model_factory = providers.Factory(OpenAIProxyModelFactory)
