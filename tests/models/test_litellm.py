# pylint: disable=too-many-lines
from typing import AsyncIterator, Optional, cast
from unittest.mock import AsyncMock, MagicMock, Mock, PropertyMock, patch

import pytest
from litellm.exceptions import APIConnectionError, InternalServerError

from ai_gateway.config import ConfigBedrockGuardrail, get_config
from ai_gateway.model_selection.models import (
    ChatLiteLLMParams,
    CompletionLiteLLMParams,
    CompletionType,
)
from ai_gateway.models import KindLiteLlmModel, LiteLlmChatModel
from ai_gateway.models.base import KindModelProvider, ModelMetadata
from ai_gateway.models.base_chat import Message, Role
from ai_gateway.models.base_text import TextGenModelChunk, TextGenModelOutput
from ai_gateway.models.guardrails import BEDROCK_GUARDRAIL_PROVIDERS
from ai_gateway.models.litellm import (
    DEFAULT_TOKEN_LIMIT,
    STUBBED_API_KEY,
    LiteLlmAPIConnectionError,
    LiteLlmInternalServerError,
    LiteLlmTextGenModel,
    ModelCompletionType,
    _get_fireworks_config,
    _init_litellm_model_metadata,
)
from ai_gateway.models.vertex_text import KindVertexTextModel
from ai_gateway.tracking import SnowplowEventContext


class TestKindLiteLlmModel:
    def test_chat_model(self):
        assert KindLiteLlmModel.MISTRAL.chat_model() == "custom_openai/mistral"
        assert KindLiteLlmModel.CODESTRAL.chat_model() == "custom_openai/codestral"
        assert KindLiteLlmModel.CODEGEMMA.chat_model() == "custom_openai/codegemma"
        assert KindLiteLlmModel.CODELLAMA.chat_model() == "custom_openai/codellama"
        assert (
            KindLiteLlmModel.DEEPSEEKCODER.chat_model() == "custom_openai/deepseekcoder"
        )
        assert (
            KindLiteLlmModel.CODESTRAL.chat_model(provider=KindModelProvider.MISTRALAI)
            == "codestral/codestral"
        )

    def test_text_model(self):
        assert (
            KindLiteLlmModel.CODEGEMMA.text_model()
            == "text-completion-custom_openai/codegemma"
        )
        assert (
            KindLiteLlmModel.CODESTRAL.text_model()
            == "text-completion-custom_openai/codestral"
        )
        assert (
            KindLiteLlmModel.CODESTRAL.text_model(provider=KindModelProvider.MISTRALAI)
            == "text-completion-codestral/codestral"
        )
        assert (
            KindVertexTextModel.CODESTRAL_2501.text_model(
                provider=KindModelProvider.VERTEX_AI
            )
            == "vertex_ai/codestral-2501"
        )


class TestLiteLlmChatModel:
    @pytest.fixture(name="endpoint")
    def endpoint_fixture(self):
        return "http://127.0.0.1:1111/v1"

    @pytest.fixture(name="api_key")
    def api_key_fixture(self):
        return "specified-api-key"

    @pytest.fixture(name="identifier")
    def identifier_fixture(self):
        return "provider/some-cool-model"

    @pytest.fixture(name="lite_llm_chat_model")
    def lite_llm_chat_model_fixture(self, endpoint, api_key, identifier):
        return LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint=endpoint,
            api_key=api_key,
            identifier=identifier,
            custom_models_enabled=True,
            disable_streaming=False,
        )

    @pytest.mark.parametrize(
        ("model_name", "expected_limit"),
        [
            (KindLiteLlmModel.CODEGEMMA, 8_192),
            (KindLiteLlmModel.CODELLAMA, 16_384),
            (KindLiteLlmModel.CODESTRAL, 32_768),
        ],
    )
    def test_max_model_len(self, model_name: str, expected_limit: int):
        model = LiteLlmChatModel.from_model_name(name=model_name)
        assert model.input_token_limit == expected_limit

    @pytest.mark.parametrize(
        (
            "model_name",
            "api_key",
            "identifier",
            "provider",
            "custom_models_enabled",
            "provider_keys",
            "expected_name",
            "expected_api_key",
            "expected_engine",
            "expected_endpoint",
            "expected_identifier",
        ),
        [
            (
                "mistral",
                "",
                "provider/some-cool-model",
                KindModelProvider.LITELLM,
                True,
                {},
                "custom_openai/mistral",
                "stubbed-api-key",
                "litellm",
                "http://127.0.0.1:1111/v1",
                "provider/some-cool-model",
            ),
            (
                "codestral",
                "",
                "",
                KindModelProvider.MISTRALAI,
                True,
                {},
                "codestral/codestral",
                "stubbed-api-key",
                "codestral",
                "http://127.0.0.1:1111/v1",
                "",
            ),
            (
                "codestral",
                None,
                "",
                KindModelProvider.MISTRALAI,
                True,
                {"mistral_api_key": "stubbed-api-key"},
                "codestral/codestral",
                "stubbed-api-key",
                "codestral",
                "http://127.0.0.1:1111/v1",
                "",
            ),
            (
                "qwen2p5-coder-7b",
                "",
                None,
                KindModelProvider.FIREWORKS,
                True,
                {"fireworks_provider_api_key": "stubbed-api-key"},
                "fireworks_ai/qwen2p5-coder-7b",
                "stubbed-api-key",
                "fireworks_ai",
                "https://fireworks.endpoint",
                "fireworks_ai/provider/some-cool-model#deployment_id",
            ),
            (
                "codestral-2501",
                "",
                None,
                KindModelProvider.FIREWORKS,
                True,
                {"fireworks_provider_api_key": "stubbed-api-key"},
                "fireworks_ai/codestral-2501",
                "stubbed-api-key",
                "fireworks_ai",
                "https://fireworks.endpoint",
                "fireworks_ai/provider/some-cool-model#deployment_id",
            ),
        ],
    )
    def test_from_model_name(
        self,
        model_name: str,
        api_key: Optional[str],
        identifier: Optional[str],
        provider: KindModelProvider,
        custom_models_enabled: bool,
        provider_keys: dict,
        expected_name: str,
        expected_api_key: str,
        expected_engine: str,
        expected_endpoint: str,
        expected_identifier: str,
        endpoint,
    ):
        with patch(
            "ai_gateway.models.litellm._get_fireworks_config",
            return_value=(
                "https://fireworks.endpoint",
                "provider/some-cool-model#deployment_id",
            ),
        ):
            model = LiteLlmChatModel.from_model_name(
                name=model_name,
                api_key=api_key,
                endpoint=endpoint,
                custom_models_enabled=custom_models_enabled,
                provider=provider,
                identifier=identifier,
                provider_keys=provider_keys,
            )

        assert model.metadata.name == expected_name
        assert model.metadata.endpoint == expected_endpoint
        assert model.metadata.api_key == expected_api_key
        assert model.metadata.engine == expected_engine
        assert model.metadata.identifier == expected_identifier

        model = LiteLlmChatModel.from_model_name(name=model_name, api_key=None)

        assert model.metadata.endpoint is None

        if provider == KindModelProvider.LITELLM:
            with pytest.raises(
                ValueError, match="specifying custom models endpoint is disabled"
            ):
                LiteLlmChatModel.from_model_name(name=model_name, endpoint=endpoint)

            with pytest.raises(
                ValueError, match="specifying custom models endpoint is disabled"
            ):
                LiteLlmChatModel.from_model_name(name=model_name, api_key="api-key")

    @pytest.mark.asyncio
    async def test_generate(self, lite_llm_chat_model, mock_litellm_acompletion):
        expected_messages = [{"role": "user", "content": "Test message"}]

        messages = [Message(content="Test message", role=Role.USER)]
        output = await lite_llm_chat_model.generate(messages)
        assert isinstance(output, TextGenModelOutput)
        assert output.text == "Test response"
        assert output.metadata.output_tokens == 999

        mock_litellm_acompletion.assert_called_with(
            messages=expected_messages,
            stream=False,
            temperature=0.2,
            top_p=0.95,
            max_tokens=2048,
            timeout=300.0,
            stop=["</new_code>"],
            api_base="http://127.0.0.1:1111/v1",
            api_key="specified-api-key",
            model="some-cool-model",
            custom_llm_provider="provider",
        )

    @pytest.mark.asyncio
    async def test_generate_wraps_string_prompt_as_user_message(
        self, lite_llm_chat_model, mock_litellm_acompletion
    ):
        """A plain string prompt must be sent as a single user message."""
        await lite_llm_chat_model.generate("hello")

        assert mock_litellm_acompletion.call_args.kwargs["messages"] == [
            {"role": "user", "content": "hello"}
        ]

    @pytest.mark.asyncio
    async def test_generate_fireworks_disables_prompt_caching(
        self, mock_litellm_acompletion
    ):
        """Fireworks chat requests must use the Fireworks client and disable prompt caching."""
        fireworks_client = Mock()
        with patch(
            "ai_gateway.models.litellm._get_fireworks_config",
            return_value=("https://fireworks.endpoint", "some-identifier"),
        ):
            model = LiteLlmChatModel.from_model_name(
                name="codestral-2501",
                provider=KindModelProvider.FIREWORKS,
                provider_keys={"fireworks_provider_api_key": "k"},
                async_fireworks_client=fireworks_client,
            )

        await model.generate([Message(content="hello", role=Role.USER)])

        kwargs = mock_litellm_acompletion.call_args.kwargs
        assert kwargs["client"] is fireworks_client
        assert kwargs["prompt_cache_max_len"] == 0

    def test_from_model_name_raises_when_model_unknown(self):
        """An unknown chat model name must fail with a clear error."""
        with pytest.raises(
            ValueError, match="no model found by the name 'does-not-exist'"
        ):
            LiteLlmChatModel.from_model_name(name="does-not-exist")

    def test_specifications_defaults_to_empty(self, lite_llm_chat_model):
        # A model without an entry in MODEL_SPECIFICATIONS exposes an empty
        # specifications mapping.
        assert lite_llm_chat_model.specifications == {}

    def test_specifications_returns_empty_when_provider_is_none(self):
        model = LiteLlmChatModel(
            model_name=KindLiteLlmModel.MISTRAL,
            provider=None,
            metadata=ModelMetadata(name="mistral", engine="litellm"),
        )

        assert model.specifications == {}

    def test_request_timeout_uses_global_config(self, lite_llm_chat_model):
        # A global AIGW_DUO_CHAT__MODEL_REQUEST_TIMEOUT applies to every chat
        # model that has no per-model override.
        config = get_config()
        with patch.object(config.duo_chat, "model_request_timeout", 600.0):
            assert lite_llm_chat_model._request_timeout() == 600.0

    def test_request_timeout_prefers_per_model_override(self, lite_llm_chat_model):
        # A per-model MODEL_SPECIFICATIONS timeout takes precedence over the
        # global default.
        config = get_config()
        with (
            patch.object(config.duo_chat, "model_request_timeout", 600.0),
            patch(
                "ai_gateway.models.litellm.LiteLlmChatModel.specifications",
                new_callable=PropertyMock,
                return_value={"timeout": 120.0},
            ),
        ):
            assert lite_llm_chat_model._request_timeout() == 120.0

    @pytest.mark.asyncio
    async def test_generate_forwards_configured_timeout(
        self, lite_llm_chat_model, mock_litellm_acompletion
    ):
        # The resolved timeout must be forwarded to litellm.acompletion.
        messages = [Message(content="Test message", role=Role.USER)]
        config = get_config()

        with patch.object(config.duo_chat, "model_request_timeout", 600.0):
            output = await lite_llm_chat_model.generate(messages)

        assert isinstance(output, TextGenModelOutput)

        _args, call_kwargs = mock_litellm_acompletion.call_args
        assert call_kwargs["timeout"] == 600.0

    @pytest.mark.asyncio
    async def test_generate_stream_forwards_configured_timeout(
        self, lite_llm_chat_model
    ):
        # The resolved timeout must be forwarded to litellm.acompletion on the
        # streaming path, not just the non-streaming path.
        streamed_response = AsyncMock()
        streamed_response.__aiter__.return_value = iter(
            [
                AsyncMock(
                    choices=[AsyncMock(delta=AsyncMock(content="Streamed content"))]
                )
            ]
        )

        config = get_config()
        with (
            patch("ai_gateway.models.litellm.acompletion") as mock_acompletion,
            patch(
                "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
            ) as mock_watch,
            patch.object(config.duo_chat, "model_request_timeout", 600.0),
        ):
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher
            mock_acompletion.return_value = streamed_response

            messages = [Message(content="Test message", role=Role.USER)]
            response = await lite_llm_chat_model.generate(
                messages=messages,
                stream=True,
            )

            content = []
            async for chunk in cast(AsyncIterator[TextGenModelChunk], response):
                content.append(chunk.text)

        _args, call_kwargs = mock_acompletion.call_args
        assert call_kwargs["timeout"] == 600.0, (
            "Streaming path must forward the configured timeout, not a hard-coded 30.0"
        )

    @pytest.mark.asyncio
    async def test_override_stream(
        self, endpoint, api_key, identifier, mock_litellm_acompletion
    ):
        chat_model = LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint=endpoint,
            api_key=api_key,
            identifier=identifier,
            custom_models_enabled=True,
            disable_streaming=True,
        )

        expected_messages = [{"role": "user", "content": "Test message"}]

        messages = [Message(content="Test message", role=Role.USER)]
        output = await chat_model.generate(
            messages=messages,
            stream=True,
        )

        mock_litellm_acompletion.assert_called_with(
            messages=expected_messages,
            stream=False,
            temperature=0.2,
            top_p=0.95,
            max_tokens=2048,
            timeout=300.0,
            stop=["</new_code>"],
            api_base="http://127.0.0.1:1111/v1",
            api_key="specified-api-key",
            model="some-cool-model",
            custom_llm_provider="provider",
        )

        assert isinstance(output, TextGenModelOutput)
        assert output.text == "Test response"

    @pytest.mark.asyncio
    async def test_generate_stream(self, lite_llm_chat_model):
        expected_messages = [{"role": "user", "content": "Test message"}]

        streamed_response = AsyncMock()
        streamed_response.__aiter__.return_value = iter(
            [
                AsyncMock(
                    choices=[AsyncMock(delta=AsyncMock(content="Streamed content"))]
                )
            ]
        )

        with (
            patch("ai_gateway.models.litellm.acompletion") as mock_acompletion,
            patch(
                "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
            ) as mock_watch,
        ):
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            mock_acompletion.return_value = streamed_response

            messages = [Message(content="Test message", role=Role.USER)]
            response = await lite_llm_chat_model.generate(
                messages=messages,
                stream=True,
                temperature=0.3,
                top_p=0.9,
                max_output_tokens=1024,
            )

            content = []
            async for chunk in cast(AsyncIterator[TextGenModelChunk], response):
                content.append(chunk.text)
            assert content == ["Streamed content"]

            mock_acompletion.assert_called_with(
                messages=expected_messages,
                stream=True,
                temperature=0.3,
                top_p=0.9,
                max_tokens=1024,
                timeout=300.0,
                stop=["</new_code>"],
                api_base="http://127.0.0.1:1111/v1",
                api_key="specified-api-key",
                model="some-cool-model",
                custom_llm_provider="provider",
            )

            mock_watch.assert_called_once_with(stream=True)
            watcher.finish.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_stream_instrumented(self, lite_llm_chat_model):
        async def mock_stream(*_args, **_kwargs):
            completions = [
                AsyncMock(
                    choices=[AsyncMock(delta=AsyncMock(content="Streamed content"))]
                ),
                "break here",
            ]
            for item in completions:
                if item == "break here":
                    raise ValueError("broken")
                yield item

        with (
            patch("ai_gateway.models.litellm.acompletion") as mock_acompletion,
            patch(
                "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
            ) as mock_watch,
        ):
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            mock_acompletion.side_effect = AsyncMock(side_effect=mock_stream)

            messages = [Message(content="Test message", role=Role.USER)]
            response = await lite_llm_chat_model.generate(
                messages=messages, stream=True
            )

            watcher.finish.assert_not_called()

            with pytest.raises(ValueError):
                _ = [item async for item in response]

            mock_watch.assert_called_once_with(stream=True)
            watcher.register_error.assert_called_once()
            watcher.finish.assert_called_once()


class TestLiteLlmTextGenModel:
    @pytest.fixture(name="endpoint")
    def endpoint_fixture(self):
        return "http://127.0.0.1:4000"

    @pytest.fixture(name="api_key")
    def api_key_fixture(self):
        return "specified-api-key"

    @pytest.fixture(name="provider_keys")
    def provider_keys_fixture(self):
        return {
            "mistral_api_key": "codestral-api-key",
            "fireworks_provider_api_key": "fireworks-api-key",
        }

    @pytest.fixture(name="lite_llm_text_model")
    def lite_llm_text_model_fixture(self, endpoint, api_key):
        return LiteLlmTextGenModel.from_model_name(
            name="codegemma",
            endpoint=endpoint,
            api_key=api_key,
            custom_models_enabled=True,
        )

    @pytest.mark.parametrize(
        ("model_name", "expected_limit"),
        [
            (KindLiteLlmModel.CODEGEMMA, 8_192),
            (KindLiteLlmModel.CODELLAMA, 16_384),
            (KindLiteLlmModel.CODESTRAL, 32_768),
        ],
    )
    def test_max_model_len(self, model_name: str, expected_limit: int):
        model = LiteLlmTextGenModel.from_model_name(name=model_name)
        assert model.input_token_limit == expected_limit

    def test_specifications_returns_empty_when_provider_is_none(self):
        model = LiteLlmTextGenModel(
            using_cache=True,
            model_name=KindLiteLlmModel.CODEGEMMA,
            provider=None,
            metadata=ModelMetadata(name="codegemma", engine="litellm"),
        )

        assert model.specifications == {}

    def test_input_token_limit_defaults_for_non_litellm_model(self):
        """Models outside KindLiteLlmModel (such as Vertex) fall back to the default token limit."""
        model = LiteLlmTextGenModel(
            using_cache=False,
            model_name=KindVertexTextModel.CODESTRAL_2501,
            provider=KindModelProvider.VERTEX_AI,
        )

        assert model.input_token_limit == DEFAULT_TOKEN_LIMIT

    @staticmethod
    def _build_fireworks_text_model(fireworks_client, using_cache=False):
        with patch(
            "ai_gateway.models.litellm._get_fireworks_config",
            return_value=("https://fireworks.endpoint", "some-identifier"),
        ):
            return LiteLlmTextGenModel.from_model_name(
                name="codestral-2501",
                provider=KindModelProvider.FIREWORKS,
                provider_keys={"fireworks_provider_api_key": "k"},
                async_fireworks_client=fireworks_client,
                using_cache=using_cache,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "logprobs",
        [None, Mock(token_logprobs=None), Mock(token_logprobs=[])],
        ids=["no_logprobs", "none", "empty"],
    )
    async def test_generate_fireworks_without_logprobs_uses_default_score(
        self, mock_litellm_acompletion, logprobs
    ):
        """Fireworks completions without token logprobs must keep the default high score."""
        mock_litellm_acompletion.return_value.choices[0].logprobs = logprobs
        model = self._build_fireworks_text_model(Mock())

        output = await model.generate(prefix="def hello():")

        assert isinstance(output, TextGenModelOutput)
        assert output.score == 10**5

    @pytest.mark.asyncio
    async def test_generate_fireworks_with_cache_keeps_prompt_caching(
        self, mock_litellm_acompletion
    ):
        """Fireworks text requests with caching enabled must not disable prompt caching."""
        fireworks_client = Mock()
        model = self._build_fireworks_text_model(fireworks_client, using_cache=True)

        await model.generate(prefix="def hello():")

        kwargs = mock_litellm_acompletion.call_args.kwargs
        assert "prompt_cache_max_len" not in kwargs
        assert kwargs["logprobs"] == 1
        assert kwargs["client"] is fireworks_client

    @pytest.mark.parametrize(
        "provider",
        [KindModelProvider.LITELLM, KindModelProvider.VERTEX_AI],
        ids=["litellm", "vertex_ai"],
    )
    def test_from_model_name_raises_when_model_unknown(self, provider):
        """An unknown text model name must fail with a clear error."""
        with pytest.raises(ValueError, match="no model found by the name"):
            LiteLlmTextGenModel.from_model_name(
                name="does-not-exist", provider=provider
            )

    def test_from_model_name_raises_when_provider_is_none(self):
        with pytest.raises(ValueError, match="Provider is required"):
            LiteLlmTextGenModel.from_model_name(name="codegemma", provider=None)

    @pytest.mark.parametrize(
        ("provider", "name", "match"),
        [
            (
                KindModelProvider.MISTRALAI,
                "codestral",
                "provider_keys is required for MistralAI provider",
            ),
            (
                KindModelProvider.FIREWORKS,
                "codestral-2501",
                "provider_keys is required for Fireworks provider",
            ),
        ],
    )
    def test_from_model_name_raises_when_provider_keys_missing(
        self, provider, name, match
    ):
        with pytest.raises(ValueError, match=match):
            LiteLlmTextGenModel.from_model_name(name=name, provider=provider)

    @pytest.mark.asyncio
    async def test_generate_raises_when_fim_format_missing(
        self, lite_llm_text_model, mock_litellm_acompletion
    ):
        with (
            patch(
                "ai_gateway.models.litellm.LiteLlmTextGenModel.specifications",
                new_callable=PropertyMock,
                return_value={"completion_type": ModelCompletionType.FIM},
            ),
            pytest.raises(
                ValueError, match="fim_format is missing from specifications"
            ),
        ):
            await lite_llm_text_model.generate(prefix="def hello():")

    def test_request_timeout_uses_global_config(self, lite_llm_text_model):
        # A global AIGW_DUO_CHAT__MODEL_REQUEST_TIMEOUT applies to every text-gen
        # model that has no per-model override.
        config = get_config()
        with patch.object(config.duo_chat, "model_request_timeout", 600.0):
            assert lite_llm_text_model._request_timeout() == 600.0

    def test_request_timeout_prefers_per_model_override(self, lite_llm_text_model):
        # A per-model MODEL_SPECIFICATIONS timeout takes precedence over the
        # global default.
        config = get_config()
        with (
            patch.object(config.duo_chat, "model_request_timeout", 600.0),
            patch(
                "ai_gateway.models.litellm.LiteLlmTextGenModel.specifications",
                new_callable=PropertyMock,
                return_value={"timeout": 120.0},
            ),
        ):
            assert lite_llm_text_model._request_timeout() == 120.0

    @pytest.mark.asyncio
    async def test_generate_forwards_configured_timeout(
        self, lite_llm_text_model, mock_litellm_acompletion
    ):
        # The resolved timeout must be forwarded to litellm.acompletion.
        config = get_config()

        with patch.object(config.duo_chat, "model_request_timeout", 600.0):
            output = await lite_llm_text_model.generate(prefix="def hello():")

        assert isinstance(output, TextGenModelOutput)

        _args, call_kwargs = mock_litellm_acompletion.call_args
        assert call_kwargs["timeout"] == 600.0

    @pytest.mark.parametrize(
        (
            "model_name",
            "api_key",
            "identifier",
            "provider",
            "custom_models_enabled",
            "provider_keys",
            "expected_name",
            "expected_api_key",
            "expected_engine",
            "expected_endpoint",
            "expected_identifier",
        ),
        [
            (
                "codegemma",
                "a-key",
                "provider/some-cool-model",
                KindModelProvider.LITELLM,
                True,
                {},
                "text-completion-custom_openai/codegemma",
                "a-key",
                "litellm",
                "http://127.0.0.1:4000",
                "provider/some-cool-model",
            ),
            (
                "codegemma",
                None,
                None,
                KindModelProvider.LITELLM,
                True,
                {},
                "text-completion-custom_openai/codegemma",
                "stubbed-api-key",
                "litellm",
                "http://127.0.0.1:4000",
                None,
            ),
            (
                "codestral",
                None,
                None,
                KindModelProvider.MISTRALAI,
                True,
                {},
                "text-completion-codestral/codestral",
                "stubbed-api-key",
                "codestral",
                "http://127.0.0.1:4000",
                None,
            ),
            (
                "codestral",
                "",
                None,
                KindModelProvider.MISTRALAI,
                True,
                {"mistral_api_key": "stubbed-api-key"},
                "text-completion-codestral/codestral",
                "stubbed-api-key",
                "codestral",
                "http://127.0.0.1:4000",
                None,
            ),
            (
                "qwen2p5-coder-7b",
                "",
                None,
                KindModelProvider.FIREWORKS,
                True,
                {"fireworks_provider_api_key": "stubbed-api-key"},
                "text-completion-fireworks_ai/qwen2p5-coder-7b",
                "stubbed-api-key",
                "fireworks_ai",
                "https://fireworks.endpoint",
                "text-completion-openai/provider/some-cool-model#deployment_id",
            ),
            (
                "codestral-2501",
                "",
                None,
                KindModelProvider.FIREWORKS,
                True,
                {"fireworks_provider_api_key": "stubbed-api-key"},
                "text-completion-fireworks_ai/codestral-2501",
                "stubbed-api-key",
                "fireworks_ai",
                "https://fireworks.endpoint",
                "text-completion-openai/provider/some-cool-model#deployment_id",
            ),
        ],
    )
    def test_from_model_name(
        self,
        model_name: str,
        api_key: Optional[str],
        identifier: Optional[str],
        provider: KindModelProvider,
        custom_models_enabled: bool,
        provider_keys: dict,
        expected_name: str,
        expected_api_key: str,
        expected_engine: str,
        expected_endpoint: str,
        expected_identifier: str,
        endpoint,
    ):
        with patch(
            "ai_gateway.models.litellm._get_fireworks_config",
            return_value=(
                "https://fireworks.endpoint",
                "provider/some-cool-model#deployment_id",
            ),
        ):
            model = LiteLlmTextGenModel.from_model_name(
                name=model_name,
                api_key=api_key,
                endpoint=endpoint,
                custom_models_enabled=custom_models_enabled,
                provider=provider,
                identifier=identifier,
                provider_keys=provider_keys,
            )

        assert model.metadata.name == expected_name
        assert model.metadata.endpoint == expected_endpoint
        assert model.metadata.api_key == expected_api_key
        assert model.metadata.engine == expected_engine
        assert model.metadata.identifier == expected_identifier

        model = LiteLlmTextGenModel.from_model_name(name=model_name, api_key=None)

        assert model.metadata.endpoint is None

        if provider == KindModelProvider.LITELLM:
            with pytest.raises(
                ValueError, match="specifying custom models endpoint is disabled"
            ):
                LiteLlmTextGenModel.from_model_name(name=model_name, endpoint=endpoint)

            with pytest.raises(
                ValueError, match="specifying custom models endpoint is disabled"
            ):
                LiteLlmTextGenModel.from_model_name(name=model_name, api_key="api-key")

        if provider == KindModelProvider.VERTEX_AI:
            with pytest.raises(ValueError) as exc:
                LiteLlmTextGenModel.from_model_name(name=model_name, endpoint=endpoint)
            assert (
                str(exc.value)
                == "specifying api endpoint or key for vertex-ai provider is disabled"
            )

            with pytest.raises(ValueError) as exc:
                LiteLlmTextGenModel.from_model_name(name=model_name, api_key="api-key")
            assert (
                str(exc.value)
                == "specifying api endpoint or key for vertex-ai provider is disabled"
            )

        if provider == KindModelProvider.FIREWORKS:
            with pytest.raises(ValueError) as exc:
                LiteLlmTextGenModel.from_model_name(
                    provider=provider,
                    name=model_name,
                    provider_keys={},
                )
            assert str(exc.value) == "Fireworks API key is missing from configuration."

            with pytest.raises(ValueError) as exc:
                LiteLlmTextGenModel.from_model_name(
                    provider=provider,
                    name="nonexistent-model",
                    provider_keys={"fireworks_provider_api_key": "stubbed-api-key"},
                )
            assert (
                str(exc.value)
                == "Fireworks model configuration is missing for model nonexistent-model."
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name",
            "provider",
            "custom_models_enabled",
            "model_completion_args",
            "using_cache",
            "prefix",
            "suffix",
            "expect_async_client",
            "expected_score",
            "max_output_tokens",
            "expect_max_output_tokens_used",
        ),
        [
            (
                "codegemma",
                KindModelProvider.LITELLM,
                True,
                {
                    "model": "text-completion-custom_openai/codegemma",
                    "stop": [
                        "<|fim_prefix|>",
                        "<|fim_suffix|>",
                        "<|fim_middle|>",
                        "<|file_separator|>",
                    ],
                },
                True,
                "def hello_world():",
                "def goodbye_world():",
                False,
                10**5,
                999,
                True,
            ),
            (
                "codestral",
                KindModelProvider.MISTRALAI,
                True,
                {
                    "model": "text-completion-codestral/codestral",
                    "stop": [],
                    "api_key": "codestral-api-key",
                },
                True,
                "def hello_world():",
                "def goodbye_world():",
                False,
                10**5,
                999,
                True,
            ),
            (
                "codestral-2501",
                KindModelProvider.FIREWORKS,
                True,
                {
                    "model": "provider/some-codestral-model#deployment_id",
                    "stop": ["\n\n", "\n+++++", "[PREFIX]", "</s>[SUFFIX]", "[MIDDLE]"],
                    "api_key": "fireworks-api-key",
                    "messages": [
                        {
                            "content": "</s>[SUFFIX][PREFIX]def hello_world():[MIDDLE]",
                            "role": Role.USER,
                        }
                    ],
                    "timeout": 60,
                    "api_base": "https://fireworks.codestral.endpoint",
                    "custom_llm_provider": "text-completion-openai",
                    "extra_headers": {"x-session-affinity": "test"},
                    "prompt_cache_max_len": 0,
                    "logprobs": 1,
                },
                False,
                "def hello_world():",
                None,
                False,
                999.0,
                1000,
                False,
            ),
        ],
    )
    async def test_generate(
        self,
        model_name,
        provider,
        custom_models_enabled,
        model_completion_args,
        endpoint,
        api_key,
        provider_keys,
        using_cache,
        expect_async_client,
        mock_litellm_acompletion: Mock,
        prefix,
        suffix,
        expected_score,
        max_output_tokens,
        expect_max_output_tokens_used,
    ):
        async_fireworks_client = Mock() if expect_async_client else None

        fireworks_configs = {
            "qwen2p5-coder-7b": (
                "https://fireworks.endpoint",
                "provider/some-cool-model#deployment_id",
            ),
            "codestral-2501": (
                "https://fireworks.codestral.endpoint",
                "provider/some-codestral-model#deployment_id",
            ),
        }

        with patch(
            "ai_gateway.models.litellm._get_fireworks_config",
            side_effect=lambda name, _url="": fireworks_configs.get(
                name,
                (
                    "https://fireworks.endpoint",
                    "provider/some-cool-model#deployment_id",
                ),
            ),
        ):
            litellm_model = LiteLlmTextGenModel.from_model_name(
                name=model_name,
                provider=provider,
                endpoint=endpoint,
                api_key=api_key,
                custom_models_enabled=custom_models_enabled,
                provider_keys=provider_keys,
                async_fireworks_client=async_fireworks_client,
                using_cache=using_cache,
            )

        output = await litellm_model.generate(
            prefix=prefix,
            suffix=suffix,
            snowplow_event_context=MagicMock(
                spec=SnowplowEventContext, gitlab_global_user_id="test"
            ),
            max_output_tokens=max_output_tokens,
        )

        expected_completion_args = {
            "max_tokens": max_output_tokens,
            "temperature": 0.95,
            "top_p": 0.95,
            "stream": False,
            "timeout": 300.0,
            "api_key": api_key,
            "api_base": endpoint,
            "messages": [{"content": prefix, "role": Role.USER}],
        }
        expected_completion_args.update(model_completion_args)

        if provider == KindModelProvider.FIREWORKS:
            expected_completion_args["client"] = (
                async_fireworks_client if expect_async_client else None
            )

        mock_litellm_acompletion.assert_called_with(**expected_completion_args)

        assert isinstance(output, TextGenModelOutput)
        assert output.text == "Test response"
        assert output.score == expected_score
        if output.metadata:
            assert output.metadata.output_tokens == 999
            assert (
                output.metadata.max_output_tokens_used == expect_max_output_tokens_used
            )

    @pytest.mark.asyncio
    async def test_override_stream(self, endpoint, api_key, mock_litellm_acompletion):
        generation_model = LiteLlmTextGenModel.from_model_name(
            name="mistral",
            endpoint=endpoint,
            api_key=api_key,
            custom_models_enabled=True,
            disable_streaming=True,
        )

        output = await generation_model.generate(
            prefix="def hello_world():",
            suffix=None,
            stream=True,
        )

        mock_litellm_acompletion.assert_called_with(
            messages=[{"content": "def hello_world():", "role": Role.USER}],
            max_tokens=16,
            temperature=0.95,
            top_p=0.95,
            stream=False,
            timeout=300.0,
            stop=["</new_code>"],
            api_base="http://127.0.0.1:4000",
            api_key="specified-api-key",
            model="text-completion-custom_openai/mistral",
        )

        assert isinstance(output, TextGenModelOutput)
        assert output.text == "Test response"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name",
            "provider",
            "custom_models_enabled",
        ),
        [
            (
                "codegemma",
                KindModelProvider.LITELLM,
                True,
            ),
            (
                "codestral",
                KindModelProvider.MISTRALAI,
                True,
            ),
        ],
    )
    async def test_generate_internal_server_error(
        self,
        model_name,
        provider,
        custom_models_enabled,
        endpoint,
        api_key,
        provider_keys,
        mock_litellm_acompletion: Mock,
    ):
        litellm_model = LiteLlmTextGenModel.from_model_name(
            name=model_name,
            provider=provider,
            endpoint=endpoint,
            api_key=api_key,
            custom_models_enabled=custom_models_enabled,
            provider_keys=provider_keys,
        )

        mock_litellm_acompletion.side_effect = InternalServerError(
            message="Test internal server error",
            llm_provider=provider,
            model=model_name,
        )

        with pytest.raises(LiteLlmInternalServerError) as ex:
            await litellm_model.generate(
                prefix="def hello_world():",
            )

        expected_error_message = (
            "litellm.InternalServerError: Test internal server error"
        )

        assert str(ex.value) == expected_error_message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name",
            "provider",
            "custom_models_enabled",
        ),
        [
            (
                "codegemma",
                KindModelProvider.LITELLM,
                True,
            ),
            (
                "codestral",
                KindModelProvider.MISTRALAI,
                True,
            ),
        ],
    )
    async def test_generate_api_connection_error(
        self,
        model_name,
        provider,
        custom_models_enabled,
        endpoint,
        api_key,
        provider_keys,
        mock_litellm_acompletion: Mock,
    ):
        litellm_model = LiteLlmTextGenModel.from_model_name(
            name=model_name,
            provider=provider,
            endpoint=endpoint,
            api_key=api_key,
            custom_models_enabled=custom_models_enabled,
            provider_keys=provider_keys,
        )

        mock_litellm_acompletion.side_effect = APIConnectionError(
            message="Test API connection error", llm_provider=provider, model=model_name
        )

        with pytest.raises(LiteLlmAPIConnectionError) as ex:
            await litellm_model.generate(
                prefix="def hello_world():",
            )

        expected_error_message = "litellm.APIConnectionError: Test API connection error"

        assert str(ex.value) == expected_error_message

    @pytest.mark.asyncio
    async def test_generate_vertex_codestral(
        self,
        mock_litellm_acompletion: Mock,
    ):
        lite_llm_vertex_codestral_model = LiteLlmTextGenModel.from_model_name(
            name=KindVertexTextModel.CODESTRAL_2501,
            provider=KindModelProvider.VERTEX_AI,
            vertex_model_location="us-mock-location",
        )

        output = await lite_llm_vertex_codestral_model.generate(
            prefix="func hello(name){",
            suffix="}",
            temperature=0.7,
            max_output_tokens=128,
        )

        mock_litellm_acompletion.assert_called_with(
            model="vertex_ai/codestral-2501",
            messages=[{"content": "func hello(name){", "role": Role.USER}],
            suffix="}",
            text_completion=True,
            vertex_ai_location="us-central1",
            max_tokens=128,
            temperature=0.7,
            top_p=0.95,
            stream=False,
            timeout=60.0,
            stop=["\n\n", "\n+++++", "[PREFIX]", "</s>[SUFFIX]", "[MIDDLE]"],
        )

        assert isinstance(output, TextGenModelOutput)
        assert output.text == "Test text completion response"

    @pytest.mark.asyncio
    async def test_generate_vertex_codestral_in_europe(
        self,
        mock_litellm_acompletion: Mock,
    ):
        lite_llm_vertex_codestral_model = LiteLlmTextGenModel.from_model_name(
            name=KindVertexTextModel.CODESTRAL_2501,
            provider=KindModelProvider.VERTEX_AI,
            vertex_model_location="europe-mock-location",
        )

        await lite_llm_vertex_codestral_model.generate(
            prefix="func hello(name){",
            suffix="}",
        )

        _args, kwargs = mock_litellm_acompletion.call_args
        assert kwargs["vertex_ai_location"] == "europe-west4"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name",
            "provider",
            "custom_models_enabled",
            "endpoint",
            "api_key",
        ),
        [
            (
                "codegemma",
                KindModelProvider.LITELLM,
                True,
                "http:://codegemma.local",
                "api-key",
            ),
            (
                "codestral",
                KindModelProvider.MISTRALAI,
                True,
                "http://codestral.local",
                None,
            ),
            (
                "codestral-2501",
                KindModelProvider.VERTEX_AI,
                True,
                None,
                None,
            ),
            (
                "deepseekcoder",
                KindModelProvider.LITELLM,
                True,
                None,
                None,
            ),
        ],
    )
    async def test_generate_stream(
        self,
        model_name,
        provider,
        custom_models_enabled,
        endpoint,
        api_key,
        provider_keys,
        mock_litellm_acompletion_streamed: Mock,
    ):
        with patch(
            "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
        ) as mock_watch:
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            litellm_model = LiteLlmTextGenModel.from_model_name(
                name=model_name,
                provider=provider,
                endpoint=endpoint,
                api_key=api_key,
                custom_models_enabled=custom_models_enabled,
                provider_keys=provider_keys,
            )

            response = await litellm_model.generate(
                prefix="Test message",
                stream=True,
            )

            _args, kwargs = mock_litellm_acompletion_streamed.call_args
            assert kwargs["stream"] is True

            content = []
            async for chunk in cast(AsyncIterator[TextGenModelChunk], response):
                content.append(chunk.text)
            assert content == ["Streamed content"]

            mock_watch.assert_called_once_with(stream=True)
            watcher.finish.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_stream_instrumented(self, lite_llm_text_model):
        async def mock_stream(*_args, **_kwargs):
            completions = [
                AsyncMock(
                    choices=[AsyncMock(delta=AsyncMock(content="Streamed content"))]
                ),
                "break here",
            ]
            for item in completions:
                if item == "break here":
                    raise ValueError("broken")
                yield item

        with (
            patch("ai_gateway.models.litellm.acompletion") as mock_acompletion,
            patch(
                "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
            ) as mock_watch,
        ):
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            mock_acompletion.side_effect = AsyncMock(side_effect=mock_stream)

            response = await lite_llm_text_model.generate(
                prefix="Test message", stream=True
            )

            watcher.finish.assert_not_called()

            with pytest.raises(ValueError):
                _ = [item async for item in response]

            mock_watch.assert_called_once_with(stream=True)
            watcher.register_error.assert_called_once()
            watcher.finish.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_stream_instrumented_with_overloaded_error(
        self, lite_llm_text_model
    ):
        """Test that overloaded errors during streaming are properly instrumented."""

        class OverloadedError(Exception):
            """Simulates LiteLLM MidStreamFallbackError with overloaded message."""

        async def mock_stream(*_args, **_kwargs):
            raise OverloadedError(
                "litellm.MidStreamFallbackError: AnthropicError - Overloaded"
            )
            yield  # pylint: disable=unreachable

        with (
            patch("ai_gateway.models.litellm.acompletion") as mock_acompletion,
            patch(
                "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
            ) as mock_watch,
        ):
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            mock_acompletion.side_effect = AsyncMock(side_effect=mock_stream)

            response = await lite_llm_text_model.generate(
                prefix="Test message", stream=True
            )

            with pytest.raises(OverloadedError):
                _ = [item async for item in response]

            mock_watch.assert_called_once_with(stream=True)
            watcher.register_error.assert_called_once()
            call_args = watcher.register_error.call_args
            assert call_args is not None
            passed_exception = call_args[0][0]
            assert isinstance(passed_exception, OverloadedError)
            assert "Overloaded" in str(passed_exception)
            watcher.finish.assert_called_once()


def test_init_litellm_model_metadata_raises_when_provider_is_none():
    with pytest.raises(ValueError, match="Provider is required"):
        _init_litellm_model_metadata(metadata=None, provider=None)


@pytest.mark.parametrize(
    "params",
    [
        ChatLiteLLMParams(model="codestral-2501", identifier="accounts/fw/models/x"),
        CompletionLiteLLMParams(
            model="codestral-2501",
            identifier="accounts/fw/models/x",
            completion_type=CompletionType.TEXT,
        ),
    ],
    ids=["chat", "completion"],
)
def test_get_fireworks_config_returns_base_url_and_identifier(params):
    """The Fireworks config lookup must return the base URL and the identifier of the matching model."""
    with patch("ai_gateway.models.litellm.ModelSelectionConfig") as mock_config:
        mock_config.instance.return_value.get_resolved_llm_definitions.return_value = {
            "other_type": Mock(
                params=Mock(model="codestral-2501", identifier="wrong/type")
            ),
            "other_model": Mock(
                params=ChatLiteLLMParams(model="mistral", identifier="wrong/model")
            ),
            "no_identifier": Mock(params=ChatLiteLLMParams(model="codestral-2501")),
            "x": Mock(params=params),
        }

        assert _get_fireworks_config("codestral-2501", "https://fw.base") == (
            "https://fw.base",
            "accounts/fw/models/x",
        )


def test_init_litellm_model_metadata_without_metadata_uses_defaults():
    """Without metadata, the stubbed API key and the provider engine must be used."""
    metadata = _init_litellm_model_metadata(
        None, KindLiteLlmModel.MISTRAL, KindModelProvider.LITELLM
    )

    assert metadata.name == "custom_openai/mistral"
    assert metadata.api_key == STUBBED_API_KEY
    assert metadata.engine == "litellm"


class TestBedrockGuardrailConfig:
    @pytest.fixture(name="guardrail_config")
    def guardrail_config_fixture(self):
        return ConfigBedrockGuardrail(
            guardrailIdentifier="abc123",
            guardrailVersion="1",
            trace="enabled",
        )

    @staticmethod
    def _expected_guardrail_config():
        return {
            "guardrailIdentifier": "abc123",
            "guardrailVersion": "1",
            "trace": "enabled",
        }

    @pytest.mark.parametrize("provider", sorted(BEDROCK_GUARDRAIL_PROVIDERS))
    @pytest.mark.asyncio
    async def test_chat_model_includes_guardrail_config(
        self, guardrail_config, provider
    ):
        model = LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint=None,
            api_key="key",
            identifier=f"{provider}/some-model",
            custom_models_enabled=True,
            bedrock_guardrail_config=guardrail_config,
        )

        with patch("ai_gateway.models.litellm.acompletion") as mock_acompletion:
            mock_acompletion.return_value = AsyncMock(
                choices=[AsyncMock(message=AsyncMock(content="resp"))],
                usage=AsyncMock(completion_tokens=1),
            )
            await model.generate([Message(content="hi", role=Role.USER)])

            call_kwargs = mock_acompletion.call_args[1]
            assert call_kwargs["guardrailConfig"] == self._expected_guardrail_config()

    @pytest.mark.asyncio
    async def test_chat_model_no_guardrail_when_not_bedrock(self, guardrail_config):
        model = LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint="http://localhost:1111/v1",
            api_key="key",
            identifier="anthropic/some-model",
            custom_models_enabled=True,
            bedrock_guardrail_config=guardrail_config,
        )

        with patch("ai_gateway.models.litellm.acompletion") as mock_acompletion:
            mock_acompletion.return_value = AsyncMock(
                choices=[AsyncMock(message=AsyncMock(content="resp"))],
                usage=AsyncMock(completion_tokens=1),
            )
            await model.generate([Message(content="hi", role=Role.USER)])

            call_kwargs = mock_acompletion.call_args[1]
            assert "guardrailConfig" not in call_kwargs

    @pytest.mark.asyncio
    async def test_chat_model_no_guardrail_when_config_is_none(self):
        model = LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint=None,
            api_key="key",
            identifier="bedrock/some-model",
            custom_models_enabled=True,
        )

        with patch("ai_gateway.models.litellm.acompletion") as mock_acompletion:
            mock_acompletion.return_value = AsyncMock(
                choices=[AsyncMock(message=AsyncMock(content="resp"))],
                usage=AsyncMock(completion_tokens=1),
            )
            await model.generate([Message(content="hi", role=Role.USER)])

            call_kwargs = mock_acompletion.call_args[1]
            assert "guardrailConfig" not in call_kwargs

    @pytest.mark.parametrize("provider", sorted(BEDROCK_GUARDRAIL_PROVIDERS))
    @pytest.mark.asyncio
    async def test_text_model_includes_guardrail_config(
        self, guardrail_config, provider
    ):
        model = LiteLlmTextGenModel.from_model_name(
            name="mistral",
            endpoint=None,
            api_key="key",
            identifier=f"{provider}/some-model",
            custom_models_enabled=True,
            bedrock_guardrail_config=guardrail_config,
        )

        with patch("ai_gateway.models.litellm.acompletion") as mock_acompletion:
            mock_acompletion.return_value = AsyncMock(
                choices=[AsyncMock(message=AsyncMock(content="resp"))],
                usage=AsyncMock(completion_tokens=1),
            )
            await model.generate(prefix="test")

            call_kwargs = mock_acompletion.call_args[1]
            assert call_kwargs["guardrailConfig"] == self._expected_guardrail_config()

    @pytest.mark.asyncio
    async def test_text_model_no_guardrail_when_not_bedrock(self, guardrail_config):
        model = LiteLlmTextGenModel.from_model_name(
            name="mistral",
            endpoint="http://localhost:1111/v1",
            api_key="key",
            identifier="anthropic/some-model",
            custom_models_enabled=True,
            bedrock_guardrail_config=guardrail_config,
        )

        with patch("ai_gateway.models.litellm.acompletion") as mock_acompletion:
            mock_acompletion.return_value = AsyncMock(
                choices=[AsyncMock(message=AsyncMock(content="resp"))],
                usage=AsyncMock(completion_tokens=1),
            )
            await model.generate(prefix="test")

            call_kwargs = mock_acompletion.call_args[1]
            assert "guardrailConfig" not in call_kwargs


class TestUserIdentityHeader:
    @pytest.fixture(name="chat_model")
    def chat_model_fixture(self):
        return LiteLlmChatModel.from_model_name(
            name="mistral",
            endpoint="http://127.0.0.1:1111/v1",
            api_key="specified-api-key",
            identifier="provider/some-cool-model",
            custom_models_enabled=True,
            user_id_header="x-gitlab-user-id",
        )

    @pytest.fixture(name="text_model")
    def text_model_fixture(self):
        return LiteLlmTextGenModel.from_model_name(
            name="codegemma",
            endpoint="http://127.0.0.1:4000",
            api_key="specified-api-key",
            custom_models_enabled=True,
            user_id_header="x-gitlab-user-id",
        )

    @pytest.mark.asyncio
    async def test_chat_model_forwards_user_id(
        self, chat_model, mock_litellm_acompletion, gitlab_user_id_in_context
    ):
        await chat_model.generate([Message(content="hi", role=Role.USER)])

        call_kwargs = mock_litellm_acompletion.call_args[1]
        assert call_kwargs["extra_headers"] == {
            "x-gitlab-user-id": gitlab_user_id_in_context
        }

    @pytest.mark.asyncio
    async def test_text_model_forwards_user_id(
        self, text_model, mock_litellm_acompletion, gitlab_user_id_in_context
    ):
        await text_model.generate(prefix="def hello():", suffix="")

        call_kwargs = mock_litellm_acompletion.call_args[1]
        assert call_kwargs["extra_headers"] == {
            "x-gitlab-user-id": gitlab_user_id_in_context
        }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("gitlab_user_id_in_context")
    async def test_text_model_omits_header_when_not_configured(
        self, mock_litellm_acompletion
    ):
        text_model = LiteLlmTextGenModel.from_model_name(
            name="codegemma",
            endpoint="http://127.0.0.1:4000",
            api_key="specified-api-key",
            custom_models_enabled=True,
        )

        await text_model.generate(prefix="def hello():", suffix="")

        call_kwargs = mock_litellm_acompletion.call_args[1]
        assert "extra_headers" not in call_kwargs
