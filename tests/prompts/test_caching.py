from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompt_values import ChatPromptValue

from ai_gateway.model_selection import PromptParams
from ai_gateway.model_selection.model_selection_config import ChatLiteLLMDefinition
from ai_gateway.model_selection.models import ChatLiteLLMParams, ModelClassProvider
from ai_gateway.prompts.base import Prompt
from ai_gateway.prompts.caching import (
    CACHE_CONTROL_INJECTION_POINTS_KEY,
    REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST,
    CacheControlInjectionPointsConverter,
    caches_conversation_history,
    default_cache_control_injection_points,
    filter_cache_control_injection_points,
    merges_system_messages,
    should_inject_default_cache_control,
)
from lib.prompts.caching import set_prompt_caching_enabled_to_current_request


@pytest.fixture(autouse=True)
def reset_prompt_cache_context():
    """Reset the prompt-caching ContextVar after each test to keep the suite order-independent."""
    yield
    set_prompt_caching_enabled_to_current_request(None)


def _definition(
    family: list[str],
    uses_cache_breakpoints: bool = False,
    base_model: str | None = None,
):
    return ChatLiteLLMDefinition(
        name="Test model",
        gitlab_identifier="test_model",
        max_context_tokens=200000,
        family=family,
        uses_cache_breakpoints=uses_cache_breakpoints,
        base_model=base_model,
        params=ChatLiteLLMParams(model="test-model"),
    )


class TestFilterCacheControlInjectionPoints:
    @pytest.mark.parametrize(
        "model_kwargs,prompt_cache_enabled,expected_cache_control_injection_points",
        [
            (
                {
                    CACHE_CONTROL_INJECTION_POINTS_KEY: [
                        {
                            "location": "message",
                            "index": 0,
                        },
                        {
                            "location": "message",
                            "index": -1,
                            REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST: "true",
                        },
                    ]
                },
                "true",
                [
                    {
                        "location": "message",
                        "index": 0,
                    },
                    {
                        "location": "message",
                        "index": -1,
                    },
                ],
            ),
            (
                {
                    CACHE_CONTROL_INJECTION_POINTS_KEY: [
                        {
                            "location": "message",
                            "index": 0,
                        },
                        {
                            "location": "message",
                            "index": -1,
                            REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST: "true",
                        },
                    ]
                },
                "false",
                [
                    {
                        "location": "message",
                        "index": 0,
                    },
                ],
            ),
            ({"other_key": "other_value"}, "true", None),
        ],
    )
    def test_filter(
        self,
        model_kwargs,
        prompt_cache_enabled,
        expected_cache_control_injection_points,
    ):
        set_prompt_caching_enabled_to_current_request(prompt_cache_enabled)

        filter_cache_control_injection_points(model_kwargs)

        if expected_cache_control_injection_points is None:
            assert len(model_kwargs) > 0
        else:
            assert (
                model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY]
                == expected_cache_control_injection_points
            )

    @pytest.mark.parametrize(
        "model_kwargs,prompt_cache_enabled",
        [
            # Explicit empty list from a prompt YAML (e.g. to disable caching).
            ({CACHE_CONTROL_INJECTION_POINTS_KEY: []}, "true"),
            # All points filtered out because caching is disabled in the request.
            (
                {
                    CACHE_CONTROL_INJECTION_POINTS_KEY: [
                        {
                            "location": "message",
                            "index": -1,
                            REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST: "true",
                        },
                    ]
                },
                "false",
            ),
        ],
    )
    def test_filter_removes_key_when_empty(self, model_kwargs, prompt_cache_enabled):
        """An empty list is a poison value: LiteLLM's AnthropicCacheControlHook
        ignores falsy ``cache_control_injection_points`` (so it never strips the
        key), yet the empty list still passes through to the provider request,
        where Vertex/Bedrock Anthropic reject it. The key must be dropped."""
        set_prompt_caching_enabled_to_current_request(prompt_cache_enabled)

        filter_cache_control_injection_points(model_kwargs)

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    @pytest.mark.parametrize(
        "llm_definition,expected_cache_control_injection_points",
        [
            (
                _definition([], base_model="amazon_ergo_1_0"),
                [{"location": "message", "index": 0}],
            ),
            (
                _definition(["claude"], base_model="claude_sonnet_5_5"),
                [
                    {"location": "message", "index": 0},
                    {"location": "message", "index": -1},
                ],
            ),
        ],
    )
    def test_filter_drops_history_point_for_system_prefix_only_models(
        self, llm_definition, expected_cache_control_injection_points
    ):
        model_kwargs = {
            CACHE_CONTROL_INJECTION_POINTS_KEY: [
                {"location": "message", "index": 0},
                {"location": "message", "index": -1},
            ]
        }

        filter_cache_control_injection_points(model_kwargs, llm_definition)

        assert (
            model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY]
            == expected_cache_control_injection_points
        )


class TestDefaultCacheControlInjectionPoints:
    def test_always_includes_history_cache_breakpoint(self):
        """History is always auto-injected at runtime by prompt_template_to_messages(), so the history cache breakpoint
        is always added unconditionally."""
        result = default_cache_control_injection_points()

        assert result == [
            {"location": "message", "index": 0},
            {
                "location": "message",
                "index": -1,
                REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST: "true",
            },
        ]

    def test_breakpoint_follows_the_end_of_the_shared_system_prefix(self):
        result = default_cache_control_injection_points(system_prefix_index=1)

        assert result[0] == {"location": "message", "index": 1}

    def test_skips_history_breakpoint_when_history_is_not_cached(self):
        result = default_cache_control_injection_points(
            system_prefix_index=1, cache_history=False
        )

        assert result == [{"location": "message", "index": 1}]


class TestDefaultCacheControlAppliedToPrompts:
    """Verify that prompts without explicit cache_control_injection_points in their YAML config automatically get
    caching defaults — the core cost-saving behaviour this feature provides."""

    def test_litellm_single_turn_prompt_gets_system_message_cached(self):
        """LiteLLM single-turn prompt: system message is always cached and the
        history cache breakpoint is always added because history is auto-injected
        at runtime by ``prompt_template_to_messages()``."""
        set_prompt_caching_enabled_to_current_request("true")

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
            {"location": "message", "index": -1},
        ]

    def test_litellm_multi_turn_prompt_caches_history_when_header_enabled(self):
        """LiteLLM multi-turn prompt: both system message and conversation
        history are cached when the request header enables caching."""
        set_prompt_caching_enabled_to_current_request("true")

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
            {"location": "message", "index": -1},
        ]

    def test_litellm_multi_turn_prompt_only_caches_system_when_header_disabled(self):
        """LiteLLM multi-turn prompt: only the system message is cached
        when the request header does not enable caching."""

        set_prompt_caching_enabled_to_current_request("false")

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
        ]

    @pytest.mark.parametrize(
        "provider",
        [
            ModelClassProvider.AMAZON_Q,
            ModelClassProvider.LITE_LLM_COMPLETION,
            ModelClassProvider.OPENAI,
            ModelClassProvider.GOOGLE_GENAI,
        ],
    )
    def test_unsupported_provider_gets_no_defaults(self, provider):
        """Providers not in the allowlist should not get any cache_control_injection_points."""
        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=provider,
        )

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    @pytest.mark.parametrize(
        "provider",
        [
            ModelClassProvider.LITE_LLM,
            ModelClassProvider.ANTHROPIC,
        ],
    )
    def test_supported_provider_without_prompt_template_gets_no_defaults(
        self, provider
    ):
        """Supported providers should work without caching when no prompt_template is provided."""
        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=False,
            model_class_provider=provider,
        )

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    @pytest.mark.parametrize(
        "provider",
        [
            ModelClassProvider.LITE_LLM,
            ModelClassProvider.ANTHROPIC,
        ],
    )
    def test_supported_provider_with_prompt_template_gets_defaults(self, provider):
        """Supported providers should get caching defaults when prompt_template is provided.

        History is always auto-injected at runtime, so both cache breakpoints are always added.
        """
        set_prompt_caching_enabled_to_current_request("true")

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=provider,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
            {"location": "message", "index": -1},
        ]

    def test_explicit_yaml_config_is_not_overridden(self):
        """When a prompt YAML already defines cache_control_injection_points, the defaults must NOT override it."""
        explicit_points = [{"location": "message", "index": 0}]

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(cache_control_injection_points=explicit_points),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        # Should keep the explicit single-point config, NOT add the multi-turn default
        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
        ]

    @pytest.mark.parametrize(
        "provider", [ModelClassProvider.LITE_LLM, ModelClassProvider.ANTHROPIC]
    )
    @pytest.mark.parametrize("prompt_cache_enabled", ["true", "false"])
    def test_explicit_empty_yaml_config_turns_caching_off(
        self, provider, prompt_cache_enabled
    ):
        set_prompt_caching_enabled_to_current_request(prompt_cache_enabled)

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(cache_control_injection_points=[]),
            model_metadata=None,
            has_prompt=True,
            model_class_provider=provider,
        )

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    def test_gemini_on_litellm_vertex_does_not_get_default_cache_control(self):
        """Gemini on Vertex via LiteLLM must NOT receive default cache_control injection points, because LiteLLM would
        translate them into Vertex's cachedContent, which is mutually exclusive with tools/system_instruction."""

        set_prompt_caching_enabled_to_current_request("true")

        model_metadata = Mock()
        model_metadata.to_params.return_value = {
            "model": "vertex_ai/gemini-3.1-pro-preview",
            "custom_llm_provider": "vertex_ai",
        }

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=model_metadata,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    def test_ergo_on_bedrock_caches_only_the_system_prefix(self):
        """Bedrock rejects a cache point after a tool result for Amazon Ergo 1.0, so the history breakpoint is dropped
        even when the request enables prompt caching."""
        set_prompt_caching_enabled_to_current_request("true")

        model_metadata = Mock()
        model_metadata.llm_definition = _definition([], base_model="amazon_ergo_1_0")
        model_metadata.to_params.return_value = {"custom_llm_provider": "bedrock"}

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=model_metadata,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
        ]

    def test_ergo_drops_a_history_point_that_the_prompt_sets(self):
        set_prompt_caching_enabled_to_current_request("true")

        model_metadata = Mock()
        model_metadata.llm_definition = _definition([], base_model="amazon_ergo_1_0")
        model_metadata.to_params.return_value = {"custom_llm_provider": "bedrock"}

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(
                cache_control_injection_points=[
                    {"location": "message", "index": 0},
                    {"location": "message", "index": -1},
                ]
            ),
            model_metadata=model_metadata,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
        ]

    def test_ergo_keeps_a_prompt_that_disables_caching(self):
        """A prompt's own `cache_control_injection_points: []` still wins on Ergo, as on every other model."""
        model_metadata = Mock()
        model_metadata.llm_definition = _definition([], base_model="amazon_ergo_1_0")
        model_metadata.to_params.return_value = {"custom_llm_provider": "bedrock"}

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(cache_control_injection_points=[]),
            model_metadata=model_metadata,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs

    def test_claude_on_litellm_vertex_still_gets_default_cache_control(self):
        """Anthropic models served via Vertex through LiteLLM keep their native Anthropic cache semantics, so defaults
        must still be injected."""
        set_prompt_caching_enabled_to_current_request("true")

        model_metadata = Mock()
        model_metadata.to_params.return_value = {
            "model": "vertex_ai/claude-sonnet-4",
            "custom_llm_provider": "vertex_ai",
        }

        model_kwargs = Prompt._build_model_kwargs(
            params=PromptParams(timeout=60),
            model_metadata=model_metadata,
            has_prompt=True,
            model_class_provider=ModelClassProvider.LITE_LLM,
        )

        assert model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] == [
            {"location": "message", "index": 0},
            {"location": "message", "index": -1},
        ]


class TestCacheControlInjectionPointsConverter:
    @pytest.fixture(name="model_class_provider")
    def model_class_provider_fixture(self):
        return ModelClassProvider.ANTHROPIC

    @pytest.fixture(name="cache_control_injection_points")
    def cache_control_injection_points_fixture(self):
        return [{"location": "message", "index": 0}]

    @pytest.fixture(name="converter")
    def converter_fixture(self, model_class_provider, cache_control_injection_points):
        return CacheControlInjectionPointsConverter().bind(
            model_class_provider=model_class_provider,
            cache_control_injection_points=cache_control_injection_points,
        )

    @pytest.mark.parametrize(
        "messages",
        [
            [SystemMessage(content="Hi, I'm Duo"), HumanMessage(content="What's up?")],
            [
                SystemMessage(content=["hi", "there"]),
                HumanMessage(content="What's up?"),
            ],
            [
                SystemMessage(
                    content=[
                        {"text": "hi", "type": "text"},
                        {"text": "there", "type": "text"},
                    ]
                ),
                HumanMessage(content="What's up?"),
            ],
        ],
    )
    def test_invoke(self, messages, converter: CacheControlInjectionPointsConverter):
        prompt_value = ChatPromptValue(messages=messages)
        original_value = prompt_value.model_copy(deep=True)

        response = converter.invoke(prompt_value)

        first_message = response.to_messages()[0]

        assert isinstance(first_message.content, list)
        assert isinstance(first_message.content[-1], dict)
        assert first_message.content[-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }

        assert original_value.to_messages() == prompt_value.to_messages(), (
            "Original list has been modified"
        )

    @pytest.mark.parametrize(
        "cache_control_injection_points",
        [[{"location": "message", "index": 0}, {"location": "message", "index": -1}]],
    )
    def test_invoke_with_empty_list_content(
        self, converter: CacheControlInjectionPointsConverter
    ):
        prompt_value = ChatPromptValue(
            messages=[
                SystemMessage(content="Hi, I'm Duo"),
                HumanMessage(content="What's up?"),
                AIMessage(content=[]),
            ]
        )

        response = converter.invoke(prompt_value)

        messages = response.to_messages()
        first_message = messages[0]
        assert isinstance(first_message.content, list)
        assert isinstance(first_message.content[-1], dict)
        assert first_message.content[-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }
        assert messages[-1].content == []

    @pytest.mark.parametrize(
        "model_class_provider",
        [
            ModelClassProvider.AMAZON_Q,
            ModelClassProvider.LITE_LLM_COMPLETION,
            ModelClassProvider.OPENAI,
            ModelClassProvider.GOOGLE_GENAI,
        ],
    )
    def test_invoke_with_unsupported_client(
        self, converter: CacheControlInjectionPointsConverter
    ):
        prompt_value = ChatPromptValue(messages=[])

        with pytest.raises(NotImplementedError) as ex:
            converter.invoke(prompt_value)
            assert (
                str(ex)
                == "cache_control_injection_points is specified but conversion method is not defined"
            )


class TestShouldInjectDefaultCacheControl:
    """Unit tests for `should_inject_default_cache_control`.

    The function decides whether default cache_control_injection_points should
    be injected based on (a) the model provider class and (b) for LiteLLM, the
    concrete model/route, since Gemini on Vertex AI cannot be used together
    with `cachedContent` + tools/system_instruction.
    """

    @pytest.mark.parametrize(
        "model_class_provider,model_kwargs,expected",
        [
            # Anthropic always gets defaults, regardless of model_kwargs.
            (ModelClassProvider.ANTHROPIC, {}, True),
            (ModelClassProvider.ANTHROPIC, {"model": "anything"}, True),
            # LiteLLM with no model info -> safe default, inject.
            (ModelClassProvider.LITE_LLM, {}, True),
            # LiteLLM + Claude-on-Vertex must keep native Anthropic caching.
            (
                ModelClassProvider.LITE_LLM,
                {
                    "custom_llm_provider": "vertex_ai",
                    "model": "vertex_ai/claude-sonnet-4",
                },
                True,
            ),
            # Gemini on Vertex via the model prefix.
            (
                ModelClassProvider.LITE_LLM,
                {"model": "vertex_ai/gemini-3.1-pro-preview"},
                False,
            ),
            # Gemini on Google AI Studio via the model prefix.
            (
                ModelClassProvider.LITE_LLM,
                {"model": "gemini/gemini-2.0-flash"},
                False,
            ),
            # Gemini detected via custom_llm_provider + bare model id.
            (
                ModelClassProvider.LITE_LLM,
                {
                    "custom_llm_provider": "vertex_ai",
                    "model": "gemini-3.1-pro-preview",
                },
                False,
            ),
            (
                ModelClassProvider.LITE_LLM,
                {"custom_llm_provider": "gemini", "model": "gemini-2.0-flash"},
                False,
            ),
            # Case-insensitivity guard.
            (
                ModelClassProvider.LITE_LLM,
                {
                    "custom_llm_provider": "VERTEX_AI",
                    "model": "GEMINI-3.1-PRO",
                },
                False,
            ),
            # Non-Gemini model on a Google route still gets defaults.
            (
                ModelClassProvider.LITE_LLM,
                {"custom_llm_provider": "vertex_ai", "model": "llama-3"},
                True,
            ),
            # All other providers never get defaults.
            (ModelClassProvider.OPENAI, {}, False),
            (ModelClassProvider.AMAZON_Q, {}, False),
            (ModelClassProvider.GOOGLE_GENAI, {}, False),
            (ModelClassProvider.LITE_LLM_COMPLETION, {}, False),
            (None, {}, False),
        ],
    )
    def test_should_inject_default_cache_control(
        self, model_class_provider, model_kwargs, expected
    ):
        assert (
            should_inject_default_cache_control(model_class_provider, model_kwargs)
            is expected
        )


class TestCachesConversationHistory:
    @pytest.mark.parametrize(
        ("llm_definition", "expected"),
        [
            (_definition([], base_model="amazon_ergo_1_0"), False),
            (_definition(["claude"], base_model="claude_sonnet_5_5"), True),
            (_definition([]), True),
            (None, True),
        ],
    )
    def test_caches_conversation_history(self, llm_definition, expected):
        assert caches_conversation_history(llm_definition) is expected


class TestMergesSystemMessages:
    @pytest.mark.parametrize(
        ("model_class_provider", "llm_definition", "expected"),
        [
            # Claude caches up to a breakpoint on a message, so the security block keeps its own message.
            (ModelClassProvider.ANTHROPIC, None, False),
            (
                ModelClassProvider.LITE_LLM,
                _definition(["claude"], uses_cache_breakpoints=True),
                False,
            ),
            # The flag decides, not the family: an untagged entry such as self-hosted `claude_3` keeps them separate.
            (
                ModelClassProvider.LITE_LLM,
                _definition([], uses_cache_breakpoints=True),
                False,
            ),
            (ModelClassProvider.LITE_LLM, _definition(["claude"]), True),
            # Every other chat model gets one system message.
            (ModelClassProvider.LITE_LLM, _definition(["mistral"]), True),
            (ModelClassProvider.LITE_LLM, _definition(["qwen"]), True),
            (ModelClassProvider.LITE_LLM, None, True),
            (ModelClassProvider.OPENAI, None, True),
            # Prompts without chat messages have nothing to merge.
            (ModelClassProvider.LITE_LLM_COMPLETION, _definition(["mistral"]), False),
            (ModelClassProvider.LITE_LLM_EMBEDDING, None, False),
        ],
    )
    def test_merges_system_messages(
        self, model_class_provider, llm_definition, expected
    ):
        assert merges_system_messages(model_class_provider, llm_definition) is expected
