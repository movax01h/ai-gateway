import json
import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

import httpx
import litellm
import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import tool
from litellm.types.utils import Delta, PromptTokensDetailsWrapper
from structlog.testing import capture_logs

from ai_gateway.config import ConfigBedrockGuardrail
from ai_gateway.models.guardrails import BEDROCK_GUARDRAIL_PROVIDERS
from ai_gateway.models.v2._model_compat import PREVIOUS_ASSISTANT_CONTEXT_PREFIX
from ai_gateway.models.v2.chat_litellm import (
    _TEMPERATURE_REJECTING_MODELS,
    _WEB_SEARCH_UNAVAILABLE_NOTE,
    ChatLiteLLM,
    _drop_server_tool_blocks,
    _drop_temperature_for_claude_reasoning_effort,
    _drop_unsupported_web_search,
    _force_gpt_5_max_completion_tokens,
    _litellm_maps_reasoning_effort,
    _litellm_maps_web_search,
    _remember_temperature_rejecting_model,
    _remove_deprecated_temperature_parameters,
    _rewrite_trailing_assistant_prefill,
    _send_converse_reasoning_block,
    litellm_supports_native_web_search,
)
from ai_gateway.vendor.langchain_litellm.litellm import ChatLiteLLM as _LChatLiteLLM
from ai_gateway.vendor.langchain_litellm.litellm import (
    _convert_delta_to_message_chunk,
    _convert_dict_to_message,
    _convert_message_to_dict,
    _create_usage_metadata,
    _get_attr_or_key,
    _ServerToolStream,
    _split_server_tool_calls,
)


def test_importing_module_applies_empty_text_patch():
    """Guards against the litellm_empty_text_patch import being dropped from chat_litellm.py.

    ChatLiteLLM.acompletion_with_retry routes Anthropic-shaped requests through litellm's anthropic_messages_pt, which
    calls _sanitize_empty_text_content. The patch must be applied as a side effect of importing this module, since
    nothing else guarantees it loads.
    """
    from litellm.litellm_core_utils.prompt_templates import factory as prompt_factory

    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "toolu_1", "type": "function"}],
    }

    result = prompt_factory._sanitize_empty_text_content(message)

    assert result["content"] == ""


def test_request_timeout_reaches_litellm_as_timeout_not_force_timeout():
    """Litellm ignores the deprecated `force_timeout` kwarg, so ChatLiteLLM must surface request_timeout as
    `timeout`."""
    chat = ChatLiteLLM(model="claude-sonnet-4-5", request_timeout=42.0)

    for params in (chat._default_params, chat._client_params):
        assert params["timeout"] == 42.0
        assert "force_timeout" not in params


@pytest.mark.parametrize(
    ("kwargs", "expected_temperature"),
    [
        (
            {
                "model": "claude-opus-4-6",
                "temperature": 0.0,
                "reasoning_effort": "high",
            },
            None,
        ),
        ({"model": "claude-opus-4-6", "temperature": 0.0}, 0.0),
        ({"model": "gpt-5-4", "temperature": 0.0, "reasoning_effort": "high"}, 0.0),
    ],
    ids=["claude-with-effort", "claude-without-effort", "not-claude"],
)
def test_drop_temperature_for_claude_reasoning_effort(kwargs, expected_temperature):
    _drop_temperature_for_claude_reasoning_effort(kwargs)

    assert kwargs.get("temperature") == expected_temperature


@pytest.mark.asyncio
async def test_acompletion_with_retry_drops_claude_temperature_with_reasoning_effort():
    chat = ChatLiteLLM(model="claude-opus-4-6", custom_llm_provider="vertex_ai")

    with patch.object(
        _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock(return_value="ok")
    ) as super_call:
        await chat.acompletion_with_retry(
            model="claude-opus-4-6",
            custom_llm_provider="vertex_ai",
            temperature=0.0,
            reasoning_effort="high",
        )

    super_kwargs = super_call.call_args.kwargs
    assert "temperature" not in super_kwargs
    assert super_kwargs["reasoning_effort"] == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acompletion_response_fixture", ["acompletion_stream_response"]
)
@pytest.mark.usefixtures("mock_acompletion_with_retry")
async def test_astream_with_stream_options_and_stop_reason():
    """Test that stream_options is added correctly and finish_reason is extracted from stop_reason."""
    message = HumanMessage(content="Hello")

    chat = ChatLiteLLM(model="gpt-3.5-turbo")

    result = []
    async for item in chat._astream(messages=[message]):
        result.append(item)

    # Verify we got chunks
    assert len(result) == 3

    # Verify the last chunk has finish_reason in response_metadata
    last_chunk = result[-1]
    assert isinstance(last_chunk, ChatGenerationChunk)
    assert isinstance(last_chunk.message, AIMessageChunk)
    assert last_chunk.message.response_metadata.get("finish_reason") == "stop"


@pytest.mark.asyncio
async def test_fireworks_logprobs_in_streaming():
    """Test that Fireworks logprobs parameter is correctly set for streaming mode."""

    message = HumanMessage(content="def hello():")

    # Mock Fireworks streaming response with logprobs
    mock_chunks = [
        {
            "choices": [
                {
                    "delta": {"role": "assistant", "content": "    "},
                    "finish_reason": None,
                    "index": 0,
                    "logprobs": {
                        "token_logprobs": [-0.5],
                        "tokens": ["    "],
                    },
                }
            ],
            "usage": {},
        },
        {
            "choices": [
                {
                    "delta": {"content": "print"},
                    "finish_reason": None,
                    "index": 0,
                    "logprobs": {
                        "token_logprobs": [-1.2],
                        "tokens": ["print"],
                    },
                }
            ],
            "usage": {},
        },
        {
            "choices": [
                {
                    "delta": {},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ]

    async def mock_acompletion(*_args, **kwargs):
        # Verify that logprobs=1 was passed for Fireworks
        assert kwargs.get("logprobs") == 1
        for chunk in mock_chunks:
            yield chunk

    with patch(
        "ai_gateway.vendor.langchain_litellm.litellm.ChatLiteLLM.acompletion_with_retry",
        new=AsyncMock(side_effect=mock_acompletion),
    ):
        chat = ChatLiteLLM(model="test-model", custom_llm_provider="fireworks_ai")

        result = []
        async for item in chat._astream(messages=[message]):
            result.append(item)

        # Verify we got chunks
        assert len(result) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acompletion_response_fixture", ["acompletion_non_stream_with_logprobs_response"]
)
@pytest.mark.usefixtures("mock_acompletion_with_retry")
async def test_fireworks_logprobs_in_non_streaming():
    """Test that Fireworks logprobs are correctly extracted and returned as score in non-streaming mode."""

    message = HumanMessage(content="def hello():")

    # Mock Fireworks non-streaming response with logprobs
    chat = ChatLiteLLM(model="test-model", custom_llm_provider="fireworks_ai")

    result = await chat._agenerate(messages=[message])

    # Verify the result has generations
    assert len(result.generations) == 1
    generation = result.generations[0]

    # Verify logprobs are in generation_info
    assert generation.generation_info is not None
    assert "logprobs" in generation.generation_info

    # Verify score was extracted from first token logprob
    assert "score" in generation.generation_info
    assert generation.generation_info["score"] == -0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acompletion_response_fixture", ["acompletion_non_stream_response"]
)
async def test_fireworks_session_affinity_header(mock_acompletion_with_retry):
    """Test that Fireworks session affinity header is correctly set."""

    message = HumanMessage(content="def hello():")

    chat = ChatLiteLLM(model="test-model", custom_llm_provider="fireworks_ai")

    await chat._agenerate(messages=[message], session_id="test-session-123")

    # Verify the call was made with session affinity header
    call_kwargs = mock_acompletion_with_retry.call_args[1]
    assert "extra_headers" in call_kwargs
    assert call_kwargs["extra_headers"]["x-session-affinity"] == "test-session-123"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acompletion_response_fixture", ["acompletion_non_stream_response"]
)
async def test_fireworks_prompt_caching_disabled(mock_acompletion_with_retry):
    """Test that Fireworks prompt caching can be disabled."""

    message = HumanMessage(content="def hello():")

    chat = ChatLiteLLM(model="test-model", custom_llm_provider="fireworks_ai")

    await chat._agenerate(messages=[message], using_cache="false")

    # Verify the call was made with prompt_cache_max_len=0
    call_kwargs = mock_acompletion_with_retry.call_args[1]
    assert call_kwargs["prompt_cache_max_len"] == 0


@pytest.mark.parametrize(
    ("token_usage", "expected_usage_metadata"),
    [
        # No cache fields at all.
        (
            {"prompt_tokens": 1, "completion_tokens": 2},
            UsageMetadata(input_tokens=1, output_tokens=2, total_tokens=3),
        ),
        # Anthropic-style: cache_creation_input_tokens + cache_read_input_tokens.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 4,
            },
            UsageMetadata(
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                input_token_details=InputTokenDetails(cache_creation=3, cache_read=4),
            ),
        ),
        # OpenAI-style — object form (PromptTokensDetailsWrapper): cache_read only.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": PromptTokensDetailsWrapper(cached_tokens=5),
            },
            UsageMetadata(
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                input_token_details=InputTokenDetails(cache_read=5),
            ),
        ),
        # OpenAI-style — object form: both cache_read and cache_write.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": PromptTokensDetailsWrapper(
                    cached_tokens=5, cache_write_tokens=3
                ),
            },
            UsageMetadata(
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                input_token_details=InputTokenDetails(cache_read=5, cache_creation=3),
            ),
        ),
        # OpenAI-style — dict form (streaming path after model_dump()): cache_read only.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
            UsageMetadata(
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                input_token_details=InputTokenDetails(cache_read=5),
            ),
        ),
        # OpenAI-style — dict form: both cache_read and cache_write.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 3},
            },
            UsageMetadata(
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                input_token_details=InputTokenDetails(cache_read=5, cache_creation=3),
            ),
        ),
        # OpenAI-style — object form with cached_tokens=None and cache_write_tokens=None:
        # no input_token_details emitted (treat missing/None as 0).
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": PromptTokensDetailsWrapper(
                    cached_tokens=None, cache_write_tokens=None
                ),
            },
            UsageMetadata(input_tokens=1, output_tokens=2, total_tokens=3),
        ),
        # OpenAI-style — dict form with all-zero values: no input_token_details emitted.
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            },
            UsageMetadata(input_tokens=1, output_tokens=2, total_tokens=3),
        ),
        # Anthropic and Bedrock via LiteLLM: the 5m/1h split sits in
        # prompt_tokens_details.cache_creation_token_details. cache_creation stays the total.
        (
            {
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "cache_creation_input_tokens": 8,
                "cache_read_input_tokens": 5,
                "prompt_tokens_details": {
                    "cached_tokens": 5,
                    "cache_creation_tokens": 8,
                    "cache_creation_token_details": {
                        "ephemeral_5m_input_tokens": 3,
                        "ephemeral_1h_input_tokens": 5,
                    },
                },
            },
            UsageMetadata(
                input_tokens=20,
                output_tokens=2,
                total_tokens=22,
                input_token_details=cast(
                    InputTokenDetails,
                    {
                        "cache_read": 5,
                        "cache_creation": 8,
                        "ephemeral_5m_input_tokens": 3,
                        "ephemeral_1h_input_tokens": 5,
                    },
                ),
            ),
        ),
        # Same, with prompt_tokens_details as the pydantic wrapper (non-streaming) and one TTL only.
        (
            {
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "cache_creation_input_tokens": 8,
                "cache_read_input_tokens": 0,
                "prompt_tokens_details": PromptTokensDetailsWrapper(
                    cached_tokens=0,
                    cache_creation_tokens=8,
                    cache_creation_token_details={
                        "ephemeral_5m_input_tokens": 8,
                        "ephemeral_1h_input_tokens": 0,
                    },
                ),
            },
            UsageMetadata(
                input_tokens=20,
                output_tokens=2,
                total_tokens=22,
                input_token_details=cast(
                    InputTokenDetails,
                    {
                        "cache_read": 0,
                        "cache_creation": 8,
                        "ephemeral_5m_input_tokens": 8,
                    },
                ),
            ),
        ),
    ],
)
def test_create_usage_metadata(token_usage, expected_usage_metadata):
    assert _create_usage_metadata(token_usage) == expected_usage_metadata


@pytest.mark.parametrize(
    ("obj", "key", "expected"),
    [
        # dict form (streaming path after model_dump())
        ({"cached_tokens": 5}, "cached_tokens", 5),
        ({"cached_tokens": 5}, "cache_write_tokens", None),
        ({}, "cached_tokens", None),
        # object form (non-streaming PromptTokensDetailsWrapper)
        (PromptTokensDetailsWrapper(cached_tokens=7), "cached_tokens", 7),
        (PromptTokensDetailsWrapper(cached_tokens=7), "cache_write_tokens", None),
        (
            PromptTokensDetailsWrapper(cached_tokens=7, cache_write_tokens=3),
            "cache_write_tokens",
            3,
        ),
    ],
)
def test_get_attr_or_key(obj, key, expected):
    assert _get_attr_or_key(obj, key) == expected


@pytest.mark.parametrize(
    ("bind_tools_params", "expect_web_search_forwarded"),
    [
        pytest.param({"web_search_options": {}}, True, id="with-web-search"),
        pytest.param({}, False, id="without-web-search"),
    ],
)
def test_bind_tools_web_search_options(bind_tools_params, expect_web_search_forwarded):
    """web_search_options must pass through as a kwarg without altering the tools list."""
    chat = ChatLiteLLM(model="claude-sonnet-4-6")

    result = chat.bind_tools(tools=[{"name": "get_issue"}], **bind_tools_params)

    assert isinstance(result, Runnable)
    assert result.kwargs["tools"] == [
        {"type": "function", "function": {"name": "get_issue"}}
    ]
    assert ("web_search_options" in result.kwargs) is expect_web_search_forwarded


class TestLitellmMapsWebSearch:
    """Canary: tests hit the real LiteLLM supported-params registry, so a LiteLLM
    bump that changes parameter mappings will fail here intentionally."""

    @pytest.mark.parametrize(
        ("model", "provider", "expected"),
        [
            pytest.param("claude-sonnet-4-6", "vertex_ai", True, id="vertex-claude"),
            pytest.param(
                "bedrock/global.anthropic.claude-sonnet-4-6",
                "bedrock",
                False,
                id="bedrock-converse",
            ),
            pytest.param("foo", "not_a_provider", False, id="unknown-provider"),
            pytest.param(None, "vertex_ai", False, id="missing-model"),
        ],
    )
    def test_reports_litellm_mapping(self, model, provider, expected):
        assert _litellm_maps_web_search(model, provider) is expected


@pytest.fixture(name="vertex_cleared")
def vertex_cleared_fixture():
    with patch(
        "ai_gateway.models.v2.chat_litellm.NATIVE_WEB_SEARCH_ALLOWED_LITELLM_PROVIDERS",
        frozenset({"vertex_ai"}),
    ):
        yield


class TestLitellmSupportsNativeWebSearch:
    def test_capable_provider_not_cleared(self):
        assert (
            litellm_supports_native_web_search("claude-sonnet-4-6", "vertex_ai")
            is False
        )

    @pytest.mark.usefixtures("vertex_cleared")
    def test_capable_provider_once_cleared(self):
        assert (
            litellm_supports_native_web_search("claude-sonnet-4-6", "vertex_ai") is True
        )

    @pytest.mark.usefixtures("vertex_cleared")
    def test_incapable_provider(self):
        assert (
            litellm_supports_native_web_search(
                "bedrock/global.anthropic.claude-sonnet-4-6", "bedrock"
            )
            is False
        )


class TestDropUnsupportedWebSearch:
    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            pytest.param("claude-sonnet-4-6", "vertex_ai", id="vertex-claude"),
            pytest.param("claude-haiku-4-5", "vertex_ai", id="vertex-haiku"),
        ],
    )
    @pytest.mark.usefixtures("vertex_cleared")
    def test_kept_for_capable_and_cleared_provider(self, model, provider):
        kwargs = {
            "model": model,
            "custom_llm_provider": provider,
            "web_search_options": {},
        }

        _drop_unsupported_web_search(kwargs)

        assert kwargs["web_search_options"] == {}

    def test_dropped_for_capable_provider_not_cleared(self):
        kwargs = {
            "model": "claude-sonnet-4-6",
            "custom_llm_provider": "vertex_ai",
            "web_search_options": {},
        }

        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            _drop_unsupported_web_search(kwargs)

        assert "web_search_options" not in kwargs
        assert (
            mock_log.warning.call_args.kwargs["reason"]
            == "provider is not cleared for native web search"
        )

    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            # Bedrock never runs Anthropic's server-side tools, on either routing path.
            pytest.param(
                "bedrock/global.anthropic.claude-sonnet-4-6", "bedrock", id="bedrock"
            ),
            pytest.param(
                "anthropic.claude-sonnet-4-5-v1:0", "bedrock", id="bedrock-invoke"
            ),
            pytest.param("accounts/x/models/y", "fireworks_ai", id="fireworks"),
            pytest.param("mistral-large", "mistral", id="mistral"),
            # Self-hosted endpoints have no hosted search tool at all.
            pytest.param("some-model", "custom_openai", id="self-hosted"),
            pytest.param("some-model", None, id="no-provider"),
        ],
    )
    def test_dropped_for_incapable_provider(self, model, provider):
        kwargs = {
            "model": model,
            "custom_llm_provider": provider,
            "web_search_options": {},
        }

        _drop_unsupported_web_search(kwargs)

        assert "web_search_options" not in kwargs

    def test_dropped_when_litellm_does_not_map_the_model(self):
        """A capable provider is not enough; the installed LiteLLM must map the parameter for that model too."""
        kwargs = {
            "model": "gpt-5",
            "custom_llm_provider": "openai",
            "web_search_options": {},
        }

        with patch(
            "ai_gateway.models.v2.chat_litellm._WEB_SEARCH_CAPABLE_PROVIDERS",
            frozenset({"openai"}),
        ):
            _drop_unsupported_web_search(kwargs)

        assert "web_search_options" not in kwargs

    @pytest.mark.usefixtures("vertex_cleared")
    def test_dropped_with_a_denylist_for_capable_and_cleared_provider(self):
        kwargs = {
            "model": "claude-sonnet-4-6",
            "custom_llm_provider": "vertex_ai",
            "web_search_options": {"blocked_domains": ["evil.com"]},
        }

        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            _drop_unsupported_web_search(kwargs)

        assert "web_search_options" not in kwargs
        assert (
            mock_log.warning.call_args.kwargs["reason"]
            == "litellm drops the web search denylist"
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param(
                {"model": "claude-sonnet-4-6", "custom_llm_provider": "bedrock"},
                id="absent",
            ),
            pytest.param(
                {
                    "model": "claude-sonnet-4-6",
                    "custom_llm_provider": "bedrock",
                    "web_search_options": None,
                },
                id="none",
            ),
        ],
    )
    def test_noop_when_web_search_was_not_requested(self, kwargs):
        original = dict(kwargs)

        _drop_unsupported_web_search(kwargs)

        assert kwargs == original

    def test_drop_is_logged(self):
        """A request that asked for web search and did not get it must stay diagnosable."""
        kwargs = {
            "model": "bedrock/global.anthropic.claude-sonnet-4-6",
            "custom_llm_provider": "bedrock",
            "web_search_options": {},
        }

        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            _drop_unsupported_web_search(kwargs)

        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args.kwargs["custom_llm_provider"] == "bedrock"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "expect_forwarded"),
        [
            pytest.param("vertex_ai", True, id="vertex"),
            pytest.param("bedrock", False, id="bedrock"),
        ],
    )
    @pytest.mark.usefixtures("vertex_cleared")
    async def test_gate_applies_on_the_way_to_litellm(self, provider, expect_forwarded):
        """The gate runs in `acompletion_with_retry`, where model and provider are finally merged."""
        chat = ChatLiteLLM(model="claude-sonnet-4-6")

        with patch.object(
            _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock()
        ) as mock_parent:
            await chat.acompletion_with_retry(
                model="claude-sonnet-4-6",
                custom_llm_provider=provider,
                web_search_options={},
            )

        forwarded = mock_parent.call_args.kwargs

        assert ("web_search_options" in forwarded) is expect_forwarded


SEARCHED_TURN = [
    {"role": "user", "content": "latest news?"},
    {
        "role": "assistant",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "news"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [],
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_2",
                "name": "web_fetch",
                "input": {"url": "https://example.com/news"},
            },
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srvtoolu_2",
                "content": {},
            },
            {"type": "text", "text": "Here is the news."},
        ],
    },
    {"role": "user", "content": "more"},
]
SEARCHED_TURN_WITHOUT_SEARCH = [
    SEARCHED_TURN[0],
    {"role": "assistant", "content": [{"type": "text", "text": "Here is the news."}]},
    SEARCHED_TURN[2],
]


class TestServerToolBlocksWithoutWebSearch:
    """A request without native search must not replay native search calls."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "search", "expected_messages"),
        [
            pytest.param("vertex_ai", {}, SEARCHED_TURN, id="native-search"),
            pytest.param(
                "bedrock", {}, SEARCHED_TURN_WITHOUT_SEARCH, id="no-native-search"
            ),
            pytest.param(
                "vertex_ai", None, SEARCHED_TURN_WITHOUT_SEARCH, id="search-off"
            ),
        ],
    )
    @pytest.mark.usefixtures("vertex_cleared")
    async def test_history_matches_the_request(
        self, provider, search, expected_messages
    ):
        chat = ChatLiteLLM(model="claude-sonnet-4-6")
        kwargs = {} if search is None else {"web_search_options": search}

        with patch.object(
            _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock()
        ) as mock_parent:
            await chat.acompletion_with_retry(
                model="claude-sonnet-4-6",
                custom_llm_provider=provider,
                messages=SEARCHED_TURN,
                **kwargs,
            )

        assert mock_parent.call_args.kwargs["messages"] == expected_messages

    @pytest.mark.parametrize(
        "messages",
        [
            [],
            [{"role": "assistant", "content": "hello"}],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1"}, "text"],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1"}
                    ],
                }
            ],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "code_execution_tool_result"}],
                }
            ],
        ],
    )
    def test_returns_input_when_there_is_nothing_to_drop(self, messages):
        assert _drop_server_tool_blocks(messages) is messages


@pytest.mark.usefixtures("vertex_cleared")
class TestWebSearchPolicyFallback:
    POLICY_ERROR = (
        "Organization Policy constraint constraints/vertexai.allowedPartnerModelFeatures "
        "violated attempting to use a disallowed feature web_search for Partner model "
        "claude-sonnet-4-6."
    )

    @staticmethod
    def _bad_request(message):
        return litellm.BadRequestError(
            message=message, model="claude-sonnet-4-6", llm_provider="vertex_ai"
        )

    async def _call(self, side_effect, messages=None, **kwargs):
        chat = ChatLiteLLM(model="claude-sonnet-4-6")
        with patch.object(
            _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock()
        ) as mock_parent:
            mock_parent.side_effect = side_effect
            result = await chat.acompletion_with_retry(
                model="claude-sonnet-4-6",
                custom_llm_provider="vertex_ai",
                messages=messages or [{"role": "user", "content": "hi"}],
                **kwargs,
            )
        return result, mock_parent

    @pytest.mark.asyncio
    async def test_retry_drops_native_search_calls_from_history(self):
        _, mock_parent = await self._call(
            [self._bad_request(self.POLICY_ERROR), "response"],
            messages=SEARCHED_TURN,
            web_search_options={},
        )

        assert mock_parent.call_args_list[0].kwargs["messages"] == SEARCHED_TURN
        assert (
            mock_parent.call_args_list[1].kwargs["messages"][:-1]
            == SEARCHED_TURN_WITHOUT_SEARCH
        )

    @pytest.mark.asyncio
    async def test_retries_without_web_search_on_policy_error(self):
        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            result, mock_parent = await self._call(
                [self._bad_request(self.POLICY_ERROR), "response"],
                web_search_options={},
            )

        assert self.POLICY_ERROR in mock_log.warning.call_args.kwargs["error"]

        assert result == "response"
        assert mock_parent.call_count == 2
        retried = mock_parent.call_args_list[1].kwargs
        assert "web_search_options" not in retried
        assert retried["messages"][0] == {"role": "user", "content": "hi"}
        assert retried["messages"][-1] == {
            "role": "system",
            "content": _WEB_SEARCH_UNAVAILABLE_NOTE,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message", "kwargs"),
        [
            pytest.param(
                "prompt is too long", {"web_search_options": {}}, id="other-error"
            ),
            pytest.param(POLICY_ERROR, {}, id="no-web-search"),
        ],
    )
    async def test_reraises(self, message, kwargs):
        with pytest.raises(litellm.BadRequestError):
            await self._call([self._bad_request(message)], **kwargs)

    @pytest.mark.asyncio
    async def test_streaming_retries_without_web_search(self):
        async def stream():
            yield streaming_chunk({"content": "answer"}, finish_reason="stop")

        chat = ChatLiteLLM(model="claude-sonnet-4-6", custom_llm_provider="vertex_ai")
        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(side_effect=[self._bad_request(self.POLICY_ERROR), stream()]),
        ) as mock_parent:
            chunks = [
                chunk.message.content
                async for chunk in chat._astream(
                    messages=[HumanMessage(content="hi")], web_search_options={}
                )
            ]

        assert "answer" in chunks
        assert "web_search_options" in mock_parent.call_args_list[0].kwargs
        assert "web_search_options" not in mock_parent.call_args_list[1].kwargs


@pytest.mark.asyncio
async def test_fireworks_503_retries_with_exponential_backoff():
    """Verify 503 errors trigger retries with exponential backoff for Fireworks."""
    message = HumanMessage(content="test")

    # Mock to fail twice with 503, then succeed
    call_count = 0

    async def mock_acompletion(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise litellm.ServiceUnavailableError(
                message="Service temporarily unavailable",
                llm_provider="fireworks_ai",
                model="test-model",
            )
        return {
            "choices": [
                {
                    "message": {"content": "success", "role": "assistant"},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    chat = ChatLiteLLM(
        model="test-model", custom_llm_provider="fireworks_ai", max_retries=3
    )

    with (
        patch("asyncio.sleep", new=AsyncMock()),
        patch.object(
            chat.client, "acompletion", new=AsyncMock(side_effect=mock_acompletion)
        ),
    ):
        result = await chat._agenerate(messages=[message])

        assert call_count == 3  # Failed twice, succeeded on third
        assert result.generations[0].message.content == "success"


@pytest.mark.asyncio
async def test_non_fireworks_503_fails_immediately():
    """Verify 503 errors do NOT trigger retries for non-Fireworks providers."""
    message = HumanMessage(content="test")

    call_count = 0

    async def mock_acompletion(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        raise litellm.ServiceUnavailableError(
            message="Service temporarily unavailable",
            llm_provider="anthropic",
            model="test-model",
        )

    chat = ChatLiteLLM(
        model="test-model", custom_llm_provider="anthropic", max_retries=3
    )

    with patch.object(
        chat.client, "acompletion", new=AsyncMock(side_effect=mock_acompletion)
    ):
        with pytest.raises(litellm.ServiceUnavailableError):
            await chat._agenerate(messages=[message])

        # Should fail on first attempt without retrying ServiceUnavailableError
        assert call_count == 1


@pytest.mark.asyncio
@pytest.mark.skip(reason="Slow test - takes ~120 seconds")
async def test_fireworks_retry_respects_120s_timeout():
    """Verify retries stop after 120 second timeout."""
    message = HumanMessage(content="test")

    start_time = time.time()

    async def mock_acompletion(*_args, **_kwargs):
        raise litellm.ServiceUnavailableError(
            message="Service temporarily unavailable",
            llm_provider="fireworks_ai",
            model="test-model",
        )

    chat = ChatLiteLLM(
        model="test-model",
        custom_llm_provider="fireworks_ai",
        max_retries=100,  # Set high to test timeout, not max_retries
    )

    with patch.object(
        chat.client, "acompletion", new=AsyncMock(side_effect=mock_acompletion)
    ):
        with pytest.raises(litellm.ServiceUnavailableError):
            await chat._agenerate(messages=[message])

        elapsed = time.time() - start_time

        # Should stop around 120 seconds (allow some tolerance)
        assert 115 <= elapsed <= 125, f"Expected ~120s timeout, got {elapsed}s"


@pytest.mark.asyncio
@pytest.mark.skip(reason="Slow test - tests precise timing over 15+ seconds")
async def test_fireworks_exponential_backoff_timing():
    """Verify backoff follows 1s, 2s, 4s, 8s, 10s, 10s...

    pattern.
    """
    message = HumanMessage(content="test")

    call_times = []

    async def mock_acompletion(*_args, **_kwargs):
        call_times.append(time.time())
        raise litellm.ServiceUnavailableError(
            message="Service temporarily unavailable",
            llm_provider="fireworks_ai",
            model="test-model",
        )

    chat = ChatLiteLLM(
        model="test-model", custom_llm_provider="fireworks_ai", max_retries=5
    )

    with patch.object(
        chat.client, "acompletion", new=AsyncMock(side_effect=mock_acompletion)
    ):
        with pytest.raises(litellm.ServiceUnavailableError):
            await chat._agenerate(messages=[message])

        # Calculate delays between calls
        delays = [call_times[i + 1] - call_times[i] for i in range(len(call_times) - 1)]

        # Expected delays: ~1s, ~2s, ~4s, ~8s (with some tolerance)
        # Note: First 4 retries should follow exponential pattern
        if len(delays) >= 4:
            assert 0.8 <= delays[0] <= 1.5, (
                f"First delay should be ~1s, got {delays[0]}"
            )
            assert 1.8 <= delays[1] <= 2.5, (
                f"Second delay should be ~2s, got {delays[1]}"
            )
            assert 3.5 <= delays[2] <= 4.5, (
                f"Third delay should be ~4s, got {delays[2]}"
            )
            assert 7.0 <= delays[3] <= 9.0, (
                f"Fourth delay should be ~8s, got {delays[3]}"
            )


def test_fireworks_max_retries_set_via_params():
    """Verify that max_retries can be set via initialization params for Fireworks."""
    chat = ChatLiteLLM(
        model="test-model", custom_llm_provider="fireworks_ai", max_retries=10
    )
    assert chat.max_retries == 10


def test_non_fireworks_max_retries_uses_default():
    """Verify that non-Fireworks providers use default max_retries."""
    chat = ChatLiteLLM(model="test-model", custom_llm_provider="anthropic")
    assert chat.max_retries == 1


class TestMistralAIPrefixFormat:
    """Tests for automatic Mistral AI prefix format support based on custom_llm_provider."""

    @pytest.mark.parametrize(
        ("custom_llm_provider", "last_message_type", "expected_role", "expect_prefix"),
        [
            # Mistral AI provider: only assistant messages get prefix
            ("mistral", "assistant", "assistant", True),
            ("mistral", "user", "user", False),
            ("mistral", "system", "system", False),
            # Other providers: no prefix regardless of message type
            ("anthropic", "assistant", "assistant", False),
            ("vertex_ai", "assistant", "assistant", False),
            ("fireworks_ai", "assistant", "assistant", False),
            ("bedrock", "assistant", "assistant", False),
            (None, "assistant", "assistant", False),
        ],
    )
    def test_create_message_dicts_prefix_behavior(
        self, custom_llm_provider, last_message_type, expected_role, expect_prefix
    ):
        """Verify prefix is only added when using Mistral AI provider and last message is assistant."""
        chat = ChatLiteLLM(model="test-model", custom_llm_provider=custom_llm_provider)

        # Build messages based on last_message_type
        if last_message_type == "assistant":
            messages = [HumanMessage(content="Hello"), AIMessage(content="Thought:")]
        elif last_message_type == "user":
            messages = [HumanMessage(content="Hello")]
        else:  # system
            messages = [SystemMessage(content="You are a helpful assistant.")]

        message_dicts, _ = chat._create_message_dicts(messages, stop=None)

        assert message_dicts[-1]["role"] == expected_role
        if expect_prefix:
            assert message_dicts[-1]["prefix"] is True
        else:
            assert "prefix" not in message_dicts[-1]

    def test_create_message_dicts_empty_messages(self):
        """Verify no error when messages list is empty."""
        chat = ChatLiteLLM(model="test-model", custom_llm_provider="mistral")
        message_dicts, _ = chat._create_message_dicts([], stop=None)
        assert message_dicts == []


class TestMistralContinueFinalMessage:
    """Tests for continue_final_message support for Mistral models on OpenAI-compatible endpoints (e.g. vLLM)."""

    @pytest.mark.parametrize(
        ("custom_llm_provider", "model", "last_message_type", "expect_continue"),
        [
            # custom_openai + Mistral model: only assistant messages get continue_final_message
            (
                "custom_openai",
                "mistralai/Ministral-3-3B-Instruct-2512",
                "assistant",
                True,
            ),
            ("hosted_vllm", "mistralai/Mistral-7B-Instruct-v0.3", "assistant", True),
            ("custom_openai", "mistralai/Ministral-3-3B-Instruct-2512", "user", False),
            (
                "custom_openai",
                "mistralai/Ministral-3-3B-Instruct-2512",
                "system",
                False,
            ),
            # custom_openai + non-Mistral model: no continue_final_message
            ("custom_openai", "meta-llama/Llama-3-8B-Instruct", "assistant", False),
            ("custom_openai", "Qwen/Qwen2.5-7B-Instruct", "assistant", False),
            # Other providers: no continue_final_message regardless of model/message type
            ("mistral", "mistralai/Ministral-3-3B-Instruct-2512", "assistant", False),
            (None, "mistralai/Ministral-3-3B-Instruct-2512", "assistant", True),
        ],
    )
    def test_create_message_dicts_continue_final_message_behavior(
        self, custom_llm_provider, model, last_message_type, expect_continue
    ):
        """Verify continue_final_message is added for Mistral models with trailing assistant message."""
        chat = ChatLiteLLM(model=model, custom_llm_provider=custom_llm_provider)

        if last_message_type == "assistant":
            messages = [HumanMessage(content="Hello"), AIMessage(content="Thought:")]
        elif last_message_type == "user":
            messages = [HumanMessage(content="Hello")]
        else:  # system
            messages = [SystemMessage(content="You are a helpful assistant.")]

        _, params = chat._create_message_dicts(messages, stop=None)

        if expect_continue:
            assert params.get("extra_body", {}).get("continue_final_message") is True
            assert params.get("extra_body", {}).get("add_generation_prompt") is False
        else:
            assert not params.get("extra_body", {}).get("continue_final_message")
            assert "add_generation_prompt" not in params.get("extra_body", {})

    def test_create_message_dicts_empty_messages(self):
        """Verify no error when messages list is empty."""
        chat = ChatLiteLLM(model="test-model", custom_llm_provider="custom_openai")
        _, params = chat._create_message_dicts([], stop=None)
        assert not params.get("extra_body", {}).get("continue_final_message")


class TestClaude46PrefillCompat:
    @pytest.mark.parametrize(
        ("model", "expect_rewrite"),
        [
            # Claude 4.6+: prefill rejected, rewritten as user context
            pytest.param("claude-sonnet-4-6", True, id="4.6-sonnet-direct"),
            pytest.param("claude-opus-4-7", True, id="4.7-opus-direct"),
            pytest.param(
                "anthropic/claude-sonnet-4-6", True, id="4.6-sonnet-litellm-anthropic"
            ),
            pytest.param(
                "vertex_ai/claude-sonnet-4-6", True, id="4.6-sonnet-litellm-vertex"
            ),
            pytest.param(
                "bedrock/global.anthropic.claude-sonnet-4-6",
                True,
                id="4.6-sonnet-bedrock",
            ),
            pytest.param(
                "bedrock/global.anthropic.claude-opus-4-6-v1",
                True,
                id="4.6-opus-bedrock",
            ),
            pytest.param(
                "bedrock/global.anthropic.claude-opus-4-7",
                True,
                id="4.7-opus-bedrock",
            ),
            # Claude <= 4.5: prefill supported, payload untouched
            pytest.param("claude-haiku-4-5@20251001", False, id="4.5-haiku-vertex"),
            pytest.param("claude-opus-4-5@20251101", False, id="4.5-opus-vertex"),
            pytest.param(
                "bedrock/global.anthropic.claude-sonnet-4-5-20250929-v1:0",
                False,
                id="4.5-sonnet-bedrock",
            ),
        ],
    )
    def test_claude_46_prefill_workaround(self, model, expect_rewrite):
        chat = ChatLiteLLM(model=model)
        messages = [HumanMessage(content="hello"), AIMessage(content="Thought: ")]

        dicts, _ = chat._create_message_dicts(messages, stop=None)

        if expect_rewrite:
            expected = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{PREVIOUS_ASSISTANT_CONTEXT_PREFIX}Thought: ",
                    }
                ],
            }
        else:
            expected = {"role": "assistant", "content": "Thought: "}
        assert dicts[-1] == expected


class TestGpt5MaxCompletionTokens:
    @pytest.mark.parametrize(
        "model",
        ["gpt-5", "gpt-5.1", "gpt-5-mini", "gpt-5-nano"],
    )
    def test_gpt_5_on_custom_openai_moves_to_extra_body(self, model):
        kwargs = {
            "model": model,
            "custom_llm_provider": "custom_openai",
            "max_tokens": 12,
        }

        _force_gpt_5_max_completion_tokens(kwargs)

        assert kwargs["custom_llm_provider"] == "custom_openai"
        assert "max_tokens" not in kwargs
        assert kwargs["extra_body"] == {"max_completion_tokens": 12}

    @pytest.mark.parametrize(
        "provider",
        ["azure", "custom_openai", "openai", "fireworks_ai", None],
    )
    def test_gpt_5_moves_to_extra_body_regardless_of_provider(self, provider):
        kwargs = {
            "model": "gpt-5",
            "custom_llm_provider": provider,
            "max_tokens": 12,
        }

        _force_gpt_5_max_completion_tokens(kwargs)

        assert kwargs["custom_llm_provider"] == provider
        assert "max_tokens" not in kwargs
        assert kwargs["extra_body"] == {"max_completion_tokens": 12}

    @pytest.mark.parametrize(
        "model", ["gpt-4o", "gpt-3.5-turbo", "claude-3-5-sonnet", "gpt-5-chat"]
    )
    @pytest.mark.parametrize("provider", ["custom_openai", "azure", "openai"])
    def test_non_gpt_5_is_left_alone(self, model, provider):
        kwargs = {
            "model": model,
            "custom_llm_provider": provider,
            "max_tokens": 12,
        }

        _force_gpt_5_max_completion_tokens(kwargs)

        assert kwargs["max_tokens"] == 12
        assert "extra_body" not in kwargs

    def test_missing_model_is_noop(self):
        kwargs = {"custom_llm_provider": "custom_openai", "max_tokens": 12}

        _force_gpt_5_max_completion_tokens(kwargs)

        assert kwargs["max_tokens"] == 12

    def test_no_max_tokens_is_noop(self):
        kwargs = {"model": "gpt-5", "custom_llm_provider": "custom_openai"}

        _force_gpt_5_max_completion_tokens(kwargs)

        assert "extra_body" not in kwargs

    def test_existing_extra_body_is_preserved(self):
        kwargs = {
            "model": "gpt-5",
            "custom_llm_provider": "custom_openai",
            "max_tokens": 12,
            "extra_body": {"foo": "bar"},
        }

        _force_gpt_5_max_completion_tokens(kwargs)

        assert kwargs["extra_body"] == {"foo": "bar", "max_completion_tokens": 12}

    @pytest.mark.asyncio
    async def test_acompletion_with_retry_applies_before_calling_super(self):
        chat = ChatLiteLLM(model="gpt-5", custom_llm_provider="custom_openai")

        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(return_value="ok"),
        ) as super_call:
            result = await chat.acompletion_with_retry(
                model="gpt-5", custom_llm_provider="custom_openai", max_tokens=12
            )

        assert result == "ok"
        super_kwargs = super_call.call_args.kwargs
        assert super_kwargs["custom_llm_provider"] == "custom_openai"
        assert "max_tokens" not in super_kwargs
        assert super_kwargs["extra_body"] == {"max_completion_tokens": 12}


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
    def test_default_params_includes_guardrail_config(self, guardrail_config, provider):
        chat = ChatLiteLLM(
            model="test-model",
            custom_llm_provider=provider,
            bedrock_guardrail_config=guardrail_config,
        )

        params = chat._default_params

        assert params["guardrailConfig"] == self._expected_guardrail_config()

    def test_default_params_no_guardrail_when_not_bedrock(self, guardrail_config):
        chat = ChatLiteLLM(
            model="test-model",
            custom_llm_provider="anthropic",
            bedrock_guardrail_config=guardrail_config,
        )

        params = chat._default_params

        assert "guardrailConfig" not in params

    def test_default_params_no_guardrail_when_config_is_none(self):
        chat = ChatLiteLLM(model="test-model", custom_llm_provider="bedrock")

        params = chat._default_params

        assert "guardrailConfig" not in params

    @pytest.mark.parametrize("provider", sorted(BEDROCK_GUARDRAIL_PROVIDERS))
    @pytest.mark.asyncio
    async def test_agenerate_passes_guardrail_config(self, guardrail_config, provider):
        chat = ChatLiteLLM(
            model="test-model",
            custom_llm_provider=provider,
            bedrock_guardrail_config=guardrail_config,
        )
        message = HumanMessage(content="Hello")

        mock_response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }

        with patch(
            "ai_gateway.vendor.langchain_litellm.litellm.ChatLiteLLM.acompletion_with_retry",
            new=AsyncMock(return_value=mock_response),
        ) as mock_acompletion:
            await chat._agenerate(messages=[message])

            call_kwargs = mock_acompletion.call_args[1]
            assert call_kwargs["guardrailConfig"] == self._expected_guardrail_config()


class TestDeprecatedTemperatureRemoval:
    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-7",
            "anthropic.claude-opus-4-7-20250101-v1:0",
            "claude-opus-4-8",
            "claude-opus-4.8",
            "anthropic.claude-opus-4-8-20250101-v1:0",
            "claude-opus-5",
            "bedrock/eu.anthropic.claude-opus-5",
            "claude_opus_5",
            "claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            "claude-fable-5",
            "anthropic.claude-fable-5",
            "claude-mythos-5",
            "anthropic.claude-mythos-5",
            "claude-haiku-5-5",
            "claude_haiku_5_5",
            "bedrock/global.anthropic.claude-haiku-5-5",
        ],
    )
    def test_removes_temperature(self, model):
        kwargs = {"model": model, "temperature": 0.7}

        _remove_deprecated_temperature_parameters(kwargs)

        assert "temperature" not in kwargs

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-7",
        ],
    )
    def test_deprecated_model_with_no_temperature(self, model):
        kwargs = {"model": model}

        _remove_deprecated_temperature_parameters(kwargs)

        assert "temperature" not in kwargs

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-6",
            "claude-opus-4.6",
            "claude-3-5-sonnet",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
            "claude-haiku-4-5-20251001",
            "claude-haiku-4-5@20251001",
            "bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0",
            "claude-3-5-haiku-20241022",
            "gpt-5",
        ],
    )
    def test_other_models_keep_temperature(self, model):
        kwargs = {"model": model, "temperature": 0.7}

        _remove_deprecated_temperature_parameters(kwargs)

        assert kwargs.get("temperature") == 0.7

    @pytest.mark.asyncio
    async def test_acompletion_with_retry_applies_before_calling_super(self):
        chat = ChatLiteLLM(model="claude-opus-4-8", custom_llm_provider="bedrock")

        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(return_value="ok"),
        ) as super_call:
            result = await chat.acompletion_with_retry(
                model="claude-opus-4-8",
                custom_llm_provider="bedrock",
                temperature=0.7,
            )

        assert result == "ok"
        super_kwargs = super_call.call_args.kwargs
        assert "temperature" not in super_kwargs


class TestDeprecatedTemperatureFallback:
    """Identifiers that don't name the model fall back to retrying without temperature."""

    MODEL = (
        "bedrock/converse/arn:aws:bedrock:eu-west-1:123456789012:"
        "application-inference-profile/abcdef123456"
    )
    TEMPERATURE_ERROR = (
        'BedrockException - {"message":"The model returned the following errors: '
        '`temperature` is deprecated for this model."}'
    )

    @pytest.fixture(autouse=True)
    def _forget_learned_models(self):
        _TEMPERATURE_REJECTING_MODELS.clear()
        yield
        _TEMPERATURE_REJECTING_MODELS.clear()

    @staticmethod
    def _bad_request(message):
        return litellm.BadRequestError(
            message=message,
            model=TestDeprecatedTemperatureFallback.MODEL,
            llm_provider="bedrock",
        )

    async def _call(self, side_effect, **kwargs):
        chat = ChatLiteLLM(model=self.MODEL, custom_llm_provider="bedrock")
        with patch.object(
            _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock()
        ) as mock_parent:
            mock_parent.side_effect = side_effect
            result = await chat.acompletion_with_retry(
                model=self.MODEL,
                custom_llm_provider="bedrock",
                messages=[{"role": "user", "content": "hi"}],
                **kwargs,
            )
        return result, mock_parent

    @pytest.mark.asyncio
    async def test_retries_without_temperature(self):
        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            result, mock_parent = await self._call(
                [self._bad_request(self.TEMPERATURE_ERROR), "response"],
                temperature=0.1,
            )

        assert result == "response"
        assert mock_parent.call_count == 2
        assert mock_parent.call_args_list[0].kwargs["temperature"] == 0.1
        retried = mock_parent.call_args_list[1].kwargs
        assert "temperature" not in retried
        assert retried["model"] == self.MODEL
        assert retried["messages"] == [{"role": "user", "content": "hi"}]
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args.kwargs["model"] == self.MODEL

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message", "kwargs"),
        [
            pytest.param("prompt is too long", {"temperature": 0.1}, id="other-error"),
            pytest.param(
                "temperature: range: 0..1", {"temperature": 5}, id="invalid-temperature"
            ),
            pytest.param(TEMPERATURE_ERROR, {}, id="no-temperature"),
            pytest.param(
                TEMPERATURE_ERROR, {"temperature": None}, id="temperature-none"
            ),
        ],
    )
    async def test_reraises(self, message, kwargs):
        with pytest.raises(litellm.BadRequestError):
            await self._call([self._bad_request(message)], **kwargs)

    @pytest.mark.asyncio
    async def test_reraises_when_retry_also_fails(self):
        with pytest.raises(litellm.BadRequestError):
            await self._call(
                [
                    self._bad_request(self.TEMPERATURE_ERROR),
                    self._bad_request(self.TEMPERATURE_ERROR),
                ],
                temperature=0.1,
            )

    @pytest.mark.asyncio
    async def test_later_requests_drop_temperature_up_front(self):
        await self._call(
            [self._bad_request(self.TEMPERATURE_ERROR), "first"], temperature=0.1
        )

        with patch("ai_gateway.models.v2.chat_litellm.log") as mock_log:
            result, mock_parent = await self._call(["second"], temperature=0.1)

        assert result == "second"
        mock_parent.assert_called_once()
        assert "temperature" not in mock_parent.call_args.kwargs
        mock_log.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_other_models_still_send_temperature(self):
        await self._call(
            [self._bad_request(self.TEMPERATURE_ERROR), "first"], temperature=0.1
        )

        chat = ChatLiteLLM(model="claude-sonnet-4-6", custom_llm_provider="bedrock")
        with patch.object(
            _LChatLiteLLM, "acompletion_with_retry", new=AsyncMock(return_value="ok")
        ) as mock_parent:
            await chat.acompletion_with_retry(
                model="claude-sonnet-4-6",
                custom_llm_provider="bedrock",
                temperature=0.1,
            )

        assert mock_parent.call_args.kwargs["temperature"] == 0.1

    def test_learned_models_are_capped(self):
        with patch(
            "ai_gateway.models.v2.chat_litellm._TEMPERATURE_REJECTING_MODELS_MAX", 2
        ):
            for model in ("a", "b", "c"):
                _remember_temperature_rejecting_model(model)

        assert _TEMPERATURE_REJECTING_MODELS == {"a", "b"}


class TestDeprecatedTemperatureFallbackThroughLiteLLM:
    """Run real LiteLLM Bedrock code against a fake HTTP layer, with the kwargs a self-hosted Claude prompt sends.

    The prompt registry binds the identifier as `converse/<ARN>` with `custom_llm_provider=bedrock`. Only
    `httpx.AsyncClient.send` is faked, so LiteLLM's own status checks and exception mapping decide whether the retry
    fires. `tests/prompts/test_registry.py` covers the same retry for real prompt definitions.
    """

    ARN = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/abcdef123456"
    ERROR_BODY = {
        "message": "The model returned the following errors: `temperature` is deprecated for this model."
    }
    OK_BODY = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        monkeypatch.setenv("AWS_REGION_NAME", "eu-west-1")
        _TEMPERATURE_REJECTING_MODELS.clear()
        yield
        _TEMPERATURE_REJECTING_MODELS.clear()

    @pytest.fixture(name="sent_inference_configs")
    def sent_inference_configs_fixture(self):
        """Fake Bedrock: reject any request that carries temperature, accept the rest."""
        sent: list[dict] = []

        async def send(_client, request, **_kwargs):
            inference_config = json.loads(request.content).get("inferenceConfig", {})
            sent.append(inference_config)
            if "temperature" in inference_config:
                return httpx.Response(400, json=self.ERROR_BODY, request=request)
            if request.url.path.endswith("/converse-stream"):
                # A second 4xx is enough: it proves the retry was sent without temperature.
                return httpx.Response(418, json={"message": "stop"}, request=request)
            return httpx.Response(200, json=self.OK_BODY, request=request)

        with patch.object(httpx.AsyncClient, "send", new=send):
            yield sent

    def _chat(self):
        return ChatLiteLLM(
            model=f"converse/{self.ARN}",
            custom_llm_provider="bedrock",
            temperature=0.0,
            max_tokens=32_768,
            max_retries=0,
        )

    @pytest.mark.asyncio
    async def test_invoke_retries_without_temperature(self, sent_inference_configs):
        result = await self._chat().ainvoke([HumanMessage(content="hi")])

        assert result.content == "hello"
        assert sent_inference_configs == [
            {"temperature": 0.0, "maxTokens": 32_768},
            {"maxTokens": 32_768},
        ]

    @pytest.mark.asyncio
    async def test_stream_retries_without_temperature(self, sent_inference_configs):
        with pytest.raises(litellm.BadRequestError, match="stop"):
            async for _ in self._chat().astream([HumanMessage(content="hi")]):
                pass

        assert sent_inference_configs == [
            {"temperature": 0.0, "maxTokens": 32_768},
            {"maxTokens": 32_768},
        ]


class TestTrailingAssistantPrefillRewrite:
    def _prefilled_messages(self):
        return [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Thought: "},
        ]

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-4-7",
            "us.anthropic.claude-opus-4-7",
            "claude-opus-4-8",
            "anthropic.claude-opus-4-8-20250101-v1:0",
            "claude-3-5-sonnet",
            "claude-3-opus-20240229",
        ],
    )
    def test_prefill_incompatible_claude_is_rewritten(self, model):
        kwargs = {"model": model, "messages": self._prefilled_messages()}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"][-1] == {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"{PREVIOUS_ASSISTANT_CONTEXT_PREFIX}Thought: ",
                }
            ],
        }

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-1",
            "claude-opus-4-5",
            "anthropic/claude-opus-4-5",
            "claude-sonnet-4-5",
            "us.anthropic.claude-sonnet-4-5",
            "claude-haiku-4-5",
            # Legacy pre-4.6 models still available for self-hosting.
            "anthropic.claude-sonnet-4-20250514-v1:0",
            "anthropic.claude-3-haiku-20240307-v1:0",
            "anthropic.claude-3-sonnet-20240229-v1:0",
        ],
    )
    def test_allowlisted_claude_keeps_prefill(self, model):
        messages = self._prefilled_messages()
        kwargs = {"model": model, "messages": messages}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"] == messages

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-5",
            "deepseek/deepseek-chat",
            "llama-3-70b",
        ],
    )
    def test_non_claude_keeps_prefill(self, model):
        messages = self._prefilled_messages()
        kwargs = {"model": model, "messages": messages}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"] == messages

    def test_trailing_user_message_is_noop(self):
        messages = [
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "hi"},
        ]
        kwargs = {"model": "claude-opus-4-7", "messages": messages}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"] == messages

    def test_missing_model_is_noop(self):
        messages = self._prefilled_messages()
        kwargs = {"messages": messages}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"] == messages

    def test_missing_messages_is_noop(self):
        kwargs = {"model": "claude-opus-4-7"}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert "messages" not in kwargs

    def test_empty_messages_list_is_noop(self):
        kwargs = {"model": "claude-opus-4-7", "messages": []}

        _rewrite_trailing_assistant_prefill(kwargs)

        assert kwargs["messages"] == []

    @pytest.mark.asyncio
    async def test_acompletion_with_retry_rewrites_before_calling_super(self):
        chat = ChatLiteLLM(model="claude-opus-4-7", custom_llm_provider="bedrock")

        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(return_value="ok"),
        ) as super_call:
            result = await chat.acompletion_with_retry(
                model="us.anthropic.claude-opus-4-7",
                custom_llm_provider="bedrock",
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "Thought: "},
                ],
            )

        assert result == "ok"
        assert super_call.call_args.kwargs["messages"][-1]["role"] == "user"


class TestReasoningContentRoundTrip:
    """Verify that reasoning_content survives both the inbound and outbound conversion paths.

    Fireworks, Moonshot, and MiniMax require reasoning_content to be echoed back in subsequent turns of a multi-turn
    conversation.  The streaming path already stores it in AIMessage.additional_kwargs; these tests guard the two
    conversion functions that were previously dropping it.
    """

    # ------------------------------------------------------------------ #
    # _convert_message_to_dict  (outbound: LangChain message → wire dict) #
    # ------------------------------------------------------------------ #

    def test_convert_message_to_dict_preserves_reasoning_content(self):
        """AIMessage with reasoning_content in additional_kwargs must produce a wire dict that includes the field so
        providers receive it in subsequent turns."""
        message = AIMessage(
            content="I will call the tool.",
            additional_kwargs={"reasoning_content": "Let me think step by step..."},
        )

        result = _convert_message_to_dict(message)

        assert result["role"] == "assistant"
        assert result["content"] == "I will call the tool."
        assert result["reasoning_content"] == "Let me think step by step..."

    def test_convert_message_to_dict_no_reasoning_content_when_absent(self):
        """AIMessage without reasoning_content must not inject the field into the wire dict (avoids sending null/empty
        values to providers that reject unknown fields)."""
        message = AIMessage(content="Plain response.", additional_kwargs={})

        result = _convert_message_to_dict(message)

        assert result["role"] == "assistant"
        assert "reasoning_content" not in result

    def test_convert_message_to_dict_empty_reasoning_content_not_forwarded(self):
        """An empty reasoning_content (falsy) must not be serialized into the wire dict — mirrors the inbound paths,
        which only store non-empty values."""
        message = AIMessage(
            content="Answer.", additional_kwargs={"reasoning_content": ""}
        )

        result = _convert_message_to_dict(message)

        assert "reasoning_content" not in result

    @pytest.mark.parametrize(
        ("content", "reasoning"),
        [
            ("answer", "short thought"),
            ("", "long reasoning block " * 50),
            ("multi-line\nresponse", "step 1\nstep 2\nstep 3"),
        ],
    )
    def test_convert_message_to_dict_reasoning_content_values(self, content, reasoning):
        """reasoning_content is forwarded verbatim regardless of its length or content."""
        message = AIMessage(
            content=content,
            additional_kwargs={"reasoning_content": reasoning},
        )

        result = _convert_message_to_dict(message)

        assert result["reasoning_content"] == reasoning

    def test_convert_message_to_dict_reasoning_content_alongside_tool_calls(self):
        """reasoning_content must be preserved even when tool_calls are also present."""
        message = AIMessage(
            content="",
            additional_kwargs={
                "reasoning_content": "I need to call a tool.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "test"}'},
                    }
                ],
            },
        )

        result = _convert_message_to_dict(message)

        assert result["reasoning_content"] == "I need to call a tool."
        assert result["tool_calls"] == message.additional_kwargs["tool_calls"]

    # ------------------------------------------------------------------ #
    # _convert_dict_to_message  (inbound: wire dict → LangChain message)  #
    # ------------------------------------------------------------------ #

    def test_convert_dict_to_message_extracts_reasoning_content(self):
        """Non-streaming assistant response containing reasoning_content must store it in AIMessage.additional_kwargs so
        it is available for subsequent turns."""
        wire_dict = {
            "role": "assistant",
            "content": "Here is my answer.",
            "reasoning_content": "I reasoned through this carefully.",
        }

        message = _convert_dict_to_message(wire_dict)

        assert isinstance(message, AIMessage)
        assert message.content == "Here is my answer."
        assert (
            message.additional_kwargs["reasoning_content"]
            == "I reasoned through this carefully."
        )

    def test_convert_dict_to_message_no_reasoning_content_when_absent(self):
        """Non-streaming assistant response without reasoning_content must not add the key to additional_kwargs."""
        wire_dict = {"role": "assistant", "content": "Plain answer."}

        message = _convert_dict_to_message(wire_dict)

        assert isinstance(message, AIMessage)
        assert "reasoning_content" not in message.additional_kwargs

    def test_convert_dict_to_message_empty_reasoning_content_not_stored(self):
        """An empty string for reasoning_content (falsy) must not be stored, matching the behaviour of the streaming
        path which only stores non-empty values."""
        wire_dict = {
            "role": "assistant",
            "content": "Answer.",
            "reasoning_content": "",
        }

        message = _convert_dict_to_message(wire_dict)

        assert isinstance(message, AIMessage)
        assert "reasoning_content" not in message.additional_kwargs

    # ------------------------------------------------------------------ #
    # Full round-trip                                                      #
    # ------------------------------------------------------------------ #

    def test_full_round_trip_preserves_reasoning_content(self):
        """Simulate a multi-turn history: a prior assistant turn with reasoning_content
        must survive inbound parsing and then be forwarded in the next outbound request.

        Flow:
            wire response dict → AIMessage (via _convert_dict_to_message)
            → outbound message dict (via _convert_message_to_dict)
        """
        # Step 1: provider returns a response with reasoning_content (non-streaming)
        inbound_dict = {
            "role": "assistant",
            "content": "The answer is 42.",
            "reasoning_content": "I computed this by dividing 84 by 2.",
        }
        ai_message = _convert_dict_to_message(inbound_dict)

        # Step 2: that AIMessage is placed in the conversation history and converted
        # back to a wire dict for the next request
        outbound_dict = _convert_message_to_dict(ai_message)

        assert outbound_dict["role"] == "assistant"
        assert outbound_dict["content"] == "The answer is 42."
        assert (
            outbound_dict["reasoning_content"] == "I computed this by dividing 84 by 2."
        )

    # ------------------------------------------------------------------ #
    # Payload level (v2 ChatLiteLLM._create_message_dicts)                 #
    # ------------------------------------------------------------------ #

    def test_create_message_dicts_payload_carries_reasoning_content(self):
        """Guard the full request-assembly path, not just the leaf converter.

        Runs a realistic tool-loop history through the v2 subclass's _create_message_dicts (which also applies trailing-
        prefill rewriting) and asserts reasoning_content survives into the outbound payload. A regression in any
        intermediate layer fails here even if _convert_message_to_dict itself is correct.
        """
        chat = ChatLiteLLM(model="test-model", custom_llm_provider="fireworks_ai")
        history = [
            SystemMessage(content="You are an agent."),
            HumanMessage(content="Fix the bug."),
            AIMessage(
                content="",
                additional_kwargs={
                    "reasoning_content": "I should read the file first.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "a.py"}',
                            },
                        }
                    ],
                },
            ),
            ToolMessage(content="<file contents>", tool_call_id="call_1"),
        ]

        message_dicts, _ = chat._create_message_dicts(history, stop=None)

        assistant_dicts = [m for m in message_dicts if m["role"] == "assistant"]
        assert len(assistant_dicts) == 1
        assert (
            assistant_dicts[0]["reasoning_content"] == "I should read the file first."
        )
        assert assistant_dicts[0]["tool_calls"][0]["id"] == "call_1"


class TestReasoningContentMultiTurnByProvider:
    """Regression for #3248: a tool loop must not echo reasoning_content to providers that reject it.

    Groq returns reasoning in `reasoning`, and LiteLLM renames it to `reasoning_content` on the way in. The second request
    must not send the renamed field back to Groq, but must keep echoing it for every other provider, including
    `custom_openai`, the default tag for self-hosted models.
    """

    TOOL_CALL = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_issue", "arguments": '{"id": 1}'},
    }

    @staticmethod
    def _tool_call_stream():
        # Built through litellm's own types, so the `reasoning` -> `reasoning_content` rename is the real one.
        yield litellm.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    index=0,
                    delta=Delta(
                        role="assistant", reasoning="I should call the tool first."
                    ),
                )
            ]
        )
        yield litellm.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    index=0,
                    delta=Delta(
                        tool_calls=[TestReasoningContentMultiTurnByProvider.TOOL_CALL]
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )

    @staticmethod
    def _tool_call_response() -> dict:
        # LiteLLM's non-streaming response after it renamed Groq's `reasoning`.
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "I should call the tool first.",
                        "tool_calls": [
                            {
                                k: v
                                for k, v in TestReasoningContentMultiTurnByProvider.TOOL_CALL.items()
                                if k != "index"
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    @staticmethod
    def _final_response() -> dict:
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Done."},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    async def _second_request_assistant(self, provider: str, streaming: bool) -> dict:
        """Run a two-turn tool loop and return the assistant message of the second request."""
        requests: list[list[dict]] = []

        async def acompletion(**kwargs):
            requests.append(kwargs["messages"])
            if len(requests) > 1:
                return self._final_response()
            if kwargs.get("stream"):
                return _async_iter(self._tool_call_stream())
            return self._tool_call_response()

        chat = ChatLiteLLM(
            model="minimaxai/minimax-m2.7",
            custom_llm_provider=provider,
            streaming=streaming,
            max_retries=0,
        )

        with patch.object(
            chat.client, "acompletion", new=AsyncMock(side_effect=acompletion)
        ):
            first = await chat.ainvoke([HumanMessage(content="look at issue 1")])
            assert (
                first.additional_kwargs["reasoning_content"]
                == "I should call the tool first."
            )
            assert first.tool_calls[0]["id"] == "call_1"

            history = [
                HumanMessage(content="look at issue 1"),
                first,
                ToolMessage(content="issue 1", tool_call_id="call_1"),
            ]
            chat.streaming = False
            second = await chat.ainvoke(history)

        assert second.content == "Done."
        (assistant,) = [m for m in requests[1] if m["role"] == "assistant"]
        assert assistant["tool_calls"][0]["id"] == "call_1"
        return assistant

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    @pytest.mark.parametrize("provider", ["groq"])
    async def test_second_request_drops_reasoning_for_rejecting_providers(
        self, provider, streaming
    ):
        assistant = await self._second_request_assistant(provider, streaming)

        assert "reasoning_content" not in assistant

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    @pytest.mark.parametrize(
        "provider",
        ["custom_openai", "openai", "fireworks_ai", "deepseek", "moonshot", "minimax"],
    )
    async def test_second_request_echoes_reasoning_for_other_providers(
        self, provider, streaming
    ):
        assistant = await self._second_request_assistant(provider, streaming)

        assert assistant["reasoning_content"] == "I should call the tool first."


async def _async_iter(items):
    for item in items:
        yield item


class TestUserIdentityHeader:
    @pytest.fixture(name="chat")
    def chat_fixture(self):
        return ChatLiteLLM(
            model="test-model",
            custom_llm_provider="custom_openai",
            custom_models_enabled=True,
            user_id_header="x-gitlab-user-id",
            extra_headers={"X-Api-Subscription": "sub"},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "acompletion_response_fixture", ["acompletion_non_stream_response"]
    )
    async def test_forwards_user_id_alongside_static_headers(
        self, chat, mock_acompletion_with_retry, gitlab_user_id_in_context
    ):
        await chat._agenerate(messages=[HumanMessage(content="hi")])

        call_kwargs = mock_acompletion_with_retry.call_args[1]
        assert call_kwargs["extra_headers"] == {
            "X-Api-Subscription": "sub",
            "x-gitlab-user-id": gitlab_user_id_in_context,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "acompletion_response_fixture", ["acompletion_stream_response"]
    )
    async def test_forwards_user_id_when_streaming(
        self, chat, mock_acompletion_with_retry, gitlab_user_id_in_context
    ):
        await chat._agenerate(messages=[HumanMessage(content="hi")], stream=True)

        call_kwargs = mock_acompletion_with_retry.call_args[1]
        assert (
            call_kwargs["extra_headers"]["x-gitlab-user-id"]
            == gitlab_user_id_in_context
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "acompletion_response_fixture", ["acompletion_non_stream_response"]
    )
    async def test_keeps_session_affinity_header(
        self, mock_acompletion_with_retry, gitlab_user_id_in_context
    ):
        chat = ChatLiteLLM(
            model="test-model",
            custom_llm_provider="fireworks_ai",
            custom_models_enabled=True,
            user_id_header="x-gitlab-user-id",
        )

        await chat._agenerate(
            messages=[HumanMessage(content="hi")], session_id="test-session-123"
        )

        call_kwargs = mock_acompletion_with_retry.call_args[1]
        assert call_kwargs["extra_headers"] == {
            "x-session-affinity": "test-session-123",
            "x-gitlab-user-id": gitlab_user_id_in_context,
        }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("no_gitlab_user_id_in_context")
    @pytest.mark.parametrize(
        "acompletion_response_fixture", ["acompletion_non_stream_response"]
    )
    async def test_sends_only_static_headers_without_user_id(
        self, chat, mock_acompletion_with_retry
    ):
        await chat._agenerate(messages=[HumanMessage(content="hi")])

        call_kwargs = mock_acompletion_with_retry.call_args[1]
        assert call_kwargs["extra_headers"] == {"X-Api-Subscription": "sub"}

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("gitlab_user_id_in_context")
    @pytest.mark.parametrize(
        "acompletion_response_fixture", ["acompletion_non_stream_response"]
    )
    async def test_does_not_forward_user_id_when_not_configured(
        self, mock_acompletion_with_retry
    ):
        chat = ChatLiteLLM(
            model="test-model",
            custom_llm_provider="custom_openai",
            custom_models_enabled=True,
        )

        await chat._agenerate(messages=[HumanMessage(content="hi")])

        call_kwargs = mock_acompletion_with_retry.call_args[1]
        assert "extra_headers" not in call_kwargs


# --- Server-side tool calls: split off the client ones, surface as content blocks ---

SERVER_TOOL_ID = "srvtoolu_01ABC"
CLIENT_TOOL_ID = "toolu_01XYZ"


def server_tool_call(
    index=0, name="web_search", arguments="", tool_call_id=SERVER_TOOL_ID
):
    return {
        "id": tool_call_id,
        "index": index,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def client_tool_call(
    index=0, name="get_issue", arguments="", tool_call_id=CLIENT_TOOL_ID
):
    return {
        "id": tool_call_id,
        "index": index,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def continuation_chunk(index, arguments):
    """A `partial_json` delta: carries neither id nor name, only an index."""
    return {
        "id": None,
        "index": index,
        "type": "function",
        "function": {"name": None, "arguments": arguments},
    }


def web_search_result(tool_use_id=SERVER_TOOL_ID, url="https://x"):
    return {
        "type": "web_search_tool_result",
        "tool_use_id": tool_use_id,
        "content": [{"type": "web_search_result", "url": url, "title": "X"}],
    }


def server_tool_use_block(query="gitlab 18.9", tool_use_id=SERVER_TOOL_ID):
    return {
        "type": "server_tool_use",
        "id": tool_use_id,
        "name": "web_search",
        "input": {"query": query},
    }


class TestSplitServerToolCalls:
    def test_client_tool_call_is_kept(self):
        assert _split_server_tool_calls([client_tool_call()]) == (
            [client_tool_call()],
            [],
        )

    def test_server_tool_call_becomes_a_content_block(self):
        call = server_tool_call(arguments='{"query":"gitlab 18.9"}')

        assert _split_server_tool_calls([call]) == ([], [server_tool_use_block()])

    @pytest.mark.parametrize("arguments", ["", "not json", "[1,2]"])
    def test_unusable_arguments_yield_an_empty_input(self, arguments):
        _, blocks = _split_server_tool_calls([server_tool_call(arguments=arguments)])

        assert blocks[0]["input"] == {}

    def test_pydantic_tool_call_objects(self):
        """Non-streaming responses carry LiteLLM pydantic objects rather than dicts."""
        server = SimpleNamespace(id=SERVER_TOOL_ID, index=0)
        client = SimpleNamespace(id=CLIENT_TOOL_ID, index=1)

        client_calls, blocks = _split_server_tool_calls([server, client])

        assert client_calls == [client]
        assert blocks[0]["id"] == SERVER_TOOL_ID


class TestConvertDictToMessage:
    def test_server_tool_call_and_result_become_content_blocks(self):
        message = _convert_dict_to_message(
            {
                "role": "assistant",
                "content": "done",
                "tool_calls": [server_tool_call(arguments='{"query":"gitlab 18.9"}')],
                "provider_specific_fields": {
                    "web_search_results": [web_search_result()]
                },
            }
        )

        assert isinstance(message, AIMessage)
        assert message.tool_calls == []
        assert "tool_calls" not in message.additional_kwargs
        assert message.content == [
            server_tool_use_block(),
            web_search_result(),
            {"type": "text", "text": "done"},
        ]

    def test_server_tool_call_without_a_result_is_dropped(self):
        message = _convert_dict_to_message(
            {"role": "assistant", "content": "text", "tool_calls": [server_tool_call()]}
        )

        assert message.content == "text"

    def test_content_stays_a_string_without_server_tools(self):
        message = _convert_dict_to_message({"role": "assistant", "content": "done"})

        assert message.content == "done"

    def test_client_tool_call_is_preserved(self):
        message = _convert_dict_to_message(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [client_tool_call(arguments='{"id":5}')],
            }
        )

        assert [call["name"] for call in message.tool_calls] == ["get_issue"]
        assert message.tool_calls[0]["args"] == {"id": 5}


def _merge_deltas(deltas, server_tools=None):
    server_tools = server_tools or _ServerToolStream()
    merged = None
    for delta in deltas:
        chunk = _convert_delta_to_message_chunk(delta, AIMessageChunk, server_tools)
        merged = chunk if merged is None else merged + chunk
    return merged


class TestConvertDeltaToMessageChunk:
    def test_streamed_server_tool_call_lands_between_the_text_runs(self):
        results = {"web_search_results": [web_search_result()]}
        merged = _merge_deltas(
            [
                {"content": "Let me look."},
                {"tool_calls": [server_tool_call(index=1)]},
                {"tool_calls": [continuation_chunk(1, '{"query":"gitlab ')]},
                {"tool_calls": [continuation_chunk(1, '18.9"}')]},
                # The cumulative results repeat on every later chunk.
                {"provider_specific_fields": results},
                {"content": "Based on my search", "provider_specific_fields": results},
            ]
        )

        assert merged.tool_calls == []
        assert merged.additional_kwargs == {}
        assert merged.content == [
            "Let me look.",
            server_tool_use_block(),
            web_search_result(),
            "Based on my search",
        ]

    def test_name_from_a_later_chunk_is_kept(self):
        results = {"web_search_results": [web_search_result()]}
        merged = _merge_deltas(
            [
                {"tool_calls": [server_tool_call(index=1, name=None)]},
                {"tool_calls": [server_tool_call(index=1, tool_call_id=None)]},
                {"tool_calls": [continuation_chunk(1, '{"query":"gitlab 18.9"}')]},
                {"provider_specific_fields": results},
            ]
        )

        assert merged.content[-2:] == [server_tool_use_block(), web_search_result()]

    def test_delta_objects_are_read_like_dicts(self):
        """Some providers stream LiteLLM `Delta` objects rather than dicts."""
        results = {"web_search_results": [web_search_result()]}
        merged = _merge_deltas(
            [
                Delta(role="assistant", content="", tool_calls=[server_tool_call()]),
                Delta(
                    role="assistant", content="done", provider_specific_fields=results
                ),
            ]
        )

        assert merged.content[-3:] == [
            {**server_tool_use_block(), "input": {}},
            web_search_result(),
            "done",
        ]

    def test_server_tool_call_without_an_index_is_ignored(self):
        stream = _ServerToolStream()

        assert stream.split_tool_calls([server_tool_call(index=None)]) == []
        assert (
            stream.content_blocks({"web_search_results": [web_search_result()]}) == []
        )

    def test_streamed_client_tool_call_survives_merge(self):
        merged = _merge_deltas(
            [
                {"tool_calls": [server_tool_call(index=1)]},
                {"tool_calls": [continuation_chunk(1, '{"query":"x"}')]},
                {"tool_calls": [client_tool_call(index=2)]},
                {"tool_calls": [continuation_chunk(2, '{"id":')]},
                {"tool_calls": [continuation_chunk(2, "5}")]},
            ]
        )

        assert [call["name"] for call in merged.tool_calls] == ["get_issue"]
        assert merged.tool_calls[0]["args"] == {"id": 5}


MR_ARGS = '{"merge_request_iid": 720, "project_id": "63055015"}'


def legacy_function_call(name, arguments):
    return {"name": name, "arguments": arguments}


class TestLegacyFunctionCallAlongsideToolCalls:
    """LiteLLM streams a legacy `function_call` next to `tool_calls`; LangChain concatenates it across chunks.

    See https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/3211
    """

    @pytest.fixture(name="parallel_tool_call_deltas")
    def parallel_tool_call_deltas_fixture(self):
        """Mirrors the #3238 payload: parallel get_merge_request + list_merge_request_diffs with identical args."""
        return [
            {
                "role": "assistant",
                "function_call": legacy_function_call("get_merge_request", MR_ARGS),
                "tool_calls": [
                    client_tool_call(
                        index=0,
                        name="get_merge_request",
                        arguments=MR_ARGS,
                        tool_call_id="call_1",
                    )
                ],
            },
            {
                "role": "assistant",
                "function_call": legacy_function_call(
                    "list_merge_request_diffs", MR_ARGS
                ),
                "tool_calls": [
                    client_tool_call(
                        index=1,
                        name="list_merge_request_diffs",
                        arguments=MR_ARGS,
                        tool_call_id="call_2",
                    )
                ],
            },
        ]

    def test_merged_chunks_carry_no_function_call(self, parallel_tool_call_deltas):
        merged = _merge_deltas(parallel_tool_call_deltas)

        assert "function_call" not in merged.additional_kwargs
        assert [(tc["name"], tc["args"]) for tc in merged.tool_calls] == [
            ("get_merge_request", {"merge_request_iid": 720, "project_id": "63055015"}),
            (
                "list_merge_request_diffs",
                {"merge_request_iid": 720, "project_id": "63055015"},
            ),
        ]

    def test_regression_3238_message_dict_has_no_concatenated_function_call(
        self, parallel_tool_call_deltas
    ):
        merged = _merge_deltas(parallel_tool_call_deltas)
        message = AIMessage(
            content=merged.content,
            additional_kwargs=merged.additional_kwargs,
            tool_calls=merged.tool_calls,
        )

        result = _convert_message_to_dict(message)

        assert "function_call" not in result
        assert [tc["function"]["name"] for tc in result["tool_calls"]] == [
            "get_merge_request",
            "list_merge_request_diffs",
        ]
        for tc in result["tool_calls"]:
            assert json.loads(tc["function"]["arguments"]) == json.loads(MR_ARGS)

    @pytest.mark.parametrize(
        "delta",
        [
            {"function_call": legacy_function_call("get_issue", '{"id": 5}')},
            Delta(
                role="assistant",
                content="",
                function_call=legacy_function_call("get_issue", '{"id": 5}'),
            ),
        ],
        ids=["dict", "delta_object"],
    )
    def test_function_call_only_delta_keeps_function_call(self, delta):
        merged = _merge_deltas([delta])

        assert merged.additional_kwargs["function_call"] == legacy_function_call(
            "get_issue", '{"id": 5}'
        )

    @pytest.mark.parametrize(
        ("delta", "expect_function_call"),
        [
            (
                {
                    "function_call": legacy_function_call("get_issue", '{"id": 5}'),
                    "reasoning_content": "Thinking...",
                },
                True,
            ),
            (
                {
                    "function_call": legacy_function_call("get_issue", '{"id": 5}'),
                    "reasoning_content": "Thinking...",
                    "tool_calls": [client_tool_call(arguments='{"id": 5}')],
                },
                False,
            ),
        ],
        ids=["function_call_only", "with_tool_calls"],
    )
    def test_reasoning_content_preserved_alongside_function_call(
        self, delta, expect_function_call
    ):
        merged = _merge_deltas([delta])

        assert merged.additional_kwargs["reasoning_content"] == "Thinking..."
        assert ("function_call" in merged.additional_kwargs) is expect_function_call

    @pytest.mark.parametrize(
        "message",
        [
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": legacy_function_call(
                        "get_merge_requestlist_merge_request_diffs", MR_ARGS + MR_ARGS
                    )
                },
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_merge_request",
                        "args": {"merge_request_iid": 720},
                    }
                ],
            ),
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": legacy_function_call(
                        "get_merge_requestlist_merge_request_diffs", MR_ARGS + MR_ARGS
                    ),
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call_1",
                            "function": {
                                "name": "get_merge_request",
                                "arguments": '{"merge_request_iid": 720}',
                            },
                        }
                    ],
                },
            ),
        ],
        ids=["message_tool_calls", "additional_kwargs_tool_calls"],
    )
    def test_convert_message_to_dict_omits_function_call_with_tool_calls(self, message):
        result = _convert_message_to_dict(message)

        assert "function_call" not in result
        assert result["tool_calls"] == [
            {
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "get_merge_request",
                    "arguments": '{"merge_request_iid": 720}',
                },
            }
        ]

    def test_legacy_function_call_only_message_round_trips(self):
        function_call = legacy_function_call("get_issue", '{"id": 5}')
        message = _convert_dict_to_message(
            {"role": "assistant", "content": "", "function_call": function_call}
        )

        result = _convert_message_to_dict(message)

        assert result["function_call"] == function_call
        assert "tool_calls" not in result


def streaming_chunk(delta, finish_reason=None):
    return {
        "choices": [{"delta": delta, "finish_reason": finish_reason, "index": 0}],
        "usage": {},
    }


class TestStreamStateIsolation:
    """The server-tool index set must not outlive a single stream."""

    @staticmethod
    def _stream_with_server_tool_at_index_1():
        return [
            streaming_chunk({"tool_calls": [server_tool_call(index=1)]}),
            streaming_chunk({"tool_calls": [continuation_chunk(1, '{"query":"x"}')]}),
            streaming_chunk({}, finish_reason="stop"),
        ]

    @staticmethod
    def _stream_with_client_tool_at_index_1():
        return [
            streaming_chunk({"tool_calls": [client_tool_call(index=1)]}),
            streaming_chunk({"tool_calls": [continuation_chunk(1, '{"id":5}')]}),
            streaming_chunk({}, finish_reason="stop"),
        ]

    @pytest.mark.asyncio
    async def test_astream_does_not_leak_indices_between_streams(self):
        streams = [
            self._stream_with_server_tool_at_index_1(),
            self._stream_with_client_tool_at_index_1(),
        ]

        async def fake_acompletion(*_args, **_kwargs):
            async def generator():
                for chunk in streams.pop(0):
                    yield chunk

            return generator()

        chat = _LChatLiteLLM(model="claude-sonnet-4-6")

        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(side_effect=fake_acompletion),
        ):
            merged_messages = []
            for _ in range(2):
                merged = None
                async for generation in chat._astream(messages=[]):
                    merged = (
                        generation.message
                        if merged is None
                        else merged + generation.message
                    )
                merged_messages.append(merged)

        server_stream, client_stream = merged_messages

        assert server_stream.tool_calls == []
        # Same index as the dropped server call, but a genuine client call.
        assert [call["name"] for call in client_stream.tool_calls] == ["get_issue"]
        assert client_stream.tool_calls[0]["args"] == {"id": 5}

    def test_sync_stream_does_not_leak_indices_between_streams(self):
        streams = [
            self._stream_with_server_tool_at_index_1(),
            self._stream_with_client_tool_at_index_1(),
        ]

        def fake_completion(*_args, **_kwargs):
            return iter(streams.pop(0))

        chat = _LChatLiteLLM(model="claude-sonnet-4-6")

        with patch.object(
            _LChatLiteLLM,
            "completion_with_retry",
            side_effect=fake_completion,
        ):
            merged_messages = []
            for _ in range(2):
                merged = None
                for generation in chat._stream(messages=[]):
                    merged = (
                        generation.message
                        if merged is None
                        else merged + generation.message
                    )
                merged_messages.append(merged)

        server_stream, client_stream = merged_messages

        assert server_stream.tool_calls == []
        assert [call["name"] for call in client_stream.tool_calls] == ["get_issue"]
        assert client_stream.tool_calls[0]["args"] == {"id": 5}


class TestReasoningEffort:
    def test_merges_reasoning_effort_into_model_kwargs(self):
        model = ChatLiteLLM(model="gpt-oss", reasoning_effort="low")

        assert model.model_kwargs["reasoning_effort"] == "low"
        assert model.model_kwargs["allowed_openai_params"] == ["reasoning_effort"]

    def test_no_reasoning_effort_leaves_model_kwargs_untouched(self):
        model = ChatLiteLLM(model="gpt-oss")

        assert "reasoning_effort" not in model.model_kwargs
        assert "allowed_openai_params" not in model.model_kwargs

    def test_preserves_existing_allowed_openai_params(self):
        model = ChatLiteLLM(
            model="gpt-oss",
            reasoning_effort="low",
            model_kwargs={"allowed_openai_params": ["foo"]},
        )

        assert model.model_kwargs["allowed_openai_params"] == [
            "foo",
            "reasoning_effort",
        ]

    @pytest.mark.parametrize(
        ("model_name", "custom_llm_provider"),
        [
            ("claude-sonnet-5-5", "vertex_ai"),
            ("bedrock/global.anthropic.claude-sonnet-5-5", "bedrock"),
        ],
    )
    def test_does_not_allow_param_through_when_litellm_maps_it(
        self, model_name: str, custom_llm_provider: str
    ):
        """Anthropic providers map `reasoning_effort` to `output_config`; allowing the raw key through as well makes the
        API reject it as an extra input."""
        model = ChatLiteLLM(
            model=model_name,
            custom_llm_provider=custom_llm_provider,
            reasoning_effort="xhigh",
        )

        assert model.model_kwargs["reasoning_effort"] == "xhigh"
        assert "allowed_openai_params" not in model.model_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("level", ["low", "max"])
    @pytest.mark.parametrize("bound_per_call", [True, False])
    async def test_ergo_effort_becomes_the_converse_reasoning_block(
        self, level: str, bound_per_call: bool
    ):
        """A prompt binds the effort per call, and the class also takes it as a field.

        The pinned litellm would send either as Anthropic `thinking`.
        """
        model = ChatLiteLLM(
            model="bedrock/global.amazon.ergo-1.0",
            custom_llm_provider="bedrock",
            reasoning_effort=None if bound_per_call else level,
        )
        chat = model.bind(reasoning_effort=level) if bound_per_call else model

        with patch.object(
            _LChatLiteLLM,
            "acompletion_with_retry",
            new=AsyncMock(return_value=TestNonStreamedModelName._response()),
        ) as super_call:
            await chat.ainvoke("hi")

        sent = super_call.call_args.kwargs
        assert sent["reasoning"] == {"effort": level}
        assert "reasoning_effort" not in sent

    def test_other_bedrock_models_keep_reasoning_effort(self):
        kwargs = {
            "model": "bedrock/global.anthropic.claude-sonnet-5-5",
            "custom_llm_provider": "bedrock",
            "reasoning_effort": "high",
        }

        _send_converse_reasoning_block(kwargs)

        assert kwargs["reasoning_effort"] == "high"
        assert "reasoning" not in kwargs

    def test_ergo_effort_reaches_converse_as_reasoning_effort(self):
        kwargs = {
            "model": "bedrock/global.amazon.ergo-1.0",
            "custom_llm_provider": "bedrock",
            "reasoning_effort": "low",
        }
        _send_converse_reasoning_block(kwargs)
        optional_params = litellm.utils.get_optional_params(
            model="global.amazon.ergo-1.0",
            custom_llm_provider="bedrock",
            reasoning=kwargs["reasoning"],
        )
        request = litellm.AmazonConverseConfig()._transform_request(
            model="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        fields = request["additionalModelRequestFields"]
        assert fields["reasoning"] == {"effort": "low"}
        assert "thinking" not in fields

    def test_allows_param_through_when_litellm_cannot_resolve_the_model(self):
        _litellm_maps_reasoning_effort.cache_clear()
        with (
            patch(
                "ai_gateway.models.v2.chat_litellm.litellm.get_supported_openai_params",
                side_effect=ValueError("unknown provider"),
            ),
            capture_logs() as logs,
        ):
            model = ChatLiteLLM(model="some-model", reasoning_effort="low")

        assert model.model_kwargs["allowed_openai_params"] == ["reasoning_effort"]
        assert [entry["log_level"] for entry in logs] == ["warning"]
        assert logs[0]["model"] == "some-model"


class TestNonStreamedModelName:
    """The non-streamed result names the model the request was sent with, as the streamed path does."""

    @staticmethod
    def _response():
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        }

    @pytest.mark.parametrize(
        ("init_kwargs", "request_kwargs", "expected_model"),
        [
            ({"model": "constructor-model"}, {}, "constructor-model"),
            (
                {"model": "constructor-model", "model_name": "named-model"},
                {},
                "named-model",
            ),
            ({}, {"model": "request-model"}, "request-model"),
            (
                {"model": "constructor-model", "model_name": "named-model"},
                {"model": "request-model"},
                "request-model",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_agenerate_names_the_requested_model(
        self, init_kwargs, request_kwargs, expected_model
    ):
        chat = ChatLiteLLM(custom_llm_provider="openai", **init_kwargs)

        with patch(
            "ai_gateway.vendor.langchain_litellm.litellm.ChatLiteLLM.acompletion_with_retry",
            new=AsyncMock(return_value=self._response()),
        ):
            result = await chat._agenerate(
                messages=[HumanMessage(content="Hello")], **request_kwargs
            )

        message = result.generations[0].message
        assert message.response_metadata["model_name"] == expected_model
        assert result.llm_output["model"] == expected_model

    @pytest.mark.parametrize(
        ("init_kwargs", "request_kwargs", "expected_model"),
        [
            ({"model": "constructor-model"}, {}, "constructor-model"),
            ({}, {"model": "request-model"}, "request-model"),
        ],
    )
    def test_generate_names_the_requested_model(
        self, init_kwargs, request_kwargs, expected_model
    ):
        chat = ChatLiteLLM(custom_llm_provider="openai", **init_kwargs)

        with patch(
            "ai_gateway.vendor.langchain_litellm.litellm.ChatLiteLLM.completion_with_retry",
            new=lambda *_args, **_kwargs: self._response(),
        ):
            result = chat._generate(
                messages=[HumanMessage(content="Hello")], **request_kwargs
            )

        message = result.generations[0].message
        assert message.response_metadata["model_name"] == expected_model
        assert result.llm_output["model"] == expected_model

    @pytest.mark.asyncio
    async def test_usage_is_keyed_by_the_requested_model(self):
        chat = ChatLiteLLM(custom_llm_provider="openai")

        with patch(
            "ai_gateway.vendor.langchain_litellm.litellm.ChatLiteLLM.acompletion_with_retry",
            new=AsyncMock(return_value=self._response()),
        ):
            with get_usage_metadata_callback() as usage_callback:
                await chat.ainvoke(
                    [HumanMessage(content="Hello")], model="request-model", stream=False
                )

        assert usage_callback.usage_metadata == {
            "request-model": UsageMetadata(
                input_tokens=7, output_tokens=3, total_tokens=10
            )
        }

    @pytest.mark.parametrize(
        ("init_kwargs", "expected_model"),
        [
            ({"model": "constructor-model"}, "constructor-model"),
            (
                {"model": "constructor-model", "model_name": "named-model"},
                "named-model",
            ),
        ],
    )
    def test_create_chat_result_without_params_falls_back_to_the_instance_model(
        self, init_kwargs, expected_model
    ):
        chat = ChatLiteLLM(custom_llm_provider="openai", **init_kwargs)

        result = chat._create_chat_result(self._response())

        assert (
            result.generations[0].message.response_metadata["model_name"]
            == expected_model
        )
        assert result.llm_output["model"] == expected_model

    def test_create_chat_result_falls_back_when_the_request_model_is_empty(self):
        chat = ChatLiteLLM(
            model="constructor-model",
            model_name="named-model",
            custom_llm_provider="openai",
        )

        result = chat._create_chat_result(self._response(), {"model": None})

        assert (
            result.generations[0].message.response_metadata["model_name"]
            == "named-model"
        )
        assert result.llm_output["model"] == "named-model"


@tool
def _dummy_tool(x: int) -> int:
    """Return x."""
    return x


class TestBindToolsToolChoice:
    @pytest.mark.parametrize(
        ("model", "custom_llm_provider", "tool_choice", "expected"),
        [
            # Self-hosted: the provider comes from the identifier, the model is the family placeholder.
            ("gpt", "openai", "any", "required"),
            ("gpt", "custom_openai", "any", "required"),
            ("gpt", "azure", "any", "required"),
            ("gpt", "bedrock", "any", "required"),
            ("gpt", "bedrock_mantle", "any", "required"),
            ("gpt", "hosted_vllm", "any", "required"),
            ("llama3", "custom_openai", "any", "required"),
            # GitLab-managed: the provider is the prefix of the model name.
            ("bedrock/global.anthropic.claude-opus-4-8", None, "any", "required"),
            ("bedrock_mantle/openai.gpt-5.6-luna", "bedrock_mantle", "any", "required"),
            # Fallback: families without params.model default to gpt-3.5-turbo.
            ("gpt-3.5-turbo", "vertex_ai", "any", "required"),
            ("gpt-3.5-turbo", "anthropic", "any", "required"),
            # Providers outside the allowlist keep "any".
            ("claude-opus-5-5", "vertex_ai", "any", "any"),
            ("claude-sonnet-4-5", "anthropic", "any", "any"),
            ("accounts/fireworks/models/kimi-k3", "fireworks_ai", "any", "any"),
            # LiteLLM cannot resolve a provider.
            ("gpt", None, "any", "any"),
            # Only "any" and bools change.
            ("gpt", "openai", True, "required"),
            ("gpt", "vertex_ai", True, "any"),
            ("gpt", "openai", "auto", "auto"),
            ("gpt", "openai", "required", "required"),
            ("gpt", "openai", "none", "none"),
        ],
    )
    def test_tool_choice(
        self,
        model: str,
        custom_llm_provider: str | None,
        tool_choice: str | bool,
        expected: str,
    ):
        chat = ChatLiteLLM(model=model, custom_llm_provider=custom_llm_provider)

        bound = cast(
            RunnableBinding, chat.bind_tools([_dummy_tool], tool_choice=tool_choice)
        )

        assert bound.kwargs["tool_choice"] == expected
