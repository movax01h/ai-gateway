"""This file is based on code from the langchain-litellm project
https://github.com/Akshay-Dongare/langchain-litellm/

Copyright (c) 2024 LangChain, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Wrapper around LiteLLM's model I/O library.
"""

from __future__ import annotations

import json
import logging
from operator import itemgetter
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
    cast,
    override,
)

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    agenerate_from_stream,
    generate_from_stream,
)
from langchain_core.language_models.llms import create_base_retry_decorator
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    BaseMessageChunk,
    ChatMessage,
    ChatMessageChunk,
    FunctionMessage,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    SystemMessage,
    SystemMessageChunk,
    ToolCall,
    ToolCallChunk,
    ToolMessage,
)
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.output_parsers import (
    JsonOutputKeyToolsParser,
    JsonOutputParser,
    PydanticOutputParser,
    PydanticToolsParser,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils import get_from_dict_or_env
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.utils.pydantic import TypeBaseModel, is_basemodel_subclass
import litellm
from litellm.types.utils import Delta
from litellm.utils import get_valid_models
from pydantic import BaseModel, Field, model_validator
from typing_extensions import is_typeddict

from ai_gateway.config import ConfigBedrockGuardrail
from ai_gateway.models.fireworks_retry import (
    DEFAULT_FIREWORKS_ERRORS,
    create_fireworks_retry_decorator,
)
from ai_gateway.models.guardrails import bedrock_guardrail_params

logger = logging.getLogger(__name__)


class ChatLiteLLMException(Exception):
    """Error with the `LiteLLM I/O` library."""


def _create_retry_decorator(
    llm: ChatLiteLLM,
    run_manager: Optional[
        Union[AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun]
    ] = None,
) -> Callable[[Any], Any]:
    """Returns a tenacity retry decorator, preconfigured to handle PaLM exceptions."""
    import litellm

    errors = [
        litellm.Timeout,
        litellm.APIError,
        litellm.APIConnectionError,
        litellm.RateLimitError,
    ]
    # As of langchain-core 1.2.11, when the `ChatLiteLLM` class is used (i.e. `model_class_provider` is `litellm`),
    # `max_retries` is passed to `tenacity.stop.stop_after_attempt` via `create_base_retry_decorator`.
    # Meaning, this argument actually works as "max attempts" hence increasing the count by 1
    # to consolidate the semantic meaning of `max_retries` in model config files.
    #
    # NOTE: This is not the case when the anthropic official client is used (i.e. `model_class_provider` is `anthropic`),
    # that the `max_retries` works as expected. e.g. setting max_retries=1 in model config performs one retry after the initial request failure.
    actual_max_retries = llm.max_retries + 1
    return create_base_retry_decorator(
        error_types=errors, max_retries=actual_max_retries, run_manager=run_manager
    )


def _create_fireworks_retry_decorator(
    llm: ChatLiteLLM,
    run_manager: Optional[
        Union[AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun]
    ] = None,
) -> Callable[[Any], Any]:
    """Returns a tenacity retry decorator with exponential backoff for Fireworks 503 errors."""
    return create_fireworks_retry_decorator(
        logger,
        error_types=DEFAULT_FIREWORKS_ERRORS,
    )


# Tool calls with IDs prefixed `srvtoolu_` were already executed server-side
# (e.g. web_search). LiteLLM merges them with client-side `toolu_` calls
# into one `tool_calls` list, so we filter by prefix to avoid re-dispatching.
_SERVER_TOOL_USE_ID_PREFIX = "srvtoolu_"


def _tool_call_getter(tc: Any) -> Callable[..., Any]:
    return tc.get if isinstance(tc, dict) else lambda a, d=None: getattr(tc, a, d)


def _is_server_tool_call_id(tool_call_id: Any) -> bool:
    return isinstance(tool_call_id, str) and tool_call_id.startswith(
        _SERVER_TOOL_USE_ID_PREFIX
    )


def _server_tool_use_block(tool_call_id: str, name: Any, arguments: Any) -> dict:
    try:
        tool_input = json.loads(arguments) if arguments else {}
    except (json.JSONDecodeError, TypeError):
        tool_input = {}
    return {
        "type": "server_tool_use",
        "id": tool_call_id,
        "name": name or "web_search",
        "input": tool_input if isinstance(tool_input, dict) else {},
    }


def _web_search_results(provider_specific_fields: Any) -> List[dict]:
    if not isinstance(provider_specific_fields, dict):
        return []
    results = provider_specific_fields.get("web_search_results")
    return [r for r in results if isinstance(r, dict)] if results else []


def _split_server_tool_calls(
    raw_tool_calls: Sequence[Any],
) -> Tuple[List[Any], List[dict]]:
    """Partition into client-dispatchable calls and Anthropic `server_tool_use` blocks."""
    client_tool_calls: List[Any] = []
    server_blocks: List[dict] = []

    for tc in raw_tool_calls:
        _get = _tool_call_getter(tc)
        tool_call_id = _get("id")
        if not _is_server_tool_call_id(tool_call_id):
            client_tool_calls.append(tc)
            continue
        function = _get("function") or {}
        _fget = _tool_call_getter(function)
        server_blocks.append(
            _server_tool_use_block(tool_call_id, _fget("name"), _fget("arguments"))
        )

    return client_tool_calls, server_blocks


def _server_tool_content(
    text: Any, server_blocks: List[dict], results: List[dict]
) -> Any:
    """Anthropic's `(call, result)` pairs ahead of the text; LiteLLM concatenates all text, so the true position of each
    call within it is already lost."""
    if not server_blocks:
        return text

    results_by_use_id = {r["tool_use_id"]: r for r in results if r.get("tool_use_id")}
    content: List[Any] = []
    for block in server_blocks:
        result = results_by_use_id.get(block["id"])
        if result is None:
            logger.warning("dropping server tool call without a result: %s", block["id"])
            continue
        content.extend((block, result))
    if not content:
        return text
    if text:
        content.append({"type": "text", "text": text})
    return content


class _ServerToolStream:
    """Per-stream state: server calls arrive as tool-call chunks whose arguments are
    split across deltas, and their results repeat in full on every later chunk."""

    def __init__(self) -> None:
        self._calls: Dict[int, dict] = {}
        self._emitted: set[str] = set()

    def split_tool_calls(self, raw_tool_calls: Sequence[Any]) -> List[Any]:
        """Accumulate server calls into this stream's state, return the client ones."""
        client_tool_calls: List[Any] = []

        for tc in raw_tool_calls:
            _get = _tool_call_getter(tc)
            tool_call_id = _get("id")
            index = _get("index")
            known = isinstance(index, int) and index in self._calls

            if not (_is_server_tool_call_id(tool_call_id) or known):
                client_tool_calls.append(tc)
                continue
            if not isinstance(index, int):
                continue

            # Continuation chunks carry no id and only a slice of the arguments.
            call = self._calls.setdefault(index, {"id": tool_call_id, "arguments": ""})
            function = _get("function") or {}
            _fget = _tool_call_getter(function)
            if not call.get("name"):
                call["name"] = _fget("name")
            call["arguments"] += _fget("arguments") or ""

        return client_tool_calls

    def content_blocks(self, provider_specific_fields: Any) -> List[dict]:
        """Emit each `(call, result)` pair once, as soon as its result shows up."""
        results_by_use_id = {
            r["tool_use_id"]: r
            for r in _web_search_results(provider_specific_fields)
            if r.get("tool_use_id")
        }
        blocks: List[dict] = []

        for call in self._calls.values():
            tool_call_id = call["id"]
            result = results_by_use_id.get(tool_call_id)
            if result is None or tool_call_id in self._emitted:
                continue
            self._emitted.add(tool_call_id)
            blocks.append(
                _server_tool_use_block(
                    tool_call_id, call.get("name"), call["arguments"]
                )
            )
            blocks.append(result)

        return blocks


def _convert_dict_to_message(_dict: Mapping[str, Any]) -> BaseMessage:
    role = _dict["role"]
    if role == "user":
        return HumanMessage(content=_dict["content"])
    elif role == "assistant":
        # Fix for azure
        # Also OpenAI returns None for tool invocations
        content = _dict.get("content", "") or ""

        additional_kwargs: Dict[str, Any] = {}
        if _dict.get("function_call"):
            additional_kwargs["function_call"] = dict(_dict["function_call"])

        client_tool_calls, server_blocks = _split_server_tool_calls(
            _dict.get("tool_calls") or []
        )
        if client_tool_calls:
            additional_kwargs["tool_calls"] = client_tool_calls

        content = _server_tool_content(
            content,
            server_blocks,
            _web_search_results(_dict.get("provider_specific_fields")),
        )

        # Preserve reasoning_content so it survives the inbound (non-streaming)
        # conversion and remains available for subsequent turns.  Providers such
        # as Fireworks, Moonshot, and MiniMax require the field to be echoed back
        # in multi-turn requests; dropping it here would prevent round-tripping.
        if _dict.get("reasoning_content"):
            additional_kwargs["reasoning_content"] = _dict["reasoning_content"]

        return AIMessage(content=content, additional_kwargs=additional_kwargs)
    elif role == "system":
        return SystemMessage(content=_dict["content"])
    elif role == "function":
        return FunctionMessage(content=_dict["content"], name=_dict["name"])
    elif role == "tool":
        return ToolMessage(content=_dict["content"], tool_call_id=_dict["tool_call_id"])
    else:
        return ChatMessage(content=_dict["content"], role=role)


def _convert_delta_to_message_chunk(
    delta: Union[Delta, Dict[str, Any]],
    default_class: Type[BaseMessageChunk],
    server_tools: _ServerToolStream,
) -> BaseMessageChunk:
    # Handle both Delta objects and dicts
    if isinstance(delta, dict):
        role = delta.get("role")
        content = delta.get("content") or ""
        function_call = delta.get("function_call")
        raw_tool_calls = delta.get("tool_calls")
        reasoning_content = delta.get("reasoning_content")
        provider_specific_fields = delta.get("provider_specific_fields")
    else:
        role = delta.role
        content = delta.content or ""
        function_call = delta.function_call
        raw_tool_calls = delta.tool_calls
        reasoning_content = getattr(delta, "reasoning_content", None)
        provider_specific_fields = getattr(delta, "provider_specific_fields", None)

    additional_kwargs: Dict[str, Any] = {}
    # Diverges from upstream: LiteLLM streams a legacy `function_call` delta
    # alongside `tool_calls`. LangChain merges `additional_kwargs` by string
    # concatenation, so parallel tool calls yield a corrupted `function_call`
    # (concatenated names and `{...}{...}` arguments) that Vertex rejects with
    # "Extra data" when it is echoed back. `tool_calls` are merged correctly by
    # index, so only keep `function_call` for legacy function_call-only deltas.
    # https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/3211
    if function_call and not raw_tool_calls:
        additional_kwargs["function_call"] = dict(function_call)
    # The hasattr check is necessary because litellm explicitly deletes the
    # `reasoning_content` attribute when it is absent to comply with the OpenAI API.
    # This ensures that the code gracefully handles cases where the attribute is
    # missing, avoiding potential errors or non-compliance with the API.
    if reasoning_content:
        additional_kwargs["reasoning_content"] = reasoning_content

    raw_tool_calls = server_tools.split_tool_calls(raw_tool_calls or [])
    blocks = server_tools.content_blocks(provider_specific_fields)
    if blocks:
        # Text deltas stay bare strings; the merged list keeps both in order.
        content = [*blocks, content] if content else blocks

    tool_call_chunks = []
    if raw_tool_calls:
        additional_kwargs["tool_calls"] = raw_tool_calls
        try:
            tool_call_chunks = [
                ToolCallChunk(
                    name=(
                        rtc["function"]["name"]
                        if isinstance(rtc, dict)
                        else rtc.function.name
                    ),
                    args=(
                        rtc["function"]["arguments"]
                        if isinstance(rtc, dict)
                        else rtc.function.arguments
                    ),
                    id=rtc["id"] if isinstance(rtc, dict) else rtc.id,
                    index=rtc["index"] if isinstance(rtc, dict) else rtc.index,
                )
                for rtc in raw_tool_calls
            ]
        except KeyError:
            pass

    if role == "user" or default_class == HumanMessageChunk:
        return HumanMessageChunk(content=content)
    elif role == "assistant" or default_class == AIMessageChunk:
        return AIMessageChunk(
            content=content,
            additional_kwargs=additional_kwargs,
            tool_call_chunks=tool_call_chunks,
        )
    elif role == "system" or default_class == SystemMessageChunk:
        return SystemMessageChunk(content=content)
    elif role == "function" or default_class == FunctionMessageChunk:
        if isinstance(delta, dict):
            func_args = function_call.get("arguments", "") if function_call else ""
            func_name = function_call.get("name", "") if function_call else ""
        else:
            func_args = delta.function_call.arguments if delta.function_call else ""
            func_name = delta.function_call.name if delta.function_call else ""
        return FunctionMessageChunk(content=func_args, name=func_name)
    elif role or default_class == ChatMessageChunk:
        return ChatMessageChunk(content=content, role=role)  # type: ignore[arg-type]
    else:
        return default_class(content=content)  # type: ignore[call-arg]


def _lc_tool_call_to_openai_tool_call(tool_call: ToolCall) -> dict:
    return {
        "type": "function",
        "id": tool_call["id"],
        "function": {
            "name": tool_call["name"],
            "arguments": json.dumps(tool_call["args"]),
        },
    }


def _convert_message_to_dict(message: BaseMessage) -> dict:
    message_dict: Dict[str, Any] = {"content": message.content}
    if isinstance(message, ChatMessage):
        message_dict["role"] = message.role
    elif isinstance(message, HumanMessage):
        message_dict["role"] = "user"
    elif isinstance(message, AIMessage):
        message_dict["role"] = "assistant"
        # Diverges from upstream: never echo `function_call` next to tool calls.
        # Checkpoints saved before the streaming fix may hold a `function_call`
        # corrupted by chunk concatenation, which Vertex rejects (see #3211).
        has_tool_calls = bool(
            message.tool_calls or message.additional_kwargs.get("tool_calls")
        )
        if "function_call" in message.additional_kwargs and not has_tool_calls:
            message_dict["function_call"] = message.additional_kwargs["function_call"]
        if message.tool_calls:
            message_dict["tool_calls"] = [
                _lc_tool_call_to_openai_tool_call(tc) for tc in message.tool_calls
            ]
        elif "tool_calls" in message.additional_kwargs:
            message_dict["tool_calls"] = message.additional_kwargs["tool_calls"]
        # Echo reasoning_content back for providers that require it in multi-turn
        # tool loops (Fireworks, Moonshot, MiniMax; DeepSeek-style APIs 400
        # without it). LiteLLM also fills the field from `reasoning` (Groq) and
        # `<think>` tags, and some endpoints (Groq) reject it, so the
        # v2 ChatLiteLLM removes it for those providers in
        # `drop_unsupported_reasoning_content`. Truthiness check mirrors the
        # inbound paths, which only store non-empty values.
        if message.additional_kwargs.get("reasoning_content"):
            message_dict["reasoning_content"] = message.additional_kwargs[
                "reasoning_content"
            ]
    elif isinstance(message, SystemMessage):
        message_dict["role"] = "system"
    elif isinstance(message, FunctionMessage):
        message_dict["role"] = "function"
        message_dict["name"] = message.name
    elif isinstance(message, ToolMessage):
        message_dict["role"] = "tool"
        message_dict["tool_call_id"] = message.tool_call_id
    else:
        raise ValueError(f"Got unknown type {message}")
    if "name" in message.additional_kwargs:
        message_dict["name"] = message.additional_kwargs["name"]
    return message_dict


_OPENAI_MODELS = get_valid_models(custom_llm_provider="openai")

# Providers where litellm maps "required" but mishandles "any": it passes "any" to an
# endpoint that rejects it (OpenAI-compatible), or rejects or drops it (Bedrock).
# vertex_ai and anthropic stay out: litellm drops "any" for Claude there, and "required"
# would break Claude models that reject forced tool use, which work today. Gemini on
# vertex_ai rejects "any" and relies on the gpt-3.5-turbo name fallback below.
TOOL_CHOICE_REQUIRED_PROVIDERS = frozenset(
    {"openai", "custom_openai", "azure", "bedrock", "bedrock_mantle", "hosted_vllm"}
)


def adjust_tool_choice(
    tool_choice: Any, model: Optional[str], custom_llm_provider: Optional[str]
) -> Any:
    """Map "any" to "required" where litellm mishandles "any".

    Self-hosted families set the model to a family placeholder (`gpt`, `llama3`, ...)
    or to the default `gpt-3.5-turbo` (general, claude_3, gemini). The name check
    keeps "required" for the default (Vertex Gemini rejects "any"). The provider
    rule covers the rest.

    Args:
        tool_choice: The tool_choice value to bind.
        model: The model name, which may be a self-hosted family placeholder such as `gpt`.
        custom_llm_provider: The LiteLLM provider, if one was set explicitly.

    Returns:
        "required" when tool_choice is "any" and the model name is an OpenAI or Azure
        name, or the provider is in TOOL_CHOICE_REQUIRED_PROVIDERS. Otherwise
        tool_choice unchanged, including when LiteLLM cannot resolve the provider.
    """
    if tool_choice != "any" or not model:
        return tool_choice
    if "azure" in model or model in _OPENAI_MODELS:
        return "required"
    try:
        _, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=custom_llm_provider
        )
    except litellm.exceptions.BadRequestError:
        return tool_choice
    return "required" if provider in TOOL_CHOICE_REQUIRED_PROVIDERS else tool_choice


class ChatLiteLLM(BaseChatModel):
    """Chat model that uses the LiteLLM API."""

    client: Any = None  #: :meta private:
    model: str = "gpt-3.5-turbo"
    model_name: Optional[str] = None
    stream_options: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {"include_usage": True}
    )
    """Model name to use."""
    openai_api_key: Optional[str] = None
    azure_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    replicate_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    api_key: Optional[str] = None
    streaming: bool = False
    api_base: Optional[str] = None
    organization: Optional[str] = None
    custom_llm_provider: Optional[str] = None
    extra_headers: Optional[Dict[str, str]] = None
    request_timeout: Optional[Union[float, Tuple[float, float]]] = None
    temperature: Optional[float] = None
    """Run inference with this temperature.

    Must be in the closed interval [0.0, 2.0].
    """
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Holds any model parameters valid for API call not explicitly specified."""
    top_p: Optional[float] = None
    """Decode using nucleus sampling: consider the smallest set of tokens whose
        probability sum is at least top_p. Must be in the closed interval [0.0, 1.0]."""
    top_k: Optional[int] = None
    """Decode using top-k sampling: consider the set of top_k most probable tokens.
        Must be positive."""
    n: Optional[int] = None
    """Number of chat completions to generate for each prompt.

    Note that the API may not return the full n completions if duplicates are generated.
    """
    max_tokens: Optional[int] = None

    max_retries: int = 1
    bedrock_guardrail_config: Optional[ConfigBedrockGuardrail] = None

    def _setup_fireworks_kwargs(self, kwargs: dict[str, Any]) -> None:
        """Setup Fireworks-specific kwargs including prompt caching, session affinity headers, and logprobs."""
        # Apply prompt caching control
        if kwargs.pop("using_cache", "True").lower() == "false":
            kwargs["prompt_cache_max_len"] = 0

        # Add session affinity header if conditions are met
        session_id = kwargs.pop("session_id", None)
        if session_id:
            if "extra_headers" not in kwargs:
                kwargs["extra_headers"] = {}
            kwargs["extra_headers"]["x-session-affinity"] = session_id

        # Add logprobs for Fireworks (matching LiteLlmTextGenModel behavior)
        kwargs["logprobs"] = 1

    def _apply_fireworks_setup_if_needed(self, kwargs: dict[str, Any]) -> None:
        """Apply Fireworks-specific setup if using Fireworks provider."""
        if self.custom_llm_provider == "fireworks_ai":
            self._setup_fireworks_kwargs(kwargs)

    def _extract_logprob_score(self, generation_info: dict) -> None:
        """Extract logprobs as score from generation info (matching LiteLlmTextGenModel behavior)."""
        if not generation_info:
            return

        # Check for logprobs directly in generation_info (non-streaming case)
        logprobs = generation_info.get("logprobs")

        if logprobs:
            token_logprobs = logprobs.get("token_logprobs")
            if token_logprobs and len(token_logprobs) > 0:
                # Use logprob of first token as score (matching LiteLlmTextGenModel behavior)
                score = token_logprobs[0]

                # Update the generation info with the score
                if "score" not in generation_info:
                    generation_info["score"] = score

    def _extract_fireworks_score(self, result: ChatResult) -> ChatResult:
        """Extract logprobs as score for Fireworks responses (matching LiteLlmTextGenModel behavior)."""
        if not result.generations:
            return result

        # Get the first generation
        generation = result.generations[0]

        # Extract logprobs as score if generation info exists
        if hasattr(generation, "generation_info") and generation.generation_info:
            self._extract_logprob_score(generation.generation_info)

        return result

    def _extract_fireworks_chunk_score(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """Extract logprobs as score for Fireworks streaming chunks (matching LiteLlmTextGenModel behavior)."""
        # Extract logprobs as score if available in chunk
        if "choices" in chunk and len(chunk["choices"]) > 0:
            choice = chunk["choices"][0]
            if "logprobs" in choice and choice["logprobs"]:
                # Store logprobs in a way that can be accessed later
                if "delta" not in choice:
                    choice["delta"] = {}
                # Note: This is a simplified version - actual implementation may vary
                # based on the structure of logprobs in streaming chunks
        return chunk

    @property
    def _default_params(self) -> Dict[str, Any]:
        """Get the default parameters for calling OpenAI API."""
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        params = {
            "model": set_model_value,
            # litellm ignores the deprecated `force_timeout` kwarg; only `timeout`
            # reaches the HTTP layer.
            "timeout": self.request_timeout,
            "max_tokens": self.max_tokens,
            "stream": self.streaming,
            "n": self.n,
            "temperature": self.temperature,
            "custom_llm_provider": self.custom_llm_provider,
            **self.model_kwargs,
        }
        params.update(
            bedrock_guardrail_params(
                self.custom_llm_provider, self.bedrock_guardrail_config
            )
        )
        return params

    @property
    def _client_params(self) -> Dict[str, Any]:
        """Get the parameters used for the openai client."""
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        self.client.api_base = self.api_base
        self.client.api_key = self.api_key
        for named_api_key in [
            "openai_api_key",
            "azure_api_key",
            "anthropic_api_key",
            "replicate_api_key",
            "cohere_api_key",
            "openrouter_api_key",
        ]:
            if api_key_value := getattr(self, named_api_key):
                setattr(
                    self.client,
                    named_api_key.replace("_api_key", "_key"),
                    api_key_value,
                )
        self.client.organization = self.organization
        creds: Dict[str, Any] = {
            "model": set_model_value,
            # `timeout` is provided by `_default_params` (merged below).
            "api_base": self.api_base,
        }
        # Forward any extra headers to the client and include in params
        if self.extra_headers is not None:
            # set attribute on client for runtime usage
            setattr(self.client, "extra_headers", self.extra_headers)
            creds["extra_headers"] = self.extra_headers
        return {**self._default_params, **creds}

    def completion_with_retry(
        self, run_manager: Optional[CallbackManagerForLLMRun] = None, **kwargs: Any
    ) -> Any:
        """Use tenacity to retry the completion call."""
        retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        def _completion_with_retry(**kwargs: Any) -> Any:
            return self.client.completion(**kwargs)

        return _completion_with_retry(**kwargs)

    async def acompletion_with_retry(
        self, run_manager: Optional[AsyncCallbackManagerForLLMRun] = None, **kwargs: Any
    ) -> Any:
        """Use tenacity to retry the async completion call."""
        # Use Fireworks-specific retry decorator with exponential backoff for 503s
        if self.custom_llm_provider == "fireworks_ai":
            retry_decorator = _create_fireworks_retry_decorator(
                self, run_manager=run_manager
            )
            logger.debug(
                "Using Fireworks retry decorator with exponential backoff",
                extra={"provider": "fireworks_ai", "max_retries": self.max_retries},
            )
        else:
            retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        async def _completion_with_retry(**kwargs: Any) -> Any:
            return await self.client.acompletion(**kwargs)

        return await _completion_with_retry(**kwargs)

    @model_validator(mode="before")
    @classmethod
    def validate_environment(cls, values: Dict) -> Dict:
        """Validate api key, python package exists, temperature, top_p, and top_k."""
        try:
            import litellm
        except ImportError:
            raise ChatLiteLLMException(
                "Could not import litellm python package. "
                "Please install it with `pip install litellm`"
            )

        values["openai_api_key"] = get_from_dict_or_env(
            values, "openai_api_key", "OPENAI_API_KEY", default=""
        )
        values["azure_api_key"] = get_from_dict_or_env(
            values, "azure_api_key", "AZURE_API_KEY", default=""
        )
        values["anthropic_api_key"] = get_from_dict_or_env(
            values, "anthropic_api_key", "ANTHROPIC_API_KEY", default=""
        )
        values["replicate_api_key"] = get_from_dict_or_env(
            values, "replicate_api_key", "REPLICATE_API_KEY", default=""
        )
        values["openrouter_api_key"] = get_from_dict_or_env(
            values, "openrouter_api_key", "OPENROUTER_API_KEY", default=""
        )
        values["cohere_api_key"] = get_from_dict_or_env(
            values, "cohere_api_key", "COHERE_API_KEY", default=""
        )
        values["huggingface_api_key"] = get_from_dict_or_env(
            values, "huggingface_api_key", "HUGGINGFACE_API_KEY", default=""
        )
        values["together_ai_api_key"] = get_from_dict_or_env(
            values, "together_ai_api_key", "TOGETHERAI_API_KEY", default=""
        )
        values["client"] = litellm

        if (
            values.get("temperature") is not None
            and not 0 <= values["temperature"] <= 2
        ):
            raise ValueError("temperature must be in the range [0.0, 2.0]")

        if values.get("top_p") is not None and not 0 <= values["top_p"] <= 1:
            raise ValueError("top_p must be in the range [0.0, 1.0]")

        if values.get("top_k") is not None and values["top_k"] <= 0:
            raise ValueError("top_k must be positive")

        return values

    @override
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        stream: Optional[bool] = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._stream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return generate_from_stream(stream_iter)

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs}
        response = self.completion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        )
        return self._create_chat_result(response, params)

    def _create_chat_result(
        self, response: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None
    ) -> ChatResult:
        generations = []
        token_usage = response.get("usage", {})
        model_name = (params or {}).get("model") or self.model_name or self.model
        for res in response["choices"]:
            message = _convert_dict_to_message(res["message"])
            if isinstance(message, AIMessage):
                message.response_metadata = {"model_name": model_name}
                message.usage_metadata = _create_usage_metadata(token_usage)
            gen = ChatGeneration(
                message=message,
                generation_info=dict(
                    finish_reason=res.get("finish_reason"), logprobs=res.get("logprobs")
                ),
            )
            generations.append(gen)
        llm_output = {"token_usage": token_usage, "model": model_name}
        return ChatResult(generations=generations, llm_output=llm_output)

    def _create_message_dicts(
        self, messages: List[BaseMessage], stop: Optional[List[str]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        params = self._client_params
        if stop is not None:
            if "stop" in params:
                raise ValueError("`stop` found in both the input and default params.")
            params["stop"] = stop
        message_dicts = [_convert_message_to_dict(m) for m in messages]

        _add_mistral_params(self.custom_llm_provider, self.model, message_dicts, params)

        return message_dicts, params

    @override
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs, "stream": True}
        params["stream_options"] = self.stream_options
        default_chunk_class = AIMessageChunk
        server_tools = _ServerToolStream()
        for chunk in self.completion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            usage_metadata = None
            if not isinstance(chunk, dict):
                chunk = chunk.model_dump()
            if "usage" in chunk and chunk["usage"]:
                usage_metadata = _create_usage_metadata(chunk["usage"])
            if len(chunk["choices"]) == 0:
                continue
            delta = chunk["choices"][0]["delta"]
            chunk = _convert_delta_to_message_chunk(
                delta, default_chunk_class, server_tools
            )
            if usage_metadata and isinstance(chunk, AIMessageChunk):
                chunk.usage_metadata = usage_metadata

            default_chunk_class = chunk.__class__
            cg_chunk = ChatGenerationChunk(message=chunk)
            if run_manager:
                run_manager.on_llm_new_token(chunk.content, chunk=cg_chunk)
            yield cg_chunk

    @override
    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        # Always include usage metrics when streaming. See https://docs.litellm.ai/docs/completion/usage#streaming-usage
        # Respect other possible values that may have been passed.
        kwargs["stream_options"] = {
            **kwargs.get("stream_options", {}),
            "include_usage": True,
        }

        # Apply Fireworks-specific setup if using Fireworks provider
        self._apply_fireworks_setup_if_needed(kwargs)

        # We need to intercept the raw chunks to extract finish_reason before LangChain processes them
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs, "stream": True}

        default_chunk_class: Type[BaseMessageChunk] = AIMessageChunk
        added_model_name = False
        # Per-stream, never shared: continuation chunks carry no id, results repeat.
        server_tools = _ServerToolStream()
        async for raw_chunk in await self.acompletion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            if not isinstance(raw_chunk, dict):
                raw_chunk = raw_chunk.model_dump()
            if len(raw_chunk["choices"]) == 0:
                continue

            # Extract logprobs as score for Fireworks streaming chunks if available
            if self.custom_llm_provider == "fireworks_ai":
                raw_chunk = self._extract_fireworks_chunk_score(raw_chunk)

            # Extract finish_reason from the raw chunk BEFORE processing
            finish_reason = raw_chunk["choices"][0].get("finish_reason")

            delta = raw_chunk["choices"][0]["delta"]
            usage = raw_chunk.get("usage", {})
            chunk = _convert_delta_to_message_chunk(
                delta, default_chunk_class, server_tools
            )
            if isinstance(chunk, AIMessageChunk):
                if not added_model_name:
                    chunk.response_metadata = {
                        "model_name": params.get("model")
                        or self.model_name
                        or self.model
                    }
                    added_model_name = True

                # Add finish_reason to response_metadata
                # LiteLLM normalizes all provider responses to OpenAI format
                if finish_reason:
                    chunk.response_metadata["finish_reason"] = finish_reason

                # Diverges from upstream: keeps an Anthropic refusal's category, see
                # litellm_refusal_details_patch.py. `stop_reason` stays out so the
                # refusal still counts as `content_filter` and the agent can recover.
                provider_fields = delta.get("provider_specific_fields") or {}
                if provider_fields.get("stop_reason") == "refusal":
                    chunk.response_metadata["stop_details"] = provider_fields.get(
                        "stop_details"
                    )

                chunk.usage_metadata = _create_usage_metadata(usage)
            default_chunk_class = chunk.__class__
            cg_chunk = ChatGenerationChunk(message=chunk)
            if run_manager:
                # Extract string content for callback
                # Note: chunk.content can be str | list[str | dict[Any, Any]] per LangChain types,
                # but on_llm_new_token expects only str. The original LangChain code doesn't handle
                # this type mismatch. We explicitly handle both cases for type safety.
                content = chunk.content
                if isinstance(content, list):
                    # Handle list content by joining text parts
                    content = "".join(
                        item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in content
                    )
                await run_manager.on_llm_new_token(cast(str, content), chunk=cg_chunk)
            yield cg_chunk

    @override
    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        stream: Optional[bool] = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._astream(
                messages=messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return await agenerate_from_stream(stream_iter)

        # Apply Fireworks-specific setup if using Fireworks provider
        self._apply_fireworks_setup_if_needed(kwargs)

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs}
        if params.get("extra_headers"):
            logger.debug(
                "extra_headers being sent to LLM",
                extra={"extra_header_names": list(params["extra_headers"].keys())},
            )
        response = await self.acompletion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        )
        result = self._create_chat_result(response, params)

        # Extract logprobs as score for Fireworks (matching LiteLlmTextGenModel behavior)
        if self.custom_llm_provider == "fireworks_ai":
            result = self._extract_fireworks_score(result)

        return result

    @override
    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], Type[BaseModel], Callable, BaseTool]],
        tool_choice: Optional[
            Union[dict, str, Literal["auto", "none", "required", "any"], bool]
        ] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tool-like objects to this chat model.

        LiteLLM expects tools argument in OpenAI format.

        Args:
            tools: A list of tool definitions to bind to this chat model.
                Can be  a dictionary, pydantic model, callable, or BaseTool. Pydantic
                models, callables, and BaseTools will be automatically converted to
                their schema dictionary representation.
            tool_choice: Which tool to require the model to call. Options are:
                - str of the form ``"<<tool_name>>"``: calls <<tool_name>> tool.
                - ``"auto"``:
                    automatically selects a tool (including no tool).
                - ``"none"``:
                    does not call a tool.
                - ``"any"`` or ``"required"`` or ``True``:
                    forces least one tool to be called.
                - dict of the form:
                ``{"type": "function", "function": {"name": <<tool_name>>}}``
                - ``False`` or ``None``: no effect
            **kwargs: Any additional parameters to pass to the
                :class:`~langchain.runnable.Runnable` constructor.
        """

        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]

        if isinstance(tool_choice, bool):
            tool_choice = "any"
        tool_choice = adjust_tool_choice(
            tool_choice, self.model_name or self.model, self.custom_llm_provider
        )
        if isinstance(tool_choice, dict):
            tool_names = [
                formatted_tool["function"]["name"] for formatted_tool in formatted_tools
            ]
            if not any(
                tool_name == tool_choice["function"]["name"] for tool_name in tool_names
            ):
                raise ValueError(
                    f"Tool choice {tool_choice} was specified, but the only "
                    f"provided tools were {tool_names}."
                )
        return super().bind(tools=formatted_tools, tool_choice=tool_choice, **kwargs)

    @override
    def with_structured_output(
        self,
        schema: Union[Dict[str, Any], type, BaseModel],
        *,
        method: Optional[Literal["json_schema", "function_calling"]] = "json_schema",
        include_raw: bool = False,
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        # Remove unsupported parameters
        _ = kwargs.pop("tools", None)
        if kwargs:
            msg = f"Received unsupported arguments {kwargs}"
            raise ValueError(msg)

        parser: Union[
            PydanticToolsParser,
            JsonOutputKeyToolsParser,
            PydanticOutputParser,
            JsonOutputParser,
        ]
        llm: Runnable[LanguageModelInput, BaseMessage]

        if method == "function_calling":
            # pydantic
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                parser = PydanticToolsParser(
                    tools=[cast(TypeBaseModel, schema)], first_tool_only=True
                )
                llm = self.bind_tools([schema], tool_choice="required")
            # dict or typeddict
            elif is_typeddict(schema) or isinstance(schema, dict):
                tool_def = convert_to_openai_tool(
                    cast(Union[Dict[str, Any], type], schema)
                )
                function_name = tool_def["function"]["name"]
                parser = JsonOutputKeyToolsParser(
                    key_name=function_name, first_tool_only=True
                )
                llm = self.bind_tools([tool_def], tool_choice="required")
            else:
                msg = f"Unsupported schema type {type(schema)}"
                raise ValueError(msg)

        elif method == "json_schema":
            if strict is None:
                strict_flag = True
            else:
                strict_flag = strict

            # Setup parser for JSON text
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                parser = PydanticOutputParser(pydantic_object=schema)
            else:
                parser = JsonOutputParser()

            # Setup LLM with json_schema
            tool_def = convert_to_openai_tool(cast(Union[Dict[str, Any], type], schema))
            raw_schema = tool_def["function"]["parameters"]
            json_schema = _ensure_additional_properties_false(raw_schema)

            # Safe schema name extraction
            schema_name = getattr(schema, "__name__", tool_def["function"]["name"])

            llm = self.bind(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": json_schema,
                        "strict": strict_flag,
                    },
                }
            )

        if include_raw:
            parser_with_fallback = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
            ).with_fallbacks(
                [RunnablePassthrough.assign(parsed=lambda _: None)],
                exception_key="parsing_error",
            )
            return {"raw": llm} | parser_with_fallback

        return llm | parser

    @property
    @override
    def _identifying_params(self) -> Dict[str, Any]:
        """Get the identifying parameters."""
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        return {
            "model": set_model_value,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "n": self.n,
        }

    @property
    @override
    def _llm_type(self) -> str:
        return "litellm-chat"


def _get_attr_or_key(obj: Any, key: str) -> Any:
    """Retrieve *key* from *obj* whether it is a mapping or an attribute-bearing object.

    LiteLLM returns ``prompt_tokens_details`` as a ``PromptTokensDetailsWrapper``
    pydantic object in the non-streaming path, but as a plain ``dict`` after
    ``model_dump()`` is called in the streaming paths (``_stream`` /
    ``_astream``).  This helper handles both shapes without an ``isinstance``
    check so callers stay concise.

    Args:
        obj: A mapping (e.g. ``dict``) or an object with attributes.
        key: The key / attribute name to look up.

    Returns:
        The value associated with *key*, or ``None`` if absent.
    """
    getter = getattr(obj, "get", None)
    if getter is not None:
        return getter(key)
    return getattr(obj, key, None)


def _create_usage_metadata(token_usage: Mapping[str, Any]) -> UsageMetadata:
    input_tokens = token_usage.get("prompt_tokens", 0)
    output_tokens = token_usage.get("completion_tokens", 0)
    prompt_tokens_details = token_usage.get("prompt_tokens_details")
    extra_kwargs = {}

    if (
        "cache_creation_input_tokens" in token_usage
        and "cache_read_input_tokens" in token_usage
    ):
        cache_creation_input_tokens = token_usage.get("cache_creation_input_tokens", 0)
        cache_read_input_tokens = token_usage.get("cache_read_input_tokens", 0)

        extra_kwargs["input_token_details"] = InputTokenDetails(
            cache_creation=cache_creation_input_tokens,
            cache_read=cache_read_input_tokens,
        )

    elif prompt_tokens_details:
        # OpenAI-style usage: litellm surfaces OpenAI's
        # ``usage.prompt_tokens_details`` as ``prompt_tokens_details``.
        # Per the OpenAI prompt-caching docs:
        #   - ``cached_tokens``       → tokens read from the cache  (cache_read)
        #   - ``cache_write_tokens``  → tokens written to the cache (cache_write)
        # See https://platform.openai.com/docs/guides/prompt-caching
        #
        # ``prompt_tokens_details`` may be a ``PromptTokensDetailsWrapper``
        # pydantic object (non-streaming) or a plain ``dict`` (streaming, after
        # ``model_dump()``).  ``_get_attr_or_key`` handles both shapes.
        cache_read = _get_attr_or_key(prompt_tokens_details, "cached_tokens") or 0
        cache_write = (
            _get_attr_or_key(prompt_tokens_details, "cache_write_tokens") or 0
        )

        if cache_read or cache_write:
            input_token_details = InputTokenDetails()
            if cache_read:
                input_token_details["cache_read"] = cache_read
            if cache_write:
                input_token_details["cache_creation"] = cache_write
            extra_kwargs["input_token_details"] = input_token_details

    # LiteLLM sends the 5m/1h split of the cache writes for Anthropic and Bedrock. `cache_creation` stays the total.
    cache_creation_details = (
        _get_attr_or_key(prompt_tokens_details, "cache_creation_token_details")
        if prompt_tokens_details
        else None
    )
    if cache_creation_details:
        ttl_split = {
            ttl: value
            for ttl in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
            if (value := _get_attr_or_key(cache_creation_details, ttl))
        }
        # The installed langchain-core types do not list the TTL keys
        input_token_details = extra_kwargs.setdefault(
            "input_token_details", InputTokenDetails()
        )
        cast(dict[str, Any], input_token_details).update(ttl_split)

    return UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        **extra_kwargs,  # type: ignore[typeddict-item]
    )


def _ensure_additional_properties_false(schema_dict: dict) -> dict:
    """Recursively ensure additionalProperties is set to false for all objects."""
    if isinstance(schema_dict, dict):
        result = schema_dict.copy()

        if result.get("type") == "object":
            result["additionalProperties"] = False

        for key, value in result.items():
            if isinstance(value, dict):
                result[key] = _ensure_additional_properties_false(value)
            elif isinstance(value, list):
                result[key] = [
                    (
                        _ensure_additional_properties_false(item)
                        if isinstance(item, dict)
                        else item
                    )
                    for item in value
                ]

        return result
    return schema_dict


def _add_mistral_params(
    custom_llm_provider: Optional[str],
    model: Optional[str],
    message_dicts: List[Dict[str, Any]],
    params: Dict[str, Any],
) -> None:
    if not message_dicts or message_dicts[-1].get("role") != "assistant":
        return

    # Add Mistral AI prefix flag for last assistant message when using Mistral AI API directly.
    # Mistral AI API requires "prefix: true" when the last message is from the assistant,
    # which is used by the ReAct agent to prime the model's response.
    # See: https://docs.mistral.ai/api/
    if custom_llm_provider == "mistral":
        message_dicts[-1]["prefix"] = True
    # For Mistral models served via OpenAI-compatible endpoints (e.g. custom_openai, hosted_vllm, etc.),
    # Mistral's chat template raises a 400 when the last message is from the assistant
    # and add_generation_prompt=True (the vLLM default). The fix is
    # continue_final_message=True, passed via extra_body so litellm includes it in
    # the request body.
    # See: https://huggingface.co/docs/transformers/en/model_doc/mistral#transformers.MistralCommonBackend.apply_chat_template.continue_final_message
    elif "mistral" in (model or "").lower():
        if "extra_body" not in params:
            params["extra_body"] = {}
        params["extra_body"]["continue_final_message"] = True
        params["extra_body"]["add_generation_prompt"] = False
