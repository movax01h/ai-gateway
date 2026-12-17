from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, override

import litellm
import structlog
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import _ChatModelBinding
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from litellm import AnthropicConfig, OpenAIGPT5Config
from pydantic import BaseModel, model_validator

from ai_gateway.model_selection import ModelSelectionConfig
from ai_gateway.models.base import validate_custom_endpoint
from ai_gateway.models.user_identity_header import inject_user_identity_header
from ai_gateway.models.v2 import (
    litellm_empty_text_patch,  # noqa: F401  (applies the monkey-patch)
    litellm_refusal_details_patch,  # noqa: F401  (applies the monkey-patch)
)
from ai_gateway.models.v2._model_compat import (
    drop_unsupported_reasoning_content,
    flatten_assistant_content,
    hoist_tool_result_images,
    normalize_image_blocks,
    remove_trailing_assistant_message,
    strip_extra_anthropic_block_keys,
    strip_image_blocks_for_non_vision_model,
    supports_assistant_prefill,
)
from ai_gateway.models.v2.litellm_model_registry import (
    CONVERSE_REASONING_EFFORT_BLOCK_FLAG,
    register_builtin_models,
    register_external_models,
    register_fireworks_models,
    register_fireworks_vision_flags,
)
from ai_gateway.models.v2.web_search_policy import (
    NATIVE_WEB_SEARCH_ALLOWED_LITELLM_PROVIDERS,
)
from ai_gateway.vendor.langchain_litellm.litellm import ChatLiteLLM as _LChatLiteLLM

__all__ = [
    "ChatLiteLLM",
    "is_deprecated_temperature_model",
    "litellm_supports_native_web_search",
]

log = structlog.stdlib.get_logger("chat_litellm")

# Only Vertex AI runs Anthropic's server-side tools (hosted web search). Bedrock does not.
_WEB_SEARCH_CAPABLE_PROVIDERS = frozenset({"vertex_ai"})


@lru_cache(maxsize=64)
def _litellm_maps_web_search(
    model: Optional[str], custom_llm_provider: Optional[str]
) -> bool:
    """Whether the installed LiteLLM maps `web_search_options` for this model."""
    if not model:
        return False

    supported_params = litellm.get_supported_openai_params(
        model=model, custom_llm_provider=custom_llm_provider
    )

    return "web_search_options" in (supported_params or [])


def litellm_supports_native_web_search(
    model: Optional[str], custom_llm_provider: Optional[str]
) -> bool:
    """Whether a litellm-routed model runs a provider-hosted web search and its provider is cleared for it."""
    return (
        custom_llm_provider in _WEB_SEARCH_CAPABLE_PROVIDERS
        and custom_llm_provider in NATIVE_WEB_SEARCH_ALLOWED_LITELLM_PROVIDERS
        and _litellm_maps_web_search(model, custom_llm_provider)
    )


@lru_cache(maxsize=64)
def _litellm_maps_reasoning_effort(
    model: Optional[str], custom_llm_provider: Optional[str]
) -> bool:
    """Whether the installed LiteLLM maps `reasoning_effort` for this model."""
    try:
        supported = litellm.get_supported_openai_params(
            model=model, custom_llm_provider=custom_llm_provider
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        log.warning(
            "litellm could not resolve supported params, allowing reasoning_effort through",
            model=model,
            custom_llm_provider=custom_llm_provider,
            error=str(exc),
        )
        return False
    return "reasoning_effort" in (supported or [])


def _takes_converse_reasoning_block(
    model: Optional[str], custom_llm_provider: Optional[str]
) -> bool:
    """Whether Bedrock Converse takes this model's effort as `reasoning.effort`."""
    if custom_llm_provider != "bedrock" or not model:
        return False
    # LiteLLM keys a Bedrock entry without the provider prefix.
    entry = litellm.model_cost.get(model.removeprefix("bedrock/")) or {}
    return bool(entry.get(CONVERSE_REASONING_EFFORT_BLOCK_FLAG))


def _send_converse_reasoning_block(kwargs: Dict[str, Any]) -> None:
    """Send `reasoning_effort` as `reasoning.effort` to a model that Bedrock Converse reads it from.

    The pinned LiteLLM only sends that shape for OpenAI GPT and turns the effort of any other such model into
    Anthropic `thinking`. Remove with `_ERGO_1_0_BEDROCK_METADATA`, once LiteLLM ships the model:
    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/4332
    """
    if kwargs.get("reasoning_effort") and _takes_converse_reasoning_block(
        kwargs.get("model"), kwargs.get("custom_llm_provider")
    ):
        kwargs["reasoning"] = {"effort": kwargs.pop("reasoning_effort")}


def _drop_unsupported_web_search(kwargs: Dict[str, Any]) -> None:
    """Drop `web_search_options` unless the model can run a hosted web search and its provider is cleared for it."""
    if kwargs.get("web_search_options") is None:
        return

    model = kwargs.get("model")
    custom_llm_provider = kwargs.get("custom_llm_provider")

    # LiteLLM drops `blocked_domains`, so the search would run unfiltered.
    if (kwargs["web_search_options"] or {}).get("blocked_domains"):
        reason = "litellm drops the web search denylist"
    elif custom_llm_provider not in _WEB_SEARCH_CAPABLE_PROVIDERS:
        reason = "provider does not run a hosted web search"
    elif not _litellm_maps_web_search(model, custom_llm_provider):
        reason = "litellm does not map web_search_options for this model"
    elif custom_llm_provider not in NATIVE_WEB_SEARCH_ALLOWED_LITELLM_PROVIDERS:
        reason = "provider is not cleared for native web search"
    else:
        return

    del kwargs["web_search_options"]
    log.warning(
        "Dropping web_search_options: web search unsupported for this model",
        model=model,
        custom_llm_provider=custom_llm_provider,
        reason=reason,
    )


_WEB_SEARCH_UNAVAILABLE_NOTE = (
    "Web search is not available for the selected model on this provider. If the answer "
    "needs current or external information, tell the user both that web search doesn't "
    "work with this model and provider combination, and that they can select a different "
    "model or provider to use it."
)


def _is_web_search_policy_error(error: litellm.BadRequestError) -> bool:
    """Whether an org policy on Vertex disallows web search for this model."""
    message = str(error)
    return "allowedPartnerModelFeatures" in message and "web_search" in message


def _without_web_search(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop web search and tell the model, so it doesn't claim to have searched."""
    messages = [
        *_drop_server_tool_blocks(kwargs.get("messages", [])),
        {"role": "system", "content": _WEB_SEARCH_UNAVAILABLE_NOTE},
    ]
    return {
        **{k: v for k, v in kwargs.items() if k != "web_search_options"},
        "messages": messages,
    }


_SERVER_TOOL_BLOCK_TYPES = frozenset(
    {"server_tool_use", "web_search_tool_result", "web_fetch_tool_result"}
)


def _drop_server_tool_blocks(messages: list[dict]) -> list[dict]:
    """Remove server tool calls and results from assistant messages.

    Anthropic rejects one whose tool the request declares as a client tool, like the AgentCore ``web_search``.
    """
    cleaned = [_without_server_tool_blocks(message) for message in messages]
    if all(new is old for new, old in zip(cleaned, messages)):
        return messages
    return cleaned


def _without_server_tool_blocks(message: dict) -> dict:
    content = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, list):
        return message

    blocks = [
        block
        for block in content
        if not (
            isinstance(block, dict) and block.get("type") in _SERVER_TOOL_BLOCK_TYPES
        )
    ]
    if len(blocks) == len(content):
        return message
    return {**message, "content": blocks}


def _force_gpt_5_max_completion_tokens(kwargs: Dict[str, Any]) -> None:
    """GPT-5 needs max_completion_tokens, but some providers (e.g. custom_openai, azure) send the deprecated max_tokens.
    Pass it via extra_body, which LiteLLM forwards as-is, regardless of provider.

    The GPT-5 model check below is the only guard: any provider hosting a GPT-5 model gets the rewrite.

    See https://github.com/karakeep-app/karakeep/issues/1969.
    """
    model = kwargs.get("model")
    if not model or not OpenAIGPT5Config.is_model_gpt_5_model(model):
        return
    if kwargs.get("max_tokens") is None:
        return
    extra_body = dict(kwargs.get("extra_body") or {})
    extra_body.setdefault("max_completion_tokens", kwargs.pop("max_tokens"))
    kwargs["extra_body"] = extra_body


def _remove_deprecated_temperature_parameters(kwargs: Dict[str, Any]) -> None:
    """Claude Opus 4.7/4.8, Sonnet 5, Fable 5, Mythos 5, and Haiku 5.5 deprecated the temperature parameter.

    Passing it causes a Bad Request response, so we drop it to avoid that. Identifiers that don't name the model, such
    as Amazon Bedrock application inference profile ARNs, are learned from the provider's error instead. See
    `_is_deprecated_temperature_error`.

    https://gitlab.com/gitlab-org/gitlab/-/work_items/601614
    """
    model = kwargs.get("model")
    if not model or not (
        is_deprecated_temperature_model(model) or model in _TEMPERATURE_REJECTING_MODELS
    ):
        return
    if kwargs.get("temperature") is None:
        return
    del kwargs["temperature"]


def _drop_temperature_for_claude_reasoning_effort(kwargs: Dict[str, Any]) -> None:
    """Drop `temperature` when a Claude request carries `reasoning_effort`.

    litellm turns the level into adaptive thinking, and Anthropic then rejects any temperature other than 1, its
    default. litellm only drops the temperature itself on its `/v1/messages` pass-through, not on this path.
    """
    if (
        kwargs.get("reasoning_effort")
        and "claude" in (kwargs.get("model") or "").lower()
    ):
        kwargs.pop("temperature", None)


# Identifiers whose provider rejected `temperature` as deprecated, learned at runtime so that later requests drop it up
# front instead of failing first. Capped because identifiers come from request metadata.
_TEMPERATURE_REJECTING_MODELS: set[str] = set()
_TEMPERATURE_REJECTING_MODELS_MAX = 256


def is_deprecated_temperature_model(model: str) -> bool:
    """Check whether the model deprecated the temperature parameter."""
    if AnthropicConfig._is_opus_4_7_model(model):
        return True
    model_lower = model.lower()
    return any(
        v in model_lower
        for v in (
            "opus-4-8",
            "opus_4_8",
            "opus-4.8",
            "opus_4.8",
            "opus-5",
            "opus_5",
            "sonnet-5",
            "sonnet_5",
            "fable-5",
            "fable_5",
            "mythos-5",
            "mythos_5",
            "haiku-5-5",
            "haiku_5_5",
            "haiku-5.5",
        )
    )


def _is_deprecated_temperature_error(
    kwargs: Dict[str, Any], error: litellm.BadRequestError
) -> bool:
    """Whether the provider rejected the `temperature` we sent because the model deprecated it.

    `is_deprecated_temperature_model` can only match identifiers that name the model. An Amazon Bedrock application
    inference profile ARN does not, so the request reaches the provider with `temperature` and is rejected.

    https://gitlab.com/gitlab-org/gitlab/-/work_items/633025
    """
    if kwargs.get("temperature") is None:
        return False
    message = str(error).lower()
    return "temperature" in message and "deprecated" in message


def _remember_temperature_rejecting_model(model: Optional[str]) -> None:
    if model and len(_TEMPERATURE_REJECTING_MODELS) < _TEMPERATURE_REJECTING_MODELS_MAX:
        _TEMPERATURE_REJECTING_MODELS.add(model)


def _without_temperature(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k != "temperature"}


# Claude families that still accept an assistant message as the final turn (prefill).
# Mirrors the `supports_assistant_prefill: true` entries in models.yml (Opus 4.1, Opus
# 4.5, Sonnet 4.5, Haiku 4.5) so self-hosted deployments behave the same as the
# GitLab-managed models. Anthropic removed prefill support starting with Claude 4.6 and
# states the removal is permanent, so any Claude model outside this allowlist no longer
# supports prefill. Keep in sync with models.yml.
#
# The datestamped entries are the only pre-4.6 legacy models still available for
# self-hosting; they support prefill but have no models.yml entry, so they are pinned
# here explicitly.
# https://platform.claude.com/docs/en/about-claude/models/migration-guide#breaking-changes
_ASSISTANT_PREFILL_SUPPORTED_MODEL_SUBSTRINGS = (
    "opus-4-1",
    "opus_4_1",
    "opus-4.1",
    "opus_4.1",
    "opus-4-5",
    "opus_4_5",
    "opus-4.5",
    "opus_4.5",
    "sonnet-4-5",
    "sonnet_4_5",
    "sonnet-4.5",
    "sonnet_4.5",
    "haiku-4-5",
    "haiku_4_5",
    "haiku-4.5",
    "haiku_4.5",
    # Legacy pre-4.6 models still available for self-hosting.
    "sonnet-4-20250514",
    "3-haiku-20240307",
    "3-sonnet-20240229",
)


def _model_supports_assistant_prefill(model: str) -> bool:
    """Name-based counterpart to `supports_assistant_prefill` for self-hosted models.

    True means the model accepts an assistant message as the final turn, so the request is left untouched. Non-Claude
    models always support prefill; a Claude model supports it only if it matches the allowlist above.
    """
    model_lower = model.lower()
    if "claude" not in model_lower:
        return True
    return any(v in model_lower for v in _ASSISTANT_PREFILL_SUPPORTED_MODEL_SUBSTRINGS)


def _rewrite_trailing_assistant_prefill(kwargs: Dict[str, Any]) -> None:
    """Re-role a trailing assistant (prefill) turn as a user turn for self-hosted Claude models that do not support
    assistant prefill.

    Claude 4.6+ reject any request whose conversation ends with an assistant turn; Anthropic removed prefill support and
    states the removal is permanent. We skip models that support prefill (`_model_supports_assistant_prefill`, the
    name-based equivalent of the `supports_assistant_prefill: true` allowlist) rather than gating on a "4.6+" version
    check, so self-hosted models mirror the GitLab-managed set exactly. Older Claude models outside the allowlist are
    also rewritten -- a benign re-role -- even though they technically still accept prefill.

    The `_create_message_dicts` gate only fixes models resolvable via `models.yml`; self-hosted models reach here with
    the real identifier in `kwargs["model"]`, so we detect and rewrite at the same point as the temperature strip.

    https://platform.claude.com/docs/en/about-claude/models/migration-guide#breaking-changes
    """
    model = kwargs.get("model")
    if not model or _model_supports_assistant_prefill(model):
        return
    messages = kwargs.get("messages")
    if not messages:
        return
    kwargs["messages"] = remove_trailing_assistant_message({"messages": messages})[
        "messages"
    ]


# Register built-in model metadata for models that ship in our model_selection
# registry but are absent from the pinned LiteLLM bundled `model_cost` registry
# (e.g., Claude Opus 4.8 Bedrock until the next LiteLLM bump).
register_builtin_models()

# Register capability metadata for Fireworks models declared in the model
# selection config, so LiteLLM does not reject `tool_choice` client-side for
# custom deployment identifiers (see work item #2587).
register_fireworks_models(ModelSelectionConfig.instance().get_llm_definitions())

# Make LiteLLM's client-side image check agree with the definitions' `supports_vision`
# flags. Runs before the operator's external file, which stays the final override.
register_fireworks_vision_flags(ModelSelectionConfig.instance().get_llm_definitions())

# Register any additional model metadata supplied by operators via an external
# JSON file (path set by AIGW_LITELLM__MODEL_METADATA_FILE). It allows operators
# to enable parameters like `tool_choice` for models that are missing from
# LiteLLM's built-in registry, without running a LiteLLM proxy.
register_external_models()


class ChatLiteLLM(_LChatLiteLLM):
    custom_models_enabled: bool = False
    allowed_api_bases: frozenset[str] = frozenset()
    user_id_header: Optional[str] = None
    reasoning_effort: Optional[str] = None

    @model_validator(mode="after")
    def _apply_reasoning_effort(self) -> "ChatLiteLLM":
        if not self.reasoning_effort:
            return self

        model_kwargs = {**self.model_kwargs, "reasoning_effort": self.reasoning_effort}
        if not _litellm_maps_reasoning_effort(self.model, self.custom_llm_provider):
            # litellm rejects the param for openai-compatible providers unless it is
            # explicitly allowed through. Never allow it for providers that map it
            # natively (Anthropic on Vertex/Bedrock): the raw key is then forwarded
            # alongside the mapped `output_config` and the API rejects it.
            allowed = self.model_kwargs.get("allowed_openai_params", [])
            model_kwargs["allowed_openai_params"] = sorted(
                {*allowed, "reasoning_effort"}
            )
        self.model_kwargs = model_kwargs
        return self

    def validate_endpoint_kwargs(self, kwargs: dict[str, Any]) -> None:
        validate_custom_endpoint(
            self.custom_models_enabled,
            api_base=kwargs.get("api_base"),
            api_key=kwargs.get("api_key"),
            allowed_api_bases=self.allowed_api_bases,
            custom_llm_provider=kwargs.get("custom_llm_provider")
            or self.custom_llm_provider,
        )

    @override
    def bind(self, **kwargs: Any) -> _ChatModelBinding:
        self.validate_endpoint_kwargs(kwargs)
        return super().bind(**kwargs)

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable | BaseTool],
        tool_choice: Optional[
            Union[dict, str, Literal["auto", "none", "required", "any"], bool]
        ] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.validate_endpoint_kwargs(kwargs)
        return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    @override
    def _create_message_dicts(
        self, messages: List[BaseMessage], stop: Optional[List[str]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        message_dicts, params = super()._create_message_dicts(messages, stop)
        model_name = self.model_name or self.model
        # Models known not to see images get a text notice instead of a provider
        # error; the remaining LangChain image blocks are then rewritten into
        # OpenAI's `image_url` form, which the LiteLLM converter does not do.
        message_dicts = strip_image_blocks_for_non_vision_model(
            message_dicts, model_name, self.custom_llm_provider
        )
        message_dicts = normalize_image_blocks(message_dicts)
        # After normalize, so there is one image shape to recognise, and before
        # the prefill rewrite, since the hoist can append a user message.
        message_dicts = hoist_tool_result_images(
            message_dicts, self.custom_llm_provider, model_name
        )
        # Before the prefill rewrite, so a trailing assistant turn is already text.
        message_dicts = flatten_assistant_content(
            message_dicts, self.custom_llm_provider
        )
        message_dicts = drop_unsupported_reasoning_content(
            message_dicts, self.custom_llm_provider
        )
        # After the flatten, which already removes these blocks for its providers.
        message_dicts = strip_extra_anthropic_block_keys(message_dicts)
        if not supports_assistant_prefill(model_name):
            payload = remove_trailing_assistant_message({"messages": message_dicts})
            message_dicts = payload["messages"]
        return message_dicts, params

    @override
    async def acompletion_with_retry(
        self,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Any:
        # kwargs has the merged model, provider, and max_tokens by this point.
        # Nothing here invokes the model synchronously, so none of these kwargs fixes
        # are mirrored in the sync completion_with_retry.
        _force_gpt_5_max_completion_tokens(kwargs)
        _remove_deprecated_temperature_parameters(kwargs)
        _drop_temperature_for_claude_reasoning_effort(kwargs)
        _send_converse_reasoning_block(kwargs)
        _rewrite_trailing_assistant_prefill(kwargs)
        inject_user_identity_header(kwargs, self.user_id_header)
        _drop_unsupported_web_search(kwargs)
        if kwargs.get("web_search_options") is None and "messages" in kwargs:
            kwargs["messages"] = _drop_server_tool_blocks(kwargs["messages"])
        try:
            return await super().acompletion_with_retry(
                run_manager=run_manager, **kwargs
            )
        except litellm.BadRequestError as error:
            if _is_deprecated_temperature_error(kwargs, error):
                log.warning(
                    "Retrying without temperature: deprecated for this model",
                    model=kwargs.get("model"),
                    custom_llm_provider=kwargs.get("custom_llm_provider"),
                    error=str(error),
                )
                _remember_temperature_rejecting_model(kwargs.get("model"))
                return await super().acompletion_with_retry(
                    run_manager=run_manager, **_without_temperature(kwargs)
                )
            if kwargs.get(
                "web_search_options"
            ) is None or not _is_web_search_policy_error(error):
                raise
            log.warning(
                "Retrying without web search: disallowed by provider policy",
                model=kwargs.get("model"),
                custom_llm_provider=kwargs.get("custom_llm_provider"),
                error=str(error),
            )
            return await super().acompletion_with_retry(
                run_manager=run_manager, **_without_web_search(kwargs)
            )

    @property
    @override
    def _client_params(self) -> dict[str, Any]:
        """Ensure api_key is passed as a kwarg to async litellm.acompletion.

        Upstream _client_params mutates self.client.api_key but does not include api_key in the returned kwargs. That
        works for the sync path (module-level litellm.api_key) but fails for async acompletion, which reads api_key from
        kwargs.
        """
        params = super()._client_params
        if self.api_key and "api_key" not in params:
            params["api_key"] = self.api_key
        return params
