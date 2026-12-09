from typing import TYPE_CHECKING, Any, MutableMapping, Optional, override

import structlog
from langchain_core.messages import BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig

from ai_gateway.model_selection.models import ModelClassProvider
from lib.prompts.caching import prompt_caching_enabled_in_current_request

if TYPE_CHECKING:
    from ai_gateway.model_selection.model_selection_config import LLMDefinition

log = structlog.stdlib.get_logger("prompts")

CACHE_CONTROL_INJECTION_POINTS_KEY = "cache_control_injection_points"
# Custom field of `cache_control_injection_points` to filter out points when prompt caching is disabled in a request.
REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST = "require_prompt_caching_enabled_in_request"

# Providers that support default prompt caching via cache_control_injection_points.
CACHE_CONTROL_SUPPORTED_PROVIDERS = frozenset(
    {ModelClassProvider.LITE_LLM, ModelClassProvider.ANTHROPIC}
)


def _is_gemini_on_litellm(model_kwargs: MutableMapping[str, Any]) -> bool:
    """Return True when the LiteLLM target is a Gemini model on Vertex AI or Google AI Studio.

    Vertex AI's `cachedContent` API is mutually exclusive with `tools` and
    `system_instruction` on the same request, and LiteLLM translates Anthropic-style
    `cache_control_injection_points` into `cachedContent` for these routes. Default
    injection must be skipped for Gemini, but Anthropic models served via Vertex
    (e.g. `vertex_ai/claude-...`) keep their native Anthropic cache semantics.
    """
    provider = (model_kwargs.get("custom_llm_provider") or "").lower()
    model = (model_kwargs.get("model") or "").lower()

    # Strip a leading "<provider>/" so we can match the bare model id.
    bare_model = model.split("/", 1)[1] if "/" in model else model

    on_google_route = provider in {"vertex_ai", "gemini"} or model.startswith(
        ("vertex_ai/", "gemini/")
    )
    return on_google_route and bare_model.startswith("gemini")


def should_inject_default_cache_control(
    model_class_provider: str | None,
    model_kwargs: MutableMapping[str, Any],
) -> bool:
    """Return True when default cache_control_injection_points are safe to inject."""
    if model_class_provider == ModelClassProvider.ANTHROPIC:
        return True
    if model_class_provider == ModelClassProvider.LITE_LLM:
        return not _is_gemini_on_litellm(model_kwargs)
    return False


# Providers whose prompts carry no chat messages, so there are no system messages to lay out.
_NON_CHAT_PROVIDERS = frozenset(
    {ModelClassProvider.LITE_LLM_COMPLETION, ModelClassProvider.LITE_LLM_EMBEDDING}
)


def merges_system_messages(
    model_class_provider: str | None,
    llm_definition: Optional["LLMDefinition"],
) -> bool:
    """Return True when the leading system messages are merged into one before they reach the model.

    Models that declare ``uses_cache_breakpoints`` (Claude), and the native Anthropic client, keep them separate: they
    cache up to a breakpoint placed on a message, so the static security policy gets its own message behind the first
    system message, where the breakpoint goes. All other chat models get one merged system message: many chat
    templates reject or drop a second one, and their providers cache prefixes without breakpoints.
    """
    if model_class_provider in _NON_CHAT_PROVIDERS:
        return False
    if model_class_provider == ModelClassProvider.ANTHROPIC:
        return False
    return not (llm_definition and llm_definition.uses_cache_breakpoints)


# Base models whose provider rejects a cache point placed after a tool result: Bedrock fails the request for Amazon Ergo
# 1.0 once the conversation holds one, and the history breakpoint (index -1) lands there.
_SYSTEM_PREFIX_ONLY_BASE_MODELS = frozenset({"amazon_ergo_1_0"})


def caches_conversation_history(llm_definition: Optional["LLMDefinition"]) -> bool:
    """Return False when the model must cache only the shared system prefix, not the conversation history."""
    return not (
        llm_definition and llm_definition.base_model in _SYSTEM_PREFIX_ONLY_BASE_MODELS
    )


def default_cache_control_injection_points(
    system_prefix_index: int = 0, cache_history: bool = True
) -> list[dict]:
    """Generate default cache control injection points.

    Matches the production pattern used by chat agent flows:

    - The end of the system prefix that every session shares (``system_prefix_index``) is always cached.
    - The full conversation history (index -1) is additionally cached when ``cache_history`` is True, gated on
    the ``X-Gitlab-Model-Prompt-Cache-Enabled`` request header.

    Note: History is always auto-injected at runtime by
    ``prompt_template_to_messages()`` (even when the ``placeholder`` key is
    absent from the raw YAML dict), so the history cache breakpoint does not
    gate on the presence of ``placeholder`` in the raw template dict.

    Args:
        system_prefix_index: Index of the last message that is the same in every session: the static tool output
            policy when it is a separate message, otherwise the first message.
        cache_history: Whether to add the history breakpoint. See ``caches_conversation_history``.
    """
    points: list[dict] = [{"location": "message", "index": system_prefix_index}]
    if cache_history:
        points.append(
            {
                "location": "message",
                "index": -1,
                REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST: "true",
            }
        )
    return points


def filter_cache_control_injection_points(
    model_kwargs: MutableMapping[str, Any],
    llm_definition: Optional["LLMDefinition"] = None,
) -> None:
    """Filter `cache_control_injection_points` in `model_kwargs` in place.

    Drops points whose prompt-caching requirement does not match the current request, and history (index -1)
    points for models that cache only the shared system prefix. Strips the requirement key from kept points and
    removes the key when no points remain.

    Args:
        model_kwargs: Model keyword arguments that may hold `cache_control_injection_points`.
        llm_definition: Definition of the model that receives the request, if known.
    """
    if CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs:
        return

    cache_history = caches_conversation_history(llm_definition)

    def _check_valid_point(point: dict) -> bool:
        if not cache_history and point.get("index") == -1:
            return False

        if REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST not in point:
            return True

        required_value = point.pop(REQUIRE_PROMPT_CACHING_ENABLED_IN_REQUEST)

        if not isinstance(required_value, str):
            return False

        return required_value == prompt_caching_enabled_in_current_request()

    filtered_points = [
        point
        for point in model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY]
        if _check_valid_point(point)
    ]

    # An empty list is a poison value: LiteLLM's AnthropicCacheControlHook only
    # activates on a truthy `cache_control_injection_points`, so it never strips
    # a falsy one from the request. The empty list then passes through to the
    # provider, where Vertex/Bedrock Anthropic reject it with
    # "cache_control_injection_points: Extra inputs are not permitted". Drop the
    # key entirely so caching is disabled cleanly without leaking the param.
    if not filtered_points:
        del model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY]
        return

    model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] = filtered_points

    log.info(
        "Injected cache control points",
        cache_control_injection_points=model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY],
    )


class CacheControlInjectionPointsConverter(Runnable[PromptValue, PromptValue]):
    """Converter to modify the `cache_control_injection_points` LiteLLM param for non-LiteLLM model clients.

    https://docs.litellm.ai/docs/tutorials/prompt_caching
    """

    ANTHROPIC_DEFAULT_CACHE_CONTROL = {"type": "ephemeral", "ttl": "5m"}

    @override
    def invoke(
        self,
        input: PromptValue,
        config: Optional[RunnableConfig] = None,
        cache_control_injection_points: list[dict] | None = None,
        model_class_provider: str | None = None,
        **_kwargs: Any,
    ) -> PromptValue:
        if (
            not cache_control_injection_points
            or not model_class_provider
            or not hasattr(input, "messages")
        ):
            return input

        log.info(
            "Converting cache control injection points",
            model_class_provider=model_class_provider,
            cache_control_injection_points=cache_control_injection_points,
        )

        # Create a deep copy of messages to avoid modifying the original list
        new_input = input.model_copy(deep=True)

        match model_class_provider:
            case ModelClassProvider.ANTHROPIC:
                self._convert_for_anthropic_client(
                    messages=new_input.messages,
                    cache_control_injection_points=cache_control_injection_points,
                )
            case _:
                raise NotImplementedError(
                    "cache_control_injection_points is specified but conversion method is not defined"
                )

        return new_input

    def _convert_for_anthropic_client(
        self,
        messages: list[BaseMessage],
        cache_control_injection_points: list[dict],
    ) -> None:
        for point in cache_control_injection_points:
            if point.get("location") == "message":
                target = messages[point["index"]]
                self._annotate_cache_control(target)

    def _annotate_cache_control(self, msg: BaseMessage):
        if isinstance(msg.content, str):
            msg.content = [
                {
                    "text": msg.content,
                    "type": "text",
                    "cache_control": self.ANTHROPIC_DEFAULT_CACHE_CONTROL,
                }
            ]
        elif isinstance(msg.content, list) and msg.content:
            last_content = msg.content[-1]

            if isinstance(last_content, str):
                msg.content[-1] = {
                    "text": last_content,
                    "type": "text",
                    "cache_control": self.ANTHROPIC_DEFAULT_CACHE_CONTROL,
                }
            elif isinstance(last_content, dict):
                last_content["cache_control"] = self.ANTHROPIC_DEFAULT_CACHE_CONTROL
