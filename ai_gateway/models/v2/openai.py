from collections.abc import Callable, Sequence
from typing import Any, override

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import _ChatModelBinding
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI as _LChatOpenAI

from ai_gateway.models.base import validate_custom_endpoint
from ai_gateway.models.v2.web_search_support import blocked_sites_note

__all__ = ["ChatOpenAI"]

_WEB_SEARCH_MAX_TOOL_CALLS = 5
"""Cap on built-in tool calls per request, matching Anthropic's `web_search` `max_uses`.

The Responses API has no per-tool limit. `max_tool_calls` counts every built-in call, and `web_search` is the only
built-in tool bound here, so it caps searches. Page reads (`open_page`, `find_in_page`) count against it too.
Past it, the API ignores further calls and the model
answers from what it already found.
"""

_WEB_SEARCH_INCLUDES = (
    # Which search matched what; citations alone do not say.
    "web_search_call.action.sources",
    # The only titles for sources the answer never cited; `action.sources` has none.
    "web_search_call.results",
)


class ChatOpenAI(_LChatOpenAI):
    custom_models_enabled: bool = False
    """Whether custom model endpoints are allowed."""

    @override
    def bind(self, **kwargs: Any) -> _ChatModelBinding:
        validate_custom_endpoint(
            self.custom_models_enabled,
            api_base=kwargs.get("api_base"),
            api_key=kwargs.get("api_key"),
        )
        return super().bind(**kwargs)

    @override
    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        # langchain-openai only turns `reasoning_effort` into `reasoning` when no block
        # is set, and the prompt definitions set one for `summary`. A bound level is
        # the user's choice, so it replaces the block's effort.
        if "reasoning" in payload and "reasoning_effort" in payload:
            payload["reasoning"] = {
                **(payload["reasoning"] or {}),
                "effort": payload.pop("reasoning_effort"),
            }
        # OpenAI reports a blocked site only when the model tries to open it, so tell the model up front.
        blocked = next(
            (
                tool["filters"]["blocked_domains"]
                for tool in payload.get("tools") or []
                if tool.get("type") == "web_search"
                and (tool.get("filters") or {}).get("blocked_domains")
            ),
            None,
        )
        if blocked and isinstance(payload.get("input"), list):
            payload["input"].append(
                {"role": "developer", "content": blocked_sites_note(blocked)}
            )
        return payload

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        tools_list = list(tools)
        # Without `strict`, the Responses API makes each tool schema strict when it can. That makes every optional
        # argument required, so GPT fills them with made-up defaults such as 0, "" or the first enum value.
        if kwargs.get("strict") is None:
            kwargs["strict"] = False

        web_search_options = kwargs.pop("web_search_options", None)
        if web_search_options is not None:
            web_search_tool: dict[str, Any] = {"type": "web_search"}
            if blocked := web_search_options.get("blocked_domains"):
                web_search_tool["filters"] = {"blocked_domains": blocked}
            tools_list.append(web_search_tool)
            kwargs["max_tool_calls"] = _WEB_SEARCH_MAX_TOOL_CALLS
            # A bound `include` wins over the field; carry the field's entries along.
            bound = kwargs["include"] if "include" in kwargs else self.include
            kwargs["include"] = list(
                dict.fromkeys([*(bound or []), *_WEB_SEARCH_INCLUDES])
            )

        return super().bind_tools(tools_list, **kwargs)
