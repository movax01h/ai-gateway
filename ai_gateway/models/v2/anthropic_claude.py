from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, List, Mapping, Optional, Self, override

from anthropic import AsyncAnthropic
from anthropic.types import RawMessageStreamEvent
from langchain_anthropic import ChatAnthropic as _LChatAnthropic
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import _ChatModelBinding
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import model_validator

from ai_gateway.auth import anthropic_wif
from ai_gateway.model_selection.models import AnthropicWorkloadIdentityParams
from ai_gateway.models.base import (
    anthropic_facilitator_headers,
    init_anthropic_client,
    validate_custom_endpoint,
)
from ai_gateway.models.v2 import langchain_content_block_patch  # noqa: F401
from ai_gateway.models.v2._model_compat import (
    remove_blank_text_blocks,
    remove_trailing_assistant_message,
    supports_assistant_prefill,
)
from ai_gateway.models.v2.chat_litellm import is_deprecated_temperature_model
from ai_gateway.models.v2.web_search_support import WEB_SEARCH_MAX_PER_REQUEST

__all__ = ["ChatAnthropic"]

_ANTHROPIC_API_URL = "https://api.anthropic.com"

_WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": WEB_SEARCH_MAX_PER_REQUEST,
}

_WEB_FETCH_MAX_USES = 5
"""Cap on `web_fetch` invocations per request.

Unlike `web_search`, `web_fetch` retrieves arbitrary URLs chosen by the model, and those
URLs routinely originate from untrusted content (search results, tool output, user-supplied
text). That makes the tool a prompt-injection sink, so the cap bounds both cost and blast
radius of a single request.
"""

_WEB_FETCH_TOOL: dict[str, Any] = {
    "type": "web_fetch_20250910",
    "name": "web_fetch",
    "max_uses": _WEB_FETCH_MAX_USES,
}


@lru_cache(maxsize=None)
def _workload_identity_client(
    params: AnthropicWorkloadIdentityParams,
) -> AsyncAnthropic:
    """One long-lived client per workload identity definition.

    The shared `AsyncAnthropic` singleton carries `ANTHROPIC_API_KEY`, and a static key shadows a
    credentials provider inside the SDK, so a federated model needs its own client. Caching it
    matters: the client owns the token cache, and `with_options()` copies share it, so one token
    exchange serves every request for the model instead of one per request.
    """
    return init_anthropic_client(credentials=anthropic_wif.credentials(params))


class ChatAnthropic(_LChatAnthropic):
    """A wrapper around `langchain_anthropic.ChatAnthropic` that accepts the Anthropic asynchronous client as an input
    parameter."""

    async_client: AsyncAnthropic
    """Anthropic async HTTP client."""

    default_request_timeout: float | None = 90.0
    """Timeout for requests to Anthropic Completion API."""

    # sdk default = 2: https://github.com/anthropics/anthropic-sdk-python?tab=readme-ov-file#retries
    max_retries: int = 1
    """Number of retries allowed for requests sent to the Anthropic Completion API."""

    default_headers: Mapping[str, str] = {"anthropic-version": "2023-06-01"}
    """Headers to pass to the Anthropic clients, will be used for every API call."""

    betas: Optional[list[str]] = None
    """Beta features to enable for the Anthropic client."""

    custom_models_enabled: bool = False
    """Whether custom model endpoints are allowed."""

    workload_identity: Optional[AnthropicWorkloadIdentityParams] = None
    """Authenticate with an Anthropic WIF token minted from Google ADC instead of an API key."""

    def _get_combined_headers(self) -> Optional[dict[str, str]]:
        """Get combined headers including default headers and beta features.

        This method doesn't modify any instance variables, it just computes and returns
        the appropriate headers based on the current state.

        Returns:
            Optional[dict[str, str]]: The combined headers or None if no headers.
        """
        headers = dict(self.default_headers) if self.default_headers else {}

        # Add beta header if beta features are specified
        if self.betas:
            headers["anthropic-beta"] = ",".join(self.betas)

        # An override points somewhere other than Anthropic, e.g. the Duo Workflow caching proxy.
        api_url = self.anthropic_api_url or _ANTHROPIC_API_URL
        if api_url.rstrip("/") == _ANTHROPIC_API_URL:
            headers.update(anthropic_facilitator_headers())

        return headers or None

    @model_validator(mode="after")
    def post_init(self) -> Self:
        client_options: dict[str, Any] = {"base_url": self.anthropic_api_url}

        if self.workload_identity:
            async_client = _workload_identity_client(self.workload_identity)
        else:
            async_client = self.async_client
            client_options["api_key"] = self.anthropic_api_key.get_secret_value()

        headers = self._get_combined_headers()
        if headers:
            client_options["default_headers"] = headers

        client_options.update(
            {
                "max_retries": self.max_retries,
            }
        )

        # value <= 0 indicates the param should be ignored. None is a meaningful value
        # for Anthropic client and treated differently than not specifying the param at
        # all.
        if self.default_request_timeout is None or self.default_request_timeout > 0:
            client_options["timeout"] = self.default_request_timeout

        self._async_client = async_client.with_options(**client_options)

        # hack: we don't use sync methods in the AIGW,
        # so to avoid unnecessary initialization, set None for the sync client
        self._client = None  # type: ignore[assignment]

        return self

    @override
    def bind(self, **kwargs: Any) -> _ChatModelBinding:
        validate_custom_endpoint(
            self.custom_models_enabled,
            api_base=kwargs.get("api_base"),
            api_key=kwargs.get("api_key"),
        )
        return super().bind(**kwargs)

    @override
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError()

    @override
    def _make_message_chunk_from_anthropic_event(
        self,
        event: RawMessageStreamEvent,
        *,
        stream_usage: bool = True,
        coerce_content_to_string: bool,
        block_start_event: RawMessageStreamEvent | None = None,
    ) -> tuple[AIMessageChunk | None, RawMessageStreamEvent | None]:
        """Keep a refusal's ``stop_details`` and the message id.

        The parent drops ``stop_details`` from ``message_delta`` and keeps only ``model_name`` from ``message_start``,
        so both are copied into the chunk's ``response_metadata`` here.
        """
        chunk, block_start_event = super()._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=stream_usage,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )
        stop_details = (
            getattr(event.delta, "stop_details", None)
            if event.type == "message_delta"
            else None
        )
        if chunk is not None and stop_details is not None:
            chunk.response_metadata["stop_details"] = stop_details.model_dump()
        if chunk is not None and event.type == "message_start":
            # The parent keeps only `model_name`, so the message id would be lost.
            chunk.response_metadata["id"] = event.message.id
        return chunk, block_start_event

    @override
    def bind_tools(
        self,
        tools: Sequence[Mapping[str, Any] | type | Callable | BaseTool],
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        tools_list = list(tools)
        web_search_options = kwargs.pop("web_search_options", None)
        if web_search_options is not None:
            domain_filter = (
                {"blocked_domains": blocked}
                if (blocked := web_search_options.get("blocked_domains"))
                else {}
            )
            tools_list.append({**_WEB_SEARCH_TOOL, **domain_filter})
            tools_list.append({**_WEB_FETCH_TOOL, **domain_filter})

        return super().bind_tools(
            tools_list,
            **kwargs,
        )

    @override
    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict:
        if is_deprecated_temperature_model(self.model):
            # Overrides `self.temperature` before the parent validates and builds the payload.
            kwargs["temperature"] = None

        payload = remove_blank_text_blocks(
            super()._get_request_payload(input_, stop=stop, **kwargs)
        )

        if supports_assistant_prefill(self.model):
            return payload

        return remove_trailing_assistant_message(payload)
