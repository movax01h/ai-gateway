import json
import re
from typing import Any, AsyncIterator, Callable, List, Optional, TypeVar, override
from unittest.mock import AsyncMock

import fastapi
from fastapi import status
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableLambda

from ai_gateway.models.agentic_mock import AgenticFakeModel
from ai_gateway.models.base import ModelMetadata
from ai_gateway.models.base_chat import ChatModelBase, Message
from ai_gateway.models.base_text import (
    TextGenModelBase,
    TextGenModelChunk,
    TextGenModelOutput,
)
from ai_gateway.safety_attributes import SafetyAttributes

__all__ = [
    "LLM",
    "AgenticFakeModel",
    "AsyncStream",
    "ChatModel",
    "FakeCompletionModel",
    "FakeModel",
]

_T = TypeVar("_T")


class AsyncStream(AsyncIterator[_T]):
    def __init__(self, chunks: list[_T], callback_finish: Optional[Callable] = None):
        self.chunks = chunks
        self.callback_finish = callback_finish

    @override
    def __aiter__(self) -> "AsyncStream[_T]":
        return self

    @override
    async def __anext__(self) -> _T:
        if len(self.chunks) > 0:
            return self.chunks.pop(0)

        if self.callback_finish:
            self.callback_finish()

        raise StopAsyncIteration


class ProxyClient(AsyncMock):  # pylint: disable=too-many-ancestors
    async def proxy(self, *_args, **_kwargs):
        return fastapi.Response(
            content=json.dumps({"response": "mocked"}).encode("utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Content-Type": "application/json"},
        )


class LLM(TextGenModelBase):
    """Implementation of the stub model that inherits the `TextGenBaseModel` interface.

    Please, use this class if you require to mock such models as `LiteLlmTextGenModel`
    """

    def __init__(self, *_args: Any, **_kwargs: Any):
        super().__init__()

    @property
    @override
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(name="llm-mocked", engine="llm-provider-mocked")

    @override
    async def generate(
        self,
        prefix: str,
        suffix: Optional[str] = None,
        stream: bool = False,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        **kwargs: Any,
    ) -> (
        TextGenModelOutput | list[TextGenModelOutput] | AsyncIterator[TextGenModelChunk]
    ):
        scope = {
            "prefix": prefix,
            "suffix": suffix,
            "stream": stream,
            "kwargs": dict(kwargs),
        }
        if temperature is not None:
            scope["temperature"] = str(temperature)
        if max_output_tokens is not None:
            scope["max_output_tokens"] = str(max_output_tokens)
        if top_p is not None:
            scope["top_p"] = str(top_p)
        if top_k is not None:
            scope["top_k"] = str(top_k)

        # echo the current scope's local variables
        # default=vars prevents object is not JSON serializable error
        suggestion = f"echo: {json.dumps(scope, default=vars)}"

        with self.instrumentator.watch(stream=stream) as watcher:
            if stream:
                chunks = [
                    TextGenModelChunk(text=chunk)
                    for chunk in re.split(r"(\s)", suggestion)
                ]
                return AsyncStream(chunks, watcher.finish)

        return TextGenModelOutput(
            text=suggestion,
            score=0,
            safety_attributes=SafetyAttributes(),
        )


class FakeModel(SimpleChatModel):
    @property
    @override
    def _llm_type(self) -> str:
        return "fake-provider"

    @property
    @override
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": "fake-model"}

    @override
    def _call(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **_kwargs: Any,
    ) -> str:
        return "mock"

    @override
    def bind_tools(  # pylint: disable=unused-argument
        self, *args: Any, **kwargs: Any
    ) -> Any:
        return self


class FakeCompletionModel:
    disable_streaming: bool = False

    def __init__(self, *_args: Any, **_kwargs: Any):
        pass

    @property
    def _llm_type(self) -> str:
        return "fake-provider"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": "fake-model"}

    def bind(self, **_kwargs: Any) -> RunnableLambda:
        return RunnableLambda(self._ainvoke)

    async def _ainvoke(self, _input: dict[str, Any]) -> AIMessage:
        return AIMessage(content="mock completion")

    async def ainvoke(self, _input: dict[str, Any], **_kwargs: Any) -> AIMessage:
        return AIMessage(content="mock completion")

    async def astream(
        self, _input: dict[str, Any], **_kwargs: Any
    ) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="mock completion")


class ChatModel(ChatModelBase):
    """Implementation of the stub model that inherits the `ChatModelBase` interface.

    Please, use this class if you require to mock such models as `AnthropicChatModel`
    """

    def __init__(self, *_args: Any, **_kwargs: Any):
        super().__init__()

    @property
    @override
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="chat-model-mocked", engine="chat-model-provider-mocked"
        )

    @override
    async def generate(
        self,
        messages: list[Message],
        stream: bool = False,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        **kwargs: Any,
    ) -> TextGenModelOutput | AsyncIterator[TextGenModelChunk]:

        serialized_messages = [message.model_dump(mode="json") for message in messages]
        scope = {
            "messages": serialized_messages,
            "stream": stream,
            "kwargs": dict(kwargs),
        }
        if temperature is not None:
            scope["temperature"] = str(temperature)
        if max_output_tokens is not None:
            scope["max_output_tokens"] = str(max_output_tokens)
        if top_p is not None:
            scope["top_p"] = str(top_p)
        if top_k is not None:
            scope["top_k"] = str(top_k)
        suggestion = (
            f"echo: {json.dumps(scope)}"  # echo the current scope's local variables
        )

        with self.instrumentator.watch(stream=stream) as watcher:
            if stream:
                chunks = [
                    TextGenModelChunk(text=chunk)
                    for chunk in re.split(r"(\s)", suggestion)
                ]
                return AsyncStream(chunks, watcher.finish)

        return TextGenModelOutput(
            text=suggestion,
            score=0,
            safety_attributes=SafetyAttributes(),
        )


class FakeEmbeddingModel:
    def __init__(self, *_args: Any, **_kwargs: Any):
        pass

    @property
    def _llm_type(self) -> str:
        return "fake-provider"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": "fake-model"}

    def bind(self, **_kwargs: Any) -> RunnableLambda:
        return RunnableLambda(self._ainvoke)

    async def _ainvoke(self, input: dict[str, Any]) -> AIMessage:
        return AIMessage(content=self._mock_predictions(input))

    async def ainvoke(self, input: dict[str, Any], **_kwargs: Any) -> AIMessage:
        return AIMessage(content=self._mock_predictions(input))

    def _mock_predictions(self, input: dict[str, Any]) -> list[str | dict[Any, Any]]:
        return [
            {
                "embedding": [0.1, 0.2, 0.3],
                "index": idx,
            }
            for idx, _content in enumerate(input.get("contents", []))
        ]
