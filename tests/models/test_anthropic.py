import json
from typing import Type
from unittest.mock import AsyncMock, Mock, patch

import httpx2
import pytest
from anthropic import (
    NOT_GIVEN,
    APIConnectionError,
    APITimeoutError,
    AsyncAnthropic,
    BadRequestError,
    UnprocessableEntityError,
)
from anthropic.types import Message as AMessage
from anthropic.types import (
    MessageDeltaUsage,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    TextBlock,
    TextDelta,
    Usage,
    raw_message_delta_event,
)

from ai_gateway.models import (
    AnthropicAPIConnectionError,
    AnthropicAPIStatusError,
    AnthropicAPITimeoutError,
    AnthropicChatModel,
    KindAnthropicModel,
    Message,
    Role,
)
from ai_gateway.models.base_text import TextGenModelOutput
from ai_gateway.safety_attributes import SafetyAttributes

_SAMPLING_PARAMS = ("temperature", "top_k", "top_p")


def _create_kwargs(opts: dict) -> dict:
    return {
        **{k: v for k, v in opts.items() if k not in _SAMPLING_PARAMS},
        "extra_body": {
            k: opts[k] for k in _SAMPLING_PARAMS if opts[k] is not NOT_GIVEN
        },
    }


class TestAnthropicChatModel:
    @pytest.mark.parametrize(
        "model_name_version",
        [
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4-5-20251001",
        ],
    )
    def test_anthropic_model_from_name(self, model_name_version: str):
        model = AnthropicChatModel.from_model_name(model_name_version, Mock())

        assert model.metadata.name == model_name_version
        assert model.metadata.engine == "anthropic"

    @pytest.mark.parametrize(
        ("model_name_version", "opts", "opts_client", "opts_model"),
        [
            (
                "claude-haiku-4-5-20251001",
                {},
                AnthropicChatModel.OPTS_CLIENT,
                AnthropicChatModel.OPTS_MODEL,
            ),
            (
                "claude-haiku-4-5-20251001",
                {"version": "2020-10-10"},
                AnthropicChatModel.OPTS_CLIENT,
                AnthropicChatModel.OPTS_MODEL,
            ),
            (
                "claude-haiku-4-5-20251001",
                {
                    "timeout": 6,
                    "max_tokens": 5,
                    "stop_sequences": ["\n\n"],
                    "temperature": 0.1,
                    "top_k": 40,
                    "top_p": 0.95,
                    "version": "2020-10-10",
                    "default_headers": {
                        "Custom Header": "custom",
                        "anthropic-version": "2010-10-10",
                    },
                    "max_retries": 2,
                },
                {
                    "default_headers": {
                        "Custom Header": "custom",
                        "anthropic-version": "2010-10-10",
                    },
                    "max_retries": 2,
                },
                {
                    "timeout": 6,
                    "max_tokens": 5,
                    "stop_sequences": ["\n\n"],
                    "temperature": 0.1,
                    "top_k": 40,
                    "top_p": 0.95,
                },
            ),
        ],
    )
    def test_anthropic_provider_opts(
        self,
        model_name_version: str,
        opts: dict,
        opts_client: dict,
        opts_model: dict,
    ):
        client = Mock()
        model = AnthropicChatModel.from_model_name(model_name_version, client, **opts)

        headers = opts_client["default_headers"]
        if not headers.get("anthropic-version", None):
            headers["anthropic-version"] = opts.get(
                "version", AnthropicChatModel.DEFAULT_VERSION
            )

        client.with_options.assert_called_with(**opts_client)
        assert model.model_opts == opts_model

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_name_version", "exception", "expected_exception"),
        [
            ("claude-haiku-4-5-20251001", BadRequestError, AnthropicAPIStatusError),
            (
                "claude-haiku-4-5-20251001",
                UnprocessableEntityError,
                AnthropicAPIStatusError,
            ),
            (
                "claude-haiku-4-5-20251001",
                APIConnectionError,
                AnthropicAPIConnectionError,
            ),
            ("claude-haiku-4-5-20251001", APITimeoutError, AnthropicAPITimeoutError),
        ],
    )
    async def test_anthropic_model_error(
        self, model_name_version: str, exception: Type, expected_exception: Type
    ):
        def _client_predict(*_args, **_kwargs):
            if issubclass(exception, APITimeoutError):
                raise exception(request=Mock())

            if issubclass(exception, APIConnectionError):
                raise exception(message="exception", request=Mock())

            raise exception(message="exception", response=Mock(), body=Mock())

        model = AnthropicChatModel.from_model_name(
            model_name_version, Mock(spec=AsyncAnthropic)
        )
        model.client.messages.create = AsyncMock(side_effect=_client_predict)

        with pytest.raises(expected_exception):
            _ = await model.generate(
                messages=[
                    Message(role=Role.SYSTEM, content="hello"),
                    Message(role=Role.USER, content="bye"),
                ]
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name_version",
            "messages",
            "suggestion",
            "opts",
            "opts_model",
            "expected_opts_model",
            "expected_output",
        ),
        [
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ],
                "random_text",
                {},
                {},
                {**AnthropicChatModel.OPTS_MODEL, **{"stream": False}},
                TextGenModelOutput(
                    text="random_text",
                    score=10_000,
                    safety_attributes=SafetyAttributes(),
                ),
            ),
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ],
                "random_text",
                {"top_k": 10},
                {},
                {**AnthropicChatModel.OPTS_MODEL, **{"top_k": 10, "stream": False}},
                TextGenModelOutput(
                    text="random_text",
                    score=10_000,
                    safety_attributes=SafetyAttributes(),
                ),
            ),
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ],
                "random_text",
                {"temperature": 1},
                {},
                {
                    **AnthropicChatModel.OPTS_MODEL,
                    **{"temperature": 1, "stream": False},
                },
                TextGenModelOutput(
                    text="random_text",
                    score=10_000,
                    safety_attributes=SafetyAttributes(),
                ),
            ),
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.USER, content="write code"),
                ],
                "random_text",
                {"temperature": 1},
                {"temperature": 0.1},  # Override the temperature when calling the model
                {
                    **AnthropicChatModel.OPTS_MODEL,
                    **{"temperature": 0.1, "stream": False},
                },
                TextGenModelOutput(
                    text="random_text",
                    score=10_000,
                    safety_attributes=SafetyAttributes(),
                ),
            ),
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.USER, content="write code"),
                    Message(role=Role.ASSISTANT, content="Writing code:"),
                ],
                "random_text",
                {},
                {
                    "temperature": 0.1,
                    "top_p": 0.95,
                },  # Override the temperature when calling the model
                {
                    **AnthropicChatModel.OPTS_MODEL,
                    **{"temperature": 0.1, "top_p": 0.95, "stream": False},
                },
                TextGenModelOutput(
                    text="random_text",
                    score=10_000,
                    safety_attributes=SafetyAttributes(),
                ),
            ),
        ],
    )
    async def test_anthropic_model_generate(
        self,
        model_name_version: str,
        messages: list[Message],
        suggestion: str,
        opts: dict,
        opts_model: dict,
        expected_opts_model: dict,
        expected_output: TextGenModelOutput,
    ):
        def _client_predict(*_args, **_kwargs):
            return AMessage(
                id="msg_01PE3CarfxWEG2taV9AygzH9",
                content=[TextBlock(text=suggestion, type="text")],
                model=model_name_version,
                role="assistant",
                stop_reason="end_turn",
                stop_sequence=None,
                type="message",
                usage=Usage(input_tokens=21, output_tokens=81),
            )

        model = AnthropicChatModel.from_model_name(
            model_name_version,
            Mock(spec=AsyncAnthropic),
            **opts,
        )

        model.client.messages.create = AsyncMock(side_effect=_client_predict)

        actual_output = await model.generate(messages, **opts_model)
        # Create another dictionary to avoid modifying the original one.
        expected_opts_model = {
            **expected_opts_model,
            **{
                "model": model_name_version,
                "system": (
                    [
                        message.content
                        for message in messages
                        if message.role == Role.SYSTEM
                    ]
                    + [NOT_GIVEN]  # Use NOT_GIVEN by default
                ).pop(0),
                "messages": [
                    message.model_dump()
                    for message in messages
                    if message.role in (Role.USER, Role.ASSISTANT)
                ],
            },
        }

        model.client.messages.create.assert_called_with(
            **_create_kwargs(expected_opts_model)
        )
        assert actual_output.text == expected_output.text

    @pytest.mark.asyncio
    async def test_anthropic_model_generate_request_body(self):
        requests = []

        def _respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json={
                    "id": "msg_01PE3CarfxWEG2taV9AygzH9",
                    "type": "message",
                    "role": "assistant",
                    "model": KindAnthropicModel.CLAUDE_HAIKU_4_5.value,
                    "content": [{"type": "text", "text": "random_text"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 21, "output_tokens": 81},
                },
            )

        client = AsyncAnthropic(
            api_key="test",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_respond)),
        )
        model = AnthropicChatModel.from_model_name(
            KindAnthropicModel.CLAUDE_HAIKU_4_5, client
        )

        output = await model.generate(
            [Message(role=Role.USER, content="write code")], top_k=10
        )

        assert output.text == "random_text"
        assert requests[0]["temperature"] == 0.2
        assert requests[0]["top_k"] == 10
        assert "top_p" not in requests[0]

    @pytest.mark.asyncio
    async def test_anthropic_model_generate_instrumented(self):
        model = AnthropicChatModel(
            model_name=KindAnthropicModel.CLAUDE_HAIKU_4_5.value,
            client=Mock(spec=AsyncAnthropic),
        )
        model.client.messages.create = AsyncMock()

        with patch(
            "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
        ) as mock_watch:
            await model.generate(
                [
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ]
            )

            mock_watch.assert_called_once_with(stream=False)

    @pytest.mark.asyncio
    async def test_anthropic_model_generate_stream_instrumented(self):
        async def mock_stream(*_args, **_kwargs):
            completions = [
                RawMessageStartEvent(
                    message=AMessage(
                        id="msg_01PE3CarfxWEG2taV9AygzH9",
                        content=[],
                        model=KindAnthropicModel.CLAUDE_HAIKU_4_5.value,
                        role="assistant",
                        stop_reason=None,
                        stop_sequence=None,
                        type="message",
                        usage=Usage(input_tokens=21, output_tokens=1),
                    ),
                    type="message_start",
                ),
                RawContentBlockStartEvent(
                    content_block=TextBlock(text="", type="text"),
                    index=0,
                    type="content_block_start",
                ),
                RawContentBlockDeltaEvent(
                    delta=TextDelta(text="It's", type="text_delta"),
                    index=0,
                    type="content_block_delta",
                ),
                "break here",
            ]
            for item in completions:
                if item == "break here":
                    raise ValueError("broken")
                yield item

        model = AnthropicChatModel(
            model_name=KindAnthropicModel.CLAUDE_HAIKU_4_5.value,
            client=Mock(spec=AsyncAnthropic),
        )
        model.client.messages.create = AsyncMock(side_effect=mock_stream)

        with patch(
            "ai_gateway.instrumentators.model_requests.ModelRequestInstrumentator.watch"
        ) as mock_watch:
            watcher = Mock()
            mock_watch.return_value.__enter__.return_value = watcher

            r = await model.generate(
                messages=[
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ],
                stream=True,
            )

            # Make sure we haven't called finish before completions are consumed
            watcher.finish.assert_not_called()

            with pytest.raises(ValueError) as exc_info:
                _ = [item async for item in r]

            mock_watch.assert_called_once_with(stream=True)
            watcher.register_error.assert_called_once_with(exc_info.value)
            watcher.finish.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "model_name_version",
            "messages",
            "completion_chunks",
            "expected_chunks",
        ),
        [
            (
                "claude-haiku-4-5-20251001",
                [
                    Message(role=Role.SYSTEM, content="nice human"),
                    Message(role=Role.USER, content="write code"),
                ],
                [
                    RawMessageStartEvent(
                        message=AMessage(
                            id="msg_01PE3CarfxWEG2taV9AygzH9",
                            content=[],
                            model=KindAnthropicModel.CLAUDE_HAIKU_4_5,
                            role="assistant",
                            stop_reason=None,
                            stop_sequence=None,
                            type="message",
                            usage=Usage(input_tokens=21, output_tokens=1),
                        ),
                        type="message_start",
                    ),
                    RawContentBlockStartEvent(
                        content_block=TextBlock(text="", type="text"),
                        index=0,
                        type="content_block_start",
                    ),
                    RawContentBlockDeltaEvent(
                        delta=TextDelta(text="def hello_", type="text_delta"),
                        index=0,
                        type="content_block_delta",
                    ),
                    RawContentBlockDeltaEvent(
                        delta=TextDelta(text="world():", type="text_delta"),
                        index=0,
                        type="content_block_delta",
                    ),
                    RawContentBlockStopEvent(index=0, type="content_block_stop"),
                    RawMessageDeltaEvent(
                        delta=raw_message_delta_event.Delta(
                            stop_reason="end_turn", stop_sequence=None
                        ),
                        type="message_delta",
                        usage=MessageDeltaUsage(output_tokens=57),
                    ),
                    RawMessageStopEvent(type="message_stop"),
                ],
                [
                    "def hello_",
                    "world():",
                ],
            ),
        ],
    )
    async def test_anthropic_model_generate_stream(
        self,
        model_name_version: str,
        messages: list[Message],
        completion_chunks: list,
        expected_chunks: list[str],
    ):
        async def _stream_generator(*_args, **_kwargs):
            for chunk in completion_chunks:
                yield chunk

        model = AnthropicChatModel.from_model_name(
            model_name_version,
            Mock(spec=AsyncAnthropic),
        )

        model.client.messages.create = AsyncMock(side_effect=_stream_generator)

        actual_output = await model.generate(messages=messages, stream=True)
        expected_opts_model = {
            **AnthropicChatModel.OPTS_MODEL,
            **{
                "model": model_name_version,
                "system": "nice human",
                "messages": [{"role": Role.USER, "content": "write code"}],
                "stream": True,
            },
        }

        chunks = []
        async for content in actual_output:
            chunks += content

        assert chunks == expected_chunks

        model.client.messages.create.assert_called_with(
            **_create_kwargs(expected_opts_model)
        )
