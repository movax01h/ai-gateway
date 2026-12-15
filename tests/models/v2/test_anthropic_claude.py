from unittest.mock import patch

import httpx2
import pytest
from anthropic import AsyncAnthropic
from anthropic.lib.credentials import AccessToken
from anthropic.lib.credentials._auth import AccessTokenAuth
from anthropic.types import RawMessageStartEvent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from ai_gateway.model_selection.models import AnthropicWorkloadIdentityParams
from ai_gateway.models.v2 import ChatAnthropic
from ai_gateway.models.v2._model_compat import PREVIOUS_ASSISTANT_CONTEXT_PREFIX
from ai_gateway.models.v2.anthropic_claude import _workload_identity_client


class TestChatAnthropic:
    @pytest.mark.parametrize(
        ("model_options", "expected_options"),
        [
            (
                {},
                {
                    "default_request_timeout": 90.0,
                    "max_retries": 1,
                    "default_headers": {"anthropic-version": "2023-06-01"},
                },
            ),
            (
                {
                    "default_request_timeout": 10,
                    "max_retries": 2,
                    "default_headers": {"anthropic-version": "2021-06-01"},
                },
                {
                    "default_request_timeout": 10,
                    "max_retries": 2,
                    "default_headers": {"anthropic-version": "2021-06-01"},
                },
            ),
        ],
    )
    def test_async_model_options(self, model_options: dict, expected_options: dict):
        model = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
            **model_options,
        )  # type: ignore[call-arg]

        assert isinstance(model._async_client, AsyncAnthropic)
        assert (
            model._async_client.timeout == expected_options["default_request_timeout"]
        )
        assert model._async_client.max_retries == expected_options["max_retries"]

        all_headers = [
            model._async_client.default_headers[h_key] == h_value
            for h_key, h_value in expected_options["default_headers"].items()
        ]
        assert all(all_headers)

    def test_unsupported_sync_methods(self):
        model = ChatAnthropic(
            async_client=AsyncAnthropic(), model="claude-3-5-sonnet-20241022"
        )

        with pytest.raises(NotImplementedError):
            model.invoke("What's your name?")

    def test_overwrite_anthropic_credentials(self):
        model = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
            anthropic_api_key="test_api_key",
            anthropic_api_url="http://anthropic.test",
        )

        assert model.anthropic_api_key.get_secret_value() == "test_api_key"
        assert model._async_client.api_key == "test_api_key"

        assert model.anthropic_api_url == "http://anthropic.test"
        assert model._async_client.base_url == "http://anthropic.test"

    def test_workload_identity_replaces_the_api_key(self, monkeypatch):
        """A federated model gets its own client: no x-api-key, bearer auth via the SDK's token
        cache, shared across instances built from the same definition."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "shared-key")
        _workload_identity_client.cache_clear()
        params = AnthropicWorkloadIdentityParams(
            federation_rule_id="fdrl_test",
            organization_id="00000000-0000-0000-0000-000000000000",
            service_account_id="svac_test",
        )

        def provider(*, force_refresh: bool = False):
            return AccessToken(token="sk-ant-oat01-x", expires_at=2**40)

        with patch(
            "ai_gateway.models.v2.anthropic_claude.anthropic_wif.credentials",
            return_value=provider,
        ):
            model = ChatAnthropic(
                async_client=AsyncAnthropic(api_key="shared-key"),
                model="claude-fable-5-1",
                workload_identity=params.model_dump(),
            )
            twin = ChatAnthropic(
                async_client=AsyncAnthropic(api_key="shared-key"),
                model="claude-fable-5-1",
                workload_identity=params,
            )

        _workload_identity_client.cache_clear()

        client = model._async_client
        assert client.api_key is None
        assert client.auth_headers == {}
        assert client.credentials is provider
        assert isinstance(client.custom_auth, AccessTokenAuth)
        assert client.default_headers["anthropic-version"] == "2023-06-01"
        assert client._token_cache is twin._async_client._token_cache

    @pytest.mark.parametrize(
        ("betas", "expected_header"),
        [
            (["beta1"], "beta1"),
            (["beta1", "beta2"], "beta1,beta2"),
            ([], None),
            (None, None),
        ],
    )
    def test_betas_configuration(self, betas, expected_header):
        model = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
            betas=betas,
        )

        if expected_header:
            assert (
                model._async_client.default_headers["anthropic-beta"] == expected_header
            )
        else:
            assert model._async_client.default_headers.get("anthropic-beta") is None

    def test_get_combined_headers_method(self, no_facilitator_key):
        model = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
        )

        headers = model._get_combined_headers()
        assert headers == {"anthropic-version": "2023-06-01"}

        model_with_betas = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
            betas=["beta1", "beta2"],
        )

        headers_with_betas = model_with_betas._get_combined_headers()

        expected_headers = {
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "beta1,beta2",
        }
        assert headers_with_betas == expected_headers

    @pytest.mark.parametrize(
        ("anthropic_api_url", "expect_facilitator_header"),
        [
            (None, True),
            ("https://api.anthropic.com", True),
            ("https://api.anthropic.com/", True),
            ("http://caching-proxy.test", False),
        ],
    )
    def test_get_combined_headers_facilitator_key_destination_guard(
        self, anthropic_api_url, expect_facilitator_header
    ):
        with patch(
            "ai_gateway.models.v2.anthropic_claude.anthropic_facilitator_headers",
            return_value={"anthropic-facilitator-key": "fake-facilitator-key"},
        ):
            model = ChatAnthropic(
                async_client=AsyncAnthropic(),
                model="claude-3-5-sonnet-20241022",
                anthropic_api_url=anthropic_api_url,
            )

            headers = model._get_combined_headers()

        if expect_facilitator_header:
            assert headers["anthropic-facilitator-key"] == "fake-facilitator-key"
        else:
            assert "anthropic-facilitator-key" not in headers

    @pytest.mark.parametrize(
        ("bind_tools_params", "expected_tools"),
        [
            (
                {"web_search_options": {}},
                [
                    {"name": "get_issue", "input_schema": []},
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 5,
                    },
                    {
                        "type": "web_fetch_20250910",
                        "name": "web_fetch",
                        "max_uses": 5,
                    },
                ],
            ),
            (
                {"web_search_options": {"blocked_domains": ["evil.com"]}},
                [
                    {"name": "get_issue", "input_schema": []},
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 5,
                        "blocked_domains": ["evil.com"],
                    },
                    {
                        "type": "web_fetch_20250910",
                        "name": "web_fetch",
                        "max_uses": 5,
                        "blocked_domains": ["evil.com"],
                    },
                ],
            ),
            ({}, [{"name": "get_issue", "input_schema": []}]),
        ],
    )
    def test_bind_tools_with_web_search_options(
        self, bind_tools_params, expected_tools
    ):
        """Test that web search and web fetch tools are added when web_search_options is in bind_tools_params."""
        chat = ChatAnthropic(
            async_client=AsyncAnthropic(),
            model="claude-3-5-sonnet-20241022",
        )

        existing_tools = [{"name": "get_issue", "parameters": []}]
        result = chat.bind_tools(
            tools=existing_tools,
            **bind_tools_params,
        )

        assert isinstance(result, Runnable)
        assert result.kwargs["tools"] == expected_tools

    @pytest.mark.parametrize(
        ("betas", "expected_betas"),
        [
            (None, ["web-fetch-2025-09-10"]),
            (
                ["context-1m-2025-08-07"],
                ["context-1m-2025-08-07", "web-fetch-2025-09-10"],
            ),
            (["web-fetch-2025-09-10"], ["web-fetch-2025-09-10"]),
        ],
    )
    def test_web_fetch_beta_is_negotiated_in_payload(self, betas, expected_betas):
        """`web_fetch` requires the `web-fetch-2025-09-10` beta.

        langchain_anthropic derives it from the bound tool type, so no explicit beta config is needed. This pins that
        behaviour: a langchain upgrade dropping it would otherwise fail only at request time against the live API.
        """
        chat = ChatAnthropic(
            async_client=AsyncAnthropic(api_key="test"),
            model="claude-3-5-sonnet-20241022",
            betas=betas,
        )

        bound = chat.bind_tools(tools=[], web_search_options={})
        payload = chat._get_request_payload(
            [HumanMessage(content="hello")], **bound.kwargs
        )

        assert payload["betas"] == expected_betas

    @pytest.mark.parametrize(
        ("model", "expect_rewrite"),
        [
            # Claude 4.6+: prefill rejected, rewritten as user context
            pytest.param("claude-sonnet-4-6", True, id="4.6-sonnet"),
            pytest.param("claude-opus-4-6", True, id="4.6-opus"),
            pytest.param("claude-opus-4-7", True, id="4.7-opus"),
            # Claude <= 4.5: prefill supported, payload untouched
            # Note: claude-opus-4-1-20250805 was removed; it is no longer in
            # models.yml and the registry lookup would return False (no prefill),
            # making a test case for it misleading.
            pytest.param("claude-opus-4-5-20251101", False, id="4.5-opus"),
            pytest.param("claude-haiku-4-5-20251001", False, id="4.5-haiku"),
        ],
    )
    def test_claude_46_prefill_workaround(self, model, expect_rewrite):
        chat = ChatAnthropic(async_client=AsyncAnthropic(api_key="test"), model=model)
        messages = [HumanMessage(content="hello"), AIMessage(content="Thought: ")]

        sent = chat._get_request_payload(messages)["messages"]

        expected_last = (
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{PREVIOUS_ASSISTANT_CONTEXT_PREFIX}Thought:",
                    }
                ],
            }
            if expect_rewrite
            else {"role": "assistant", "content": "Thought:"}
        )
        assert sent[-1] == expected_last

    @pytest.mark.parametrize(
        ("model", "expect_temperature"),
        [
            pytest.param("claude-sonnet-5-5", False, id="5.5-sonnet"),
            pytest.param("claude-opus-4-7", False, id="4.7-opus"),
            pytest.param("claude-sonnet-4-6", True, id="4.6-sonnet"),
            pytest.param("claude-sonnet-4-5-20250929", True, id="4.5-sonnet"),
        ],
    )
    def test_deprecated_temperature_is_omitted(self, model, expect_temperature):
        chat = ChatAnthropic(
            async_client=AsyncAnthropic(api_key="test-key"),
            model=model,
            temperature=0.2,
        )

        payload = chat._get_request_payload([HumanMessage(content="hello")])
        sent = {**payload, **payload.get("extra_body", {})}

        assert ("temperature" in sent) is expect_temperature

    @pytest.mark.parametrize(
        ("model", "temperature", "expected"),
        [
            # 4.6 takes the level without thinking, so its temperature stays valid.
            pytest.param(
                "claude-opus-4-6",
                0.0,
                {"temperature": 0.0, "output_config": {"effort": "high"}},
                id="4.6-opus",
            ),
            # 4.7 and later also get adaptive thinking; their temperature is already dropped.
            pytest.param(
                "claude-opus-4-8",
                0.2,
                {
                    "output_config": {"effort": "high"},
                    "thinking": {"type": "adaptive", "display": "summarized"},
                },
                id="4.8-opus",
            ),
        ],
    )
    def test_bound_reasoning_effort_becomes_output_config_effort(
        self, model, temperature, expected
    ):
        chat = ChatAnthropic(
            async_client=AsyncAnthropic(api_key="test-key"),
            model=model,
            temperature=temperature,
        )

        payload = chat._get_request_payload(
            [HumanMessage(content="hello")], reasoning_effort="high"
        )

        # langchain-anthropic 1.7+ sends `temperature` through `extra_body`.
        flat = {**payload, **payload.get("extra_body", {})}
        sent = {
            key: flat[key]
            for key in ("temperature", "output_config", "thinking")
            if key in flat
        }
        assert sent == expected
        assert "reasoning_effort" not in payload

    @pytest.mark.parametrize(
        ("model", "messages", "expected_system", "expected_messages"),
        [
            pytest.param(
                "claude-sonnet-5-5",
                [
                    HumanMessage(content="squash or merge?"),
                    AIMessage(
                        content=[
                            "",
                            {"type": "thinking", "thinking": "", "signature": "sig"},
                            "Squash keeps history linear.",
                        ]
                    ),
                    HumanMessage(content="and for a monorepo?"),
                ],
                None,
                [
                    {"role": "user", "content": "squash or merge?"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "", "signature": "sig"},
                            {"type": "text", "text": "Squash keeps history linear."},
                        ],
                    },
                    {"role": "user", "content": "and for a monorepo?"},
                ],
                id="saved_streamed_reply_from_thinking_by_default_model",
            ),
            pytest.param(
                "claude-sonnet-5-5",
                [
                    SystemMessage(
                        content=[
                            {"type": "text", "text": " "},
                            {"type": "text", "text": "You are GitLab Duo."},
                        ]
                    ),
                    HumanMessage(content="hello"),
                ],
                [{"type": "text", "text": "You are GitLab Duo."}],
                [{"role": "user", "content": "hello"}],
                id="blank_system_block",
            ),
            pytest.param(
                "claude-sonnet-5-5",
                [
                    SystemMessage(content=[{"type": "text", "text": " "}]),
                    HumanMessage(content="hello"),
                ],
                None,
                [{"role": "user", "content": "hello"}],
                id="only_blank_system_block",
            ),
            pytest.param(
                "claude-sonnet-5-5",
                [
                    HumanMessage(content="hello"),
                    AIMessage(content=["", " "]),
                    HumanMessage(content="still there?"),
                ],
                None,
                [
                    {"role": "user", "content": "hello"},
                    {"role": "user", "content": "still there?"},
                ],
                id="assistant_with_only_blank_blocks",
            ),
            pytest.param(
                "claude-sonnet-5-5",
                [
                    HumanMessage(content=[{"type": "text", "text": "hi"}, " "]),
                    AIMessage(content="ok"),
                    HumanMessage(content=["", " "]),
                    AIMessage(content="still here"),
                    HumanMessage(content="continue"),
                ],
                None,
                [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "assistant", "content": "still here"},
                    {"role": "user", "content": "continue"},
                ],
                id="user_with_only_blank_blocks",
            ),
            pytest.param(
                "claude-sonnet-5-5",
                [SystemMessage(content="  "), HumanMessage(content="hello")],
                None,
                [{"role": "user", "content": "hello"}],
                id="blank_system_string",
            ),
            pytest.param(
                "claude-haiku-4-5-20251001",
                [
                    HumanMessage(content="hello"),
                    AIMessage(content=[{"type": "text", "text": "Thought: "}, " "]),
                ],
                None,
                [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Thought:"}],
                    },
                ],
                id="blank_trailing_prefill_block",
            ),
        ],
    )
    def test_payload_has_no_blank_text_block(
        self, model, messages, expected_system, expected_messages
    ):
        chat = ChatAnthropic(async_client=AsyncAnthropic(api_key="test"), model=model)

        payload = chat._get_request_payload(messages)

        assert payload.get("system") == expected_system
        assert payload["messages"] == expected_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_refusal_keeps_stop_details(stream, anthropic_refusal_sse):
    stop_details = {
        "type": "refusal",
        "category": "reasoning_extraction",
        "explanation": "reverse engineering or duplicating model outputs",
    }
    if stream:
        response = httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=anthropic_refusal_sse(stop_details),
        )
    else:
        response = httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": "refusal",
                "stop_sequence": None,
                "stop_details": stop_details,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        )
    client = AsyncAnthropic(
        api_key="test",
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda _request: response)
        ),
    )
    chat = ChatAnthropic(
        async_client=client, model="claude-sonnet-5-5", streaming=stream
    )

    result = await chat.ainvoke("hello")

    assert result.response_metadata["stop_reason"] == "refusal"
    assert result.response_metadata["stop_details"] == stop_details
    assert result.response_metadata["id"] == "msg_1"


def _message_start_event():
    return RawMessageStartEvent.model_validate(
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        }
    )


def _chat():
    return ChatAnthropic(
        async_client=AsyncAnthropic(api_key="[REDACTED]"), model="claude-sonnet-5-5"
    )


def test_message_start_chunk_keeps_message_id():
    chunk, _ = _chat()._make_message_chunk_from_anthropic_event(
        _message_start_event(), stream_usage=True, coerce_content_to_string=True
    )

    assert chunk is not None
    assert chunk.response_metadata["id"] == "msg_1"
    assert chunk.response_metadata["model_name"] == "claude-sonnet-5-5"


def test_message_start_without_chunk_adds_no_message_id():
    chunk, _ = _chat()._make_message_chunk_from_anthropic_event(
        _message_start_event(), stream_usage=False, coerce_content_to_string=True
    )

    assert chunk is None
