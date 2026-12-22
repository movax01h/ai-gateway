import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException

from ai_gateway.model_selection.models import ModelClassProvider
from ai_gateway.models.v2.web_search_support import (
    WEB_SEARCH_MAX_PER_REQUEST,
    blocked_sites_note,
)
from duo_workflow_service.audit_events.collector import AuditEventCollector
from duo_workflow_service.audit_events.context import audit_collector_context
from duo_workflow_service.audit_events.event_types import AuditEventType
from duo_workflow_service.tools.web_search import (
    _MCP_PROTOCOL_VERSION,
    AgentCoreWebSearch,
    WebSearchInput,
    WebSearchSettings,
    _build_domain_filter,
    _extract_mcp_payload,
    _negotiated_protocol_version,
    _parse_results,
    operation_type_after,
    searches_over_limit,
    web_search_boto_session,
)
from lib.context import current_model_metadata_context
from lib.internal_events import InternalEventsClient
from lib.internal_events.event_enum import EventEnum

GATEWAY_URL = (
    "https://gw-abcdefghij.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
)

VERTEX_LITELLM_MODEL = (ModelClassProvider.LITE_LLM, "claude-sonnet-4-6", "vertex_ai")


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    """The tool tracks usage through the wired internal events client."""


@pytest.fixture(name="isolate_web_search_env", autouse=True)
def isolate_web_search_env_fixture(monkeypatch):
    """Keep settings read from the environment out of these tests.

    The test process loads the repository `.env`, so a developer who has pointed the tool at a real
    gateway would otherwise be testing against those values: anything asserting the unconfigured
    behaviour would pass in CI and fail locally, or vice versa.
    """
    prefix = WebSearchSettings.model_config["env_prefix"]
    for field in WebSearchSettings.model_fields:
        monkeypatch.delenv(f"{prefix}{field.upper()}", raising=False)


def _tool_result(results: list[dict]) -> dict:
    """Wrap results the way the connector does: a JSON string inside a content block."""
    return {
        "result": {
            "isError": False,
            "content": [
                {"type": "text", "text": json.dumps({"id": "abc", "results": results})}
            ],
        }
    }


@pytest.fixture(name="settings")
def settings_fixture():
    return WebSearchSettings(
        enabled=True,
        gateway_url=GATEWAY_URL,
        target_name="web-search-tool",
        region="us-east-1",
    )


@pytest.fixture(name="metadata")
def metadata_fixture():
    credentials = MagicMock()
    credentials.get_frozen_credentials.return_value = MagicMock(
        access_key="AKIA", secret_key="secret", token=None
    )
    session = MagicMock()
    session.get_credentials.return_value = credentials
    return {"boto_session": session}


@pytest.fixture(name="tool")
def tool_fixture(settings, metadata):
    tool = AgentCoreWebSearch(metadata=metadata)
    tool._settings = settings
    return tool


@pytest.fixture(name="mock_post")
def mock_post_fixture():
    """Patch httpx so initialize, initialized and tools/call all resolve."""

    def _make(final_payload: dict, status_code: int = 200):
        def _response(payload: dict) -> MagicMock:
            response = MagicMock(spec=httpx.Response)
            response.status_code = status_code
            response.headers = {
                "content-type": "application/json",
                "Mcp-Session-Id": "sess-1",
            }
            response.json.return_value = payload
            return response

        client = AsyncMock()
        client.post = AsyncMock(
            side_effect=[
                _response({"result": {}}),
                _response({}),
                _response(final_payload),
            ]
        )
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        return patch("httpx.AsyncClient", return_value=ctx), client

    return _make


class TestDomainFilter:
    @pytest.mark.parametrize(
        "allowed,blocked,expected",
        [
            (None, None, None),
            ([], [], None),
            (["a.com"], None, {"include": ["a.com"]}),
            (None, ["b.com"], {"exclude": ["b.com"]}),
            (["a.com"], ["b.com"], {"include": ["a.com"], "exclude": ["b.com"]}),
        ],
    )
    def test_build_domain_filter(self, allowed, blocked, expected):
        assert _build_domain_filter(allowed, blocked) == expected

    @pytest.mark.parametrize(
        "field,key", [("allowed", "include"), ("blocked", "exclude")]
    )
    def test_caps_at_100_domains(self, field, key):
        domains = [f"d{i}.com" for i in range(150)]
        result = _build_domain_filter(
            domains if field == "allowed" else None,
            domains if field == "blocked" else None,
        )
        assert len(result[key]) == 100


class TestPayloadParsing:
    def test_parses_results(self):
        results = _parse_results(
            _tool_result(
                [
                    {
                        "text": "Python 3.13 released",
                        "url": "https://example.com/py",
                        "title": "Release",
                        "publishedDate": "2024-10-07",
                    }
                ]
            )["result"]
        )
        assert len(results) == 1
        assert results[0].url == "https://example.com/py"
        assert results[0].published_date == "2024-10-07"

    def test_tolerates_missing_optional_fields(self):
        """Only `text` is guaranteed by the connector."""
        results = _parse_results(_tool_result([{"text": "snippet only"}])["result"])
        assert results[0].text == "snippet only"
        assert results[0].url is None
        assert results[0].title is None

    @pytest.mark.parametrize(
        "payload", [{"content": []}, {"content": [{"text": '{"results": []}'}]}]
    )
    def test_empty_results(self, payload):
        assert _parse_results(payload) == []

    def test_raises_on_error_flag(self):
        with pytest.raises(ToolException, match="Web search failed"):
            _parse_results({"isError": True, "content": [{"text": "boom"}]})

    def test_raises_on_malformed_json(self):
        with pytest.raises(ToolException, match="malformed payload"):
            _parse_results({"content": [{"text": "not json"}]})

    def test_extracts_sse_payload(self):
        response = MagicMock(spec=httpx.Response)
        response.headers = {"content-type": "text/event-stream"}
        response.text = 'event: message\ndata: {"result": {"ok": true}}\n\n'
        assert _extract_mcp_payload(response) == {"result": {"ok": True}}

    def test_raises_on_sse_without_data(self):
        response = MagicMock(spec=httpx.Response)
        response.headers = {"content-type": "text/event-stream"}
        response.text = "event: ping\n\n"
        with pytest.raises(ToolException, match="no data frame"):
            _extract_mcp_payload(response)


class TestQualifiedToolName:
    def test_uses_triple_underscore_target_prefix(self, settings):
        assert settings.qualified_tool_name() == "web-search-tool___WebSearch"


class TestExecute:
    @pytest.mark.asyncio
    async def test_returns_results(self, tool, mock_post):
        patcher, client = mock_post(
            _tool_result([{"text": "hit", "url": "https://a.com"}])
        )
        with patcher:
            result = await tool._execute(query="python 3.13 release date")

        assert json.loads(result)["results"][0]["url"] == "https://a.com"
        # initialize, notifications/initialized, tools/call
        assert client.post.await_count == 3

    @pytest.mark.asyncio
    async def test_sends_domain_filter_from_metadata_not_model(self, tool, mock_post):
        """The allowlist is governance: it comes from metadata, never from tool arguments."""
        tool.metadata["web_search_allowed_domains"] = ["nvd.nist.gov"]
        tool.metadata["web_search_blocked_domains"] = ["evil.example"]
        patcher, client = mock_post(_tool_result([]))

        with patcher:
            await tool._execute(query="CVE-2025-50182")

        body = json.loads(client.post.await_args_list[-1].kwargs["content"])
        assert body["params"]["arguments"]["filters"] == {
            "domainFilter": {"include": ["nvd.nist.gov"], "exclude": ["evil.example"]}
        }
        assert body["params"]["name"] == "web-search-tool___WebSearch"

    @pytest.mark.asyncio
    async def test_omits_filters_when_no_policy(self, tool, mock_post):
        patcher, client = mock_post(_tool_result([]))
        with patcher:
            await tool._execute(query="anything")

        body = json.loads(client.post.await_args_list[-1].kwargs["content"])
        assert "filters" not in body["params"]["arguments"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("blocked_domains", "expected_note"),
        [
            pytest.param(
                ["python.org", "evil.example"],
                blocked_sites_note(["python.org", "evil.example"]),
                id="denylist",
            ),
            pytest.param([], None, id="no_denylist"),
        ],
    )
    async def test_tells_the_model_which_sites_are_blocked(
        self, tool, mock_post, blocked_domains, expected_note
    ):
        tool.metadata["web_search_blocked_domains"] = blocked_domains
        patcher, _ = mock_post(_tool_result([{"text": "hit", "url": "https://a.com"}]))

        with patcher:
            result = json.loads(await tool._execute(query="python 3.13 what's new"))

        assert result["results"] == [{"text": "hit", "url": "https://a.com"}]
        assert result.get("note") == expected_note
        assert next(iter(result)) == ("note" if expected_note else "results")

    @pytest.mark.asyncio
    async def test_forwards_max_results(self, tool, mock_post):
        patcher, client = mock_post(_tool_result([]))
        with patcher:
            await tool._execute(query="q", max_results=25)

        body = json.loads(client.post.await_args_list[-1].kwargs["content"])
        assert body["params"]["arguments"]["maxResults"] == 25

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query,expected",
        [
            ("", "must not be empty"),
            ("   ", "must not be empty"),
            ("x" * 201, "at most 200"),
        ],
    )
    async def test_rejects_invalid_query(self, tool, query, expected):
        with pytest.raises(ToolException, match=expected):
            await tool._execute(query=query)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "overrides,expected",
        [
            ({"enabled": False}, "not enabled"),
            ({"gateway_url": ""}, "not configured"),
            ({"target_name": ""}, "not configured"),
        ],
    )
    async def test_requires_configuration(self, tool, settings, overrides, expected):
        for key, value in overrides.items():
            setattr(settings, key, value)
        with pytest.raises(ToolException, match=expected):
            await tool._execute(query="q")

    @pytest.mark.asyncio
    async def test_raises_on_http_error(self, tool, mock_post):
        patcher, _ = mock_post(_tool_result([]), status_code=403)
        with patcher, pytest.raises(ToolException, match="HTTP 403"):
            await tool._execute(query="q")

    @pytest.mark.asyncio
    async def test_raises_on_jsonrpc_error(self, tool, mock_post):
        patcher, _ = mock_post({"error": {"code": -32602, "message": "bad params"}})
        with patcher, pytest.raises(ToolException, match="bad params"):
            await tool._execute(query="q")

    @pytest.mark.asyncio
    async def test_raises_without_aws_session(self, tool, mock_post):
        tool.metadata = {}
        patcher, _ = mock_post(_tool_result([]))
        with patcher, pytest.raises(ToolException, match="missing AWS session"):
            await tool._execute(query="q")

    @pytest.mark.asyncio
    async def test_signs_request_with_sigv4(self, tool, mock_post):
        patcher, client = mock_post(_tool_result([]))
        with patcher:
            await tool._execute(query="q")

        headers = client.post.await_args_list[-1].kwargs["headers"]
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "bedrock-agentcore" in headers["Authorization"]
        assert headers["MCP-Protocol-Version"] == _MCP_PROTOCOL_VERSION


class TestDisplayMessage:
    def test_format_display_message(self, tool):
        message = tool.format_display_message(WebSearchInput(query="urllib3 CVE"))
        assert message == "Searched the web for: urllib3 CVE"


class TestDisplaySources:
    def test_lists_http_results(self, tool):
        output = json.dumps(
            {
                "results": [
                    {
                        "url": "https://docs.gitlab.com/",
                        "title": "GitLab Docs",
                        "text": "snippet",
                    },
                    {"url": "https://about.gitlab.com/"},
                    {"url": "ftp://example.com/file", "title": "FTP"},
                ]
            }
        )

        assert tool.display_sources(output) == [
            {"title": "GitLab Docs", "url": "https://docs.gitlab.com/"},
            {"title": "https://about.gitlab.com/", "url": "https://about.gitlab.com/"},
        ]

    @pytest.mark.parametrize(
        "output",
        [
            "not json",
            None,
            json.dumps(["https://docs.gitlab.com/"]),
            json.dumps({"error": "boom"}),
        ],
    )
    def test_warns_when_output_is_unreadable(self, tool, output):
        with patch("duo_workflow_service.tools.web_search.log") as log:
            assert tool.display_sources(output) == []

        log.warning.assert_called_once_with(
            "AgentCore web search output could not be read for sources"
        )

    def test_no_sources_for_empty_results(self, tool):
        with patch("duo_workflow_service.tools.web_search.log") as log:
            assert tool.display_sources(json.dumps({"results": []})) == []

        log.warning.assert_not_called()


def _model_metadata(provider, model, custom_llm_provider):
    metadata = MagicMock()
    metadata.llm_definition.model_class_provider = provider
    metadata.llm_definition.params.model = model
    metadata.llm_definition.params.custom_llm_provider = custom_llm_provider
    metadata.llm_definition.provider = "Gemini Enterprise Agent Platform"
    return metadata


@pytest.fixture(name="resolved_model")
def resolved_model_fixture(request):
    """Set the resolved model, as `(model_class_provider, model, custom_llm_provider)`, or None for no resolved model.

    Litellm routes are decided per model rather than per provider, so the params matter here.
    """
    param = getattr(request, "param", None)
    metadata = None if param is None else _model_metadata(*param)
    token = current_model_metadata_context.set(metadata)
    yield param
    current_model_metadata_context.reset(token)


class TestProtocolVersionNegotiation:
    @staticmethod
    def _response(payload):
        return httpx.Response(
            200, json=payload, headers={"content-type": "application/json"}
        )

    def test_uses_version_named_by_server(self):
        """A live AgentCore gateway accepts an `initialize` offering a version it does not support.

        It answers with its own version and only rejects the mismatch on the next request, so the server's choice has to
        be echoed rather than assumed.
        """
        response = self._response({"result": {"protocolVersion": "2030-01-01"}})

        assert _negotiated_protocol_version(response) == "2030-01-01"

    @pytest.mark.parametrize(
        "payload",
        [
            {"result": {}},
            {"result": {"protocolVersion": ""}},
            {"result": {"protocolVersion": None}},
            {"result": {"protocolVersion": 20250326}},
            {},
        ],
    )
    def test_falls_back_when_server_gives_no_usable_version(self, payload):
        response = self._response(payload)

        assert _negotiated_protocol_version(response) == _MCP_PROTOCOL_VERSION

    def test_falls_back_on_unparseable_body(self):
        response = httpx.Response(
            200, content=b"not json", headers={"content-type": "application/json"}
        )

        assert _negotiated_protocol_version(response) == _MCP_PROTOCOL_VERSION

    @pytest.mark.asyncio
    async def test_negotiated_version_is_sent_on_later_requests(self, tool, mock_post):
        patcher, client = mock_post(_tool_result([]))
        with patcher:
            client.post.side_effect = None
            client.post.return_value = self._response(
                {"result": {"protocolVersion": "2030-01-01"}}
            )
            await tool._execute(query="q")

        versions = [
            call.kwargs["headers"]["MCP-Protocol-Version"]
            for call in client.post.await_args_list
        ]
        # The opening offer, then the server's choice for every subsequent request.
        assert versions[0] == _MCP_PROTOCOL_VERSION
        assert versions[1:] == ["2030-01-01"] * (len(versions) - 1)


class TestBotoSession:
    @pytest.fixture(autouse=True)
    def clear_session_cache(self):
        """The factory is cached for reuse across workflows, so each case needs a cold cache."""
        web_search_boto_session.cache_clear()
        yield
        web_search_boto_session.cache_clear()

    @pytest.mark.parametrize("enabled", [True, False])
    def test_session_built_only_when_enabled(self, enabled):
        with patch(
            "duo_workflow_service.tools.web_search.WebSearchSettings"
        ) as mock_settings:
            mock_settings.return_value.enabled = enabled

            session = web_search_boto_session()

        assert (session is not None) is enabled

    def test_session_is_reused(self):
        with patch(
            "duo_workflow_service.tools.web_search.WebSearchSettings"
        ) as mock_settings:
            mock_settings.return_value.enabled = True

            assert web_search_boto_session() is web_search_boto_session()

    def test_credentials_come_from_default_provider_chain(self):
        """Bedrock models are already credentialed this way, so web search inherits the same chain."""
        with patch(
            "duo_workflow_service.tools.web_search.WebSearchSettings"
        ) as mock_settings:
            mock_settings.return_value.enabled = True

            with patch(
                "duo_workflow_service.tools.web_search.boto3.Session"
            ) as mock_session:
                web_search_boto_session()

        mock_session.assert_called_once_with()


_OPTED_IN = {"web_search_enabled": True, "web_search_allowed_for_group": True}


class TestIsAvailable:
    @pytest.mark.parametrize(
        ("capable", "config", "expected"),
        [
            (True, _OPTED_IN, True),
            (True, {**_OPTED_IN, "web_search_enabled": False}, False),
            (True, {**_OPTED_IN, "web_search_allowed_for_group": False}, False),
            (False, _OPTED_IN, False),
            (True, {}, False),
        ],
        ids=[
            "opted_in",
            "user_off",
            "group_off",
            "client_incapable",
            "unset",
        ],
    )
    def test_offered_only_when_the_session_may_search(self, capable, config, expected):
        """Independent of the model and the gateway: the binding picks native or this tool."""
        with patch(
            "duo_workflow_service.tools.web_search.is_client_capable",
            return_value=capable,
        ):
            assert AgentCoreWebSearch.is_available(config) is expected

    @pytest.mark.parametrize(
        "env,expected",
        [
            (
                {
                    "ENABLED": "true",
                    "GATEWAY_URL": GATEWAY_URL,
                    "TARGET_NAME": "websearch",
                },
                True,
            ),
            # Nothing set: the state every deployment starts in.
            ({}, False),
            # Switched off, however complete the rest of the configuration is.
            (
                {
                    "ENABLED": "false",
                    "GATEWAY_URL": GATEWAY_URL,
                    "TARGET_NAME": "websearch",
                },
                False,
            ),
            # Half-configured: enabling without a gateway to call must not run the tool.
            ({"ENABLED": "true", "TARGET_NAME": "websearch"}, False),
            ({"ENABLED": "true", "GATEWAY_URL": GATEWAY_URL}, False),
        ],
        ids=["configured", "unset", "disabled", "no_gateway_url", "no_target_name"],
    )
    def test_runs_locally_only_with_a_configured_gateway(
        self, env, expected, monkeypatch
    ):
        """Without a gateway the binding drops the tool for models that can't search natively."""
        for key, value in env.items():
            monkeypatch.setenv(f"DUO_WORKFLOW_WEB_SEARCH__{key}", value)

        assert AgentCoreWebSearch(metadata={}).locally_available is expected


class TestSigning:
    @pytest.mark.parametrize(
        "session,expected",
        [
            (None, "missing AWS session"),
            # A session exists but resolves to nothing: the deployment set no credentials at all, or
            # the provider chain came up empty.
            ("empty", "missing AWS credentials"),
        ],
        ids=["no_session", "no_credentials"],
    )
    def test_unusable_credentials_raise_tool_exception(
        self, settings, session, expected
    ):
        """Signing cannot proceed without credentials, and must say which part is missing.

        `bind_web_search` keeps an unconfigured deployment from reaching this, so hitting it means the settings and the
        AWS environment disagree — worth an error that names the difference.
        """
        metadata = {}
        if session == "empty":
            boto_session = MagicMock()
            boto_session.get_credentials.return_value = None
            metadata = {"boto_session": boto_session}

        tool = AgentCoreWebSearch(metadata=metadata)
        tool._settings = settings

        with pytest.raises(ToolException, match=expected):
            tool._credentials()

    @pytest.mark.asyncio
    async def test_credentials_resolved_off_the_event_loop(self, tool):
        """Credential resolution must not run inline on the event loop.

        The provider chain can make a blocking network call (assume-role, or a refresh near expiry), which would stall
        every other coroutine in the process for its duration.
        """
        with patch(
            "duo_workflow_service.tools.web_search.asyncio.to_thread",
            new=AsyncMock(side_effect=lambda func, *args: func(*args)),
        ) as mock_to_thread:
            await tool._signed_headers("{}", None)

        mock_to_thread.assert_awaited_once_with(tool._credentials)

    @pytest.mark.asyncio
    async def test_signature_is_computed_over_the_body(self, tool):
        """Each request needs its own signature, which is why the MCP SDK's transport is unusable."""
        first = await tool._signed_headers('{"method":"initialize"}', None)
        second = await tool._signed_headers('{"method":"tools/call"}', None)

        assert first["Authorization"] != second["Authorization"]
        assert "AWS4-HMAC-SHA256" in first["Authorization"]


class TestTransportErrors:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            httpx.ConnectTimeout("timed out"),
            httpx.ReadTimeout("timed out"),
            httpx.ConnectError("refused"),
            httpx.RemoteProtocolError("disconnected"),
        ],
        ids=lambda error: type(error).__name__,
    )
    async def test_transport_failure_raises_tool_exception(self, tool, error):
        """A single-region gateway called from every other region will time out sometimes.

        Those failures have to reach the agent as `ToolException`, like every other error this tool
        raises; a raw httpx exception escapes the tool's contract and leaks internals to the caller.
        """
        client = AsyncMock()
        client.post = AsyncMock(side_effect=error)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client

        with patch("httpx.AsyncClient", return_value=ctx):
            with pytest.raises(ToolException) as exc_info:
                await tool._execute("gitlab ci syntax")

        assert type(error).__name__ in str(exc_info.value)
        assert "gitlab ci syntax" not in str(exc_info.value)


class TestLogging:
    """These lines are how an operator confirms a search went to AgentCore."""

    @pytest.fixture(name="captured_log")
    def captured_log_fixture(self):
        with patch("duo_workflow_service.tools.web_search.log") as log:
            yield log

    @staticmethod
    def _entry(captured_log, event: str):
        return next(
            call for call in captured_log.info.call_args_list if call.args[0] == event
        )

    @pytest.mark.asyncio
    async def test_logs_gateway_request(self, tool, mock_post, captured_log):
        patcher, _ = mock_post(_tool_result([{"text": "hit"}]))

        with patcher:
            await tool._execute(query="latest rails version", max_results=5)

        assert self._entry(
            captured_log, "Calling AgentCore web search gateway"
        ).kwargs == {
            "gateway_host": "gw-abcdefghij.gateway.bedrock-agentcore.us-east-1.amazonaws.com",
            "gateway_tool": "web-search-tool___WebSearch",
            "region": "us-east-1",
            "max_results": 5,
            "domain_filtered": False,
        }

    @pytest.mark.asyncio
    async def test_logs_completion_with_duration(self, tool, mock_post, captured_log):
        patcher, _ = mock_post(_tool_result([{"text": "a"}, {"text": "b"}]))

        with patcher:
            await tool._execute(query="latest rails version")

        entry = self._entry(captured_log, "AgentCore web search completed")
        assert entry.kwargs["result_count"] == 2
        assert entry.kwargs["domain_filtered"] is False
        assert entry.kwargs["duration_s"] >= 0

    @pytest.mark.asyncio
    async def test_reports_domain_filtering_on_both_lines(
        self, tool, mock_post, captured_log
    ):
        """Whether governance actually applied is the point of the field, so both lines carry it."""
        tool.metadata["web_search_allowed_domains"] = ["docs.gitlab.com"]
        patcher, _ = mock_post(_tool_result([]))

        with patcher:
            await tool._execute(query="ci rules keyword")

        assert all(
            call.kwargs["domain_filtered"] for call in captured_log.info.call_args_list
        )

    @pytest.mark.asyncio
    async def test_does_not_log_the_query(self, tool, mock_post, captured_log):
        """Queries are user content, so they belong in the UI message, not in logs."""
        patcher, _ = mock_post(_tool_result([]))

        with patcher:
            await tool._execute(query="unreleased codename acquisition")

        assert "unreleased codename acquisition" not in str(captured_log.mock_calls), (
            "search query text leaked into the logs"
        )


class TestAuditEvent:
    @pytest.fixture(name="collector")
    def collector_fixture(self):
        collector = AuditEventCollector(
            client=MagicMock(), workflow_id="42", flush_interval_seconds=1_000
        )
        token = audit_collector_context.set(collector)
        try:
            yield collector
        finally:
            audit_collector_context.reset(token)

    @staticmethod
    def _captured(collector):
        return collector._buffer  # pylint: disable=protected-access

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resolved_model", [VERTEX_LITELLM_MODEL], indirect=True)
    async def test_records_query(self, tool, mock_post, collector, resolved_model):
        patcher, _ = mock_post(_tool_result([]))
        with patcher:
            await tool._execute(query="CVE-2025-50182")

        events = self._captured(collector)
        assert len(events) == 1
        assert events[0].event_type == AuditEventType.AI_WEB_SEARCH_INVOKED
        assert events[0].workflow_id == "42"
        assert (
            events[0].model_name,
            events[0].provider,
            events[0].search_source,
        ) == ("claude-sonnet-4-6", "Gemini Enterprise Agent Platform", "agentcore")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("query", "expected_events"),
        [
            pytest.param("q", 1, id="gateway-failure-still-records"),
            pytest.param("   ", 0, id="query-rejected-before-any-call"),
        ],
    )
    async def test_records_once_the_call_is_outbound(
        self, tool, mock_post, collector, query, expected_events
    ):
        """The event marks an attempted egress, so only local validation can prevent it."""
        patcher, _ = mock_post({}, status_code=500)
        with patcher, pytest.raises(ToolException):
            await tool._execute(query=query)

        assert len(self._captured(collector)) == expected_events

    @pytest.mark.asyncio
    async def test_no_collector_does_not_break_the_search(self, tool, mock_post):
        patcher, _ = mock_post(_tool_result([{"text": "hit", "url": "https://a.com"}]))
        with patcher:
            result = await tool._execute(query="q")

        assert json.loads(result)["results"][0]["url"] == "https://a.com"


class TestUsageEvent:
    @pytest.fixture(name="internal_event_client")
    def internal_event_client_fixture(self, mock_duo_workflow_service_container):
        client = MagicMock(spec=InternalEventsClient)
        with mock_duo_workflow_service_container.internal_event.client.override(client):
            yield client

    @staticmethod
    def _tracked(client):
        return [
            call.kwargs
            for call in client.track_event.call_args_list
            if call.kwargs["event_name"] == EventEnum.WEB_TOOL_INVOKED.value
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resolved_model", [VERTEX_LITELLM_MODEL], indirect=True)
    async def test_tracks_a_completed_search(
        self, tool, mock_post, internal_event_client, resolved_model
    ):
        patcher, _ = mock_post(_tool_result([]))
        with patcher:
            await tool._execute(query="CVE-2025-50182")

        [event] = self._tracked(internal_event_client)
        properties = event["additional_properties"]
        assert (properties.label, properties.property) == ("agentcore", "web_search")
        assert properties.extra["status"] == "success"
        assert (event["model_name"], event["model_provider"]) == (
            "claude-sonnet-4-6",
            "Gemini Enterprise Agent Platform",
        )
        assert "CVE-2025-50182" not in str(event)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("query", "expected_statuses"),
        [
            pytest.param("q", ["failure"], id="gateway-failure"),
            pytest.param("   ", [], id="query-rejected-before-any-call"),
        ],
    )
    async def test_tracks_a_failed_search_once_it_reached_the_gateway(
        self, tool, mock_post, internal_event_client, query, expected_statuses
    ):
        patcher, _ = mock_post({}, status_code=500)
        with patcher, pytest.raises(ToolException):
            await tool._execute(query=query)

        assert [
            e["additional_properties"].extra["status"]
            for e in self._tracked(internal_event_client)
        ] == expected_statuses

    @pytest.mark.asyncio
    async def test_tracks_a_failure_when_the_gateway_returns_an_unexpected_body(
        self, tool, mock_post, internal_event_client
    ):
        """A 200 with a body we cannot read is still a failed search."""
        patcher, _ = mock_post({"result": {"content": ["not-a-content-block"]}})
        with patcher, pytest.raises(AttributeError):
            await tool._execute(query="q")

        assert [
            e["additional_properties"].extra["status"]
            for e in self._tracked(internal_event_client)
        ] == ["failure"]


def _response(prefix: str, *tool_names: str) -> list[AIMessage | ToolMessage]:
    calls = [
        {"id": f"{prefix}-{i}", "name": name, "args": {}}
        for i, name in enumerate(tool_names)
    ]
    return [
        AIMessage(content="", tool_calls=calls),
        *(ToolMessage(content="result", tool_call_id=c["id"]) for c in calls),
    ]


@pytest.mark.parametrize(
    ("earlier", "current", "expected"),
    [
        ([], ["web_search"] * 5, set()),
        ([], ["web_search"] * 3 + ["a"] + ["web_search"] * 3, {6}),
        (
            _response("r0", "web_search", "a") + _response("r1", *["web_search"] * 3),
            ["web_search"] * 3,
            {2},
        ),
        (
            _response("r1", *["web_search"] * 3) + _response("r2", *["web_search"] * 2),
            ["web_search"],
            {0},
        ),
        (_response("r1", "web_search", "a"), ["web_search"] * 5, set()),
        (
            _response("r1", *["web_search"] * 5) + [HumanMessage(content="next")],
            ["web_search"] * 5,
            set(),
        ),
    ],
    ids=[
        "at_limit",
        "over_limit_skips_only_searches",
        "count_stops_at_billed_response",
        "limit_shared_across_search_only_chain",
        "reset_after_billed_mixed_response",
        "reset_after_user_message",
    ],
)
def test_searches_over_limit(earlier, current, expected):
    current_response = _response("now", *current)[0]
    toolset = {"web_search": MagicMock(AgentCoreWebSearch), "a": MagicMock()}

    assert (
        searches_over_limit(
            [*earlier, current_response], current_response.tool_calls, toolset
        )
        == expected
    )


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        (
            [HumanMessage(content="Latest Rails?"), *_response("a", "web_search")],
            "web_search_agentcore",
        ),
        (
            [
                HumanMessage(content="Latest Rails?"),
                *_response("a", "web_search", "web_search"),
            ],
            "web_search_agentcore",
        ),
        (_response("a", "web_search", "read_file"), None),
        (_response("a", "read_file"), None),
        (
            [*_response("a", "web_search"), HumanMessage(content="Something else")],
            None,
        ),
        (
            [
                *_response("a", *["web_search"] * WEB_SEARCH_MAX_PER_REQUEST),
                *_response("b", "web_search"),
            ],
            "web_search_agentcore",
        ),
        (
            [
                *_response("a", *["web_search"] * WEB_SEARCH_MAX_PER_REQUEST),
                *_response("b", "web_search"),
                *_response("c", "web_search"),
            ],
            None,
        ),
        (
            [
                *_response("a", *["web_search"] * (WEB_SEARCH_MAX_PER_REQUEST - 1)),
                *_response("b", "web_search", "web_search"),
            ],
            "web_search_agentcore",
        ),
        (
            [
                HumanMessage(content="Latest Rails?"),
                AIMessage(
                    content=[
                        {"type": "server_tool_use", "id": "s1", "name": "web_search"},
                        {"type": "web_search_tool_result", "tool_use_id": "s1"},
                    ]
                ),
            ],
            None,
        ),
        ([ToolMessage(content="results", tool_call_id="1")], None),
        ([], None),
    ],
    ids=[
        "after_agentcore_search",
        "after_parallel_agentcore_searches",
        "after_search_mixed_with_other_tool",
        "after_other_tool",
        "new_user_message_after_search",
        "after_first_fully_skipped_response",
        "after_repeated_fully_skipped_response",
        "after_some_searches_skipped",
        "after_native_search",
        "tool_result_without_ai_message",
        "empty_history",
    ],
)
def test_operation_type_after(history, expected):
    toolset = {"web_search": MagicMock(AgentCoreWebSearch), "read_file": MagicMock()}

    assert operation_type_after(history, toolset) == expected


def test_operation_type_after_other_tool_named_web_search():
    assert (
        operation_type_after(_response("a", "web_search"), {"web_search": MagicMock()})
        is None
    )
