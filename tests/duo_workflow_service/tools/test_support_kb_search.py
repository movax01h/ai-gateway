import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.support_kb_search import (
    SupportKbSearch,
    SupportKbSearchInput,
    SupportKbSearchSettings,
)

ARTICLE_SEARCH_URL = "https://support.gitlab.com/api/v2/help_center/articles/search"


def _article(index: int) -> dict:
    return {
        "id": index,
        "title": f"Article {index}",
        "html_url": f"https://support.gitlab.com/hc/en-us/articles/{index}",
        "url": f"https://support.gitlab.com/api/v2/help_center/articles/{index}.json",
        "snippet": f"Known <em>runner</em> issue {index}",
        "body": "<p>Full body that must not be returned</p>",
    }


def _expected(index: int) -> dict:
    return {
        "title": f"Article {index}",
        "url": f"https://support.gitlab.com/hc/en-us/articles/{index}",
        "snippet": f"Known runner issue {index}",
    }


@pytest.fixture(name="isolate_support_kb_env", autouse=True)
def isolate_support_kb_env_fixture(monkeypatch):
    """Keep settings from the developer's environment out of these tests."""
    prefix = SupportKbSearchSettings.model_config["env_prefix"]
    for field in SupportKbSearchSettings.model_fields:
        monkeypatch.delenv(f"{prefix}{field.upper()}", raising=False)


@pytest.fixture(name="http_client")
def http_client_fixture():
    client = MagicMock()
    client.get = AsyncMock()
    return client


@pytest.fixture(name="async_client_cls")
def async_client_cls_fixture(http_client):
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=http_client)
    ctx.__aexit__ = AsyncMock(return_value=False)

    with patch(
        "duo_workflow_service.tools.support_kb_search.httpx.AsyncClient",
        return_value=ctx,
    ) as async_client_cls:
        yield async_client_cls


@pytest.fixture(name="tool")
def tool_fixture():
    return SupportKbSearch()


def _response(status_code: int, payload: object = None) -> httpx.Response:
    request = httpx.Request("GET", ARTICLE_SEARCH_URL)
    if payload is None:
        return httpx.Response(status_code, request=request)
    return httpx.Response(status_code, json=payload, request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_results",
    [
        ({"results": [_article(1), _article(2)]}, [_expected(1), _expected(2)]),
        (
            {"results": [_article(i) for i in range(1, 7)]},
            [_expected(i) for i in range(1, 5)],
        ),
        ({"results": [], "count": 0}, []),
        ({"count": 0}, []),
        (
            {
                "results": [
                    {"id": 9, "title": "Sparse", "html_url": _article(9)["html_url"]}
                ]
            },
            [{"title": "Sparse", "url": _article(9)["html_url"], "snippet": ""}],
        ),
    ],
    ids=[
        "results",
        "capped_to_page_size",
        "empty_results",
        "missing_results",
        "sparse_article",
    ],
)
async def test_arun_returns_search_results(
    tool, http_client, async_client_cls, payload, expected_results
):
    http_client.get.return_value = _response(200, payload)

    response = await tool._arun(search="runner registration")

    assert json.loads(response) == {"search_results": expected_results}
    http_client.get.assert_awaited_once_with(
        ARTICLE_SEARCH_URL,
        params={"query": "runner registration", "per_page": 4},
    )
    timeout = async_client_cls.call_args.kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.read == 10.0
    assert timeout.connect == 2.0
    assert "follow_redirects" not in async_client_cls.call_args.kwargs


def _snippet_payload(snippet: str) -> dict:
    return {"results": [{**_article(1), "snippet": snippet}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snippet,expected_snippet",
    [
        ("Known <em>runner</em> issue", "Known runner issue"),
        ("Set &quot;concurrent&quot; to 1", 'Set "concurrent" to 1'),
        ("Don&#39;t use the shared runner", "Don't use the shared runner"),
        ("Build &amp; deploy", "Build & deploy"),
        ("Use <em>&lt;tag&gt;</em> syntax", "Use <tag> syntax"),
        ("  padded  ", "padded"),
    ],
    ids=["em_tags", "quot", "apostrophe", "amp", "escaped_tag_kept", "stripped"],
)
async def test_arun_decodes_html_entities_in_snippet(
    tool, http_client, async_client_cls, snippet, expected_snippet
):
    http_client.get.return_value = _response(200, _snippet_payload(snippet))

    response = await tool._arun(search="runner")

    assert json.loads(response)["search_results"][0]["snippet"] == expected_snippet


def _article_with_url(index: int, url) -> dict:
    article = _article(index)
    if url is None:
        del article["html_url"]
    else:
        article["html_url"] = url
    return article


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,kept",
    [
        ("https://support.gitlab.com/hc/en-us/articles/1", True),
        ("https://SUPPORT.gitlab.com/hc/en-us/articles/1", True),
        ("https://support.gitlab.com:443/hc/en-us/articles/1", True),
        ("https://evil.example.com/hc/en-us/articles/1", False),
        ("https://support.gitlab.com.evil.example.com/articles/1", False),
        ("https://evil.example.com/support.gitlab.com", False),
        ("https://support.gitlab.com@evil.example.com/articles/1", False),
        ("https://evil.com\\@support.gitlab.com/x", False),
        ("https://support.gitlab.com\\hc\\en-us\\articles\\1", False),
        ("https://user@support.gitlab.com/hc/en-us/articles/1", False),
        ("https://user:pass@support.gitlab.com/hc/en-us/articles/1", False),
        ("https://@support.gitlab.com/hc/en-us/articles/1", False),
        ("http://support.gitlab.com/hc/en-us/articles/1", False),
        ("javascript://support.gitlab.com/%0Aalert(1)", False),
        ("https://[bad/hc/en-us/articles/1", False),
        ("/hc/en-us/articles/1", False),
        ("", False),
        (None, False),
        (123, False),
    ],
    ids=[
        "matching_host",
        "host_case_insensitive",
        "explicit_port",
        "other_host",
        "host_as_subdomain_prefix",
        "host_in_path",
        "host_in_userinfo",
        "backslash_before_userinfo",
        "backslash_in_path",
        "username_on_matching_host",
        "credentials_on_matching_host",
        "empty_userinfo_on_matching_host",
        "plain_http",
        "non_http_scheme",
        "unparseable_url",
        "relative_url",
        "empty_url",
        "missing_url",
        "non_string_url",
    ],
)
async def test_arun_drops_results_outside_the_knowledge_base_host(
    tool, http_client, async_client_cls, url, kept
):
    http_client.get.return_value = _response(
        200, {"results": [_article_with_url(1, url)]}
    )

    response = await tool._arun(search="runner")

    expected = [{**_expected(1), "url": url}] if kept else []
    assert json.loads(response) == {"search_results": expected}


@pytest.mark.asyncio
@pytest.mark.usefixtures("async_client_cls")
async def test_arun_drops_all_results_when_base_url_has_no_hostname(
    tool, http_client, monkeypatch
):
    monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__BASE_URL", "/kb")
    http_client.get.return_value = _response(200, {"results": [_article(1)]})

    response = await tool._arun(search="runner")

    assert json.loads(response) == {"search_results": []}


@pytest.mark.asyncio
async def test_arun_fills_page_from_matching_host_results(
    tool, http_client, async_client_cls
):
    foreign = _article_with_url(0, "https://evil.example.com/articles/0")
    payload = {"results": [foreign, *[_article(i) for i in range(1, 7)]]}
    http_client.get.return_value = _response(200, payload)

    response = await tool._arun(search="runner")

    assert json.loads(response) == {
        "search_results": [_expected(i) for i in range(1, 5)]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "get_kwargs,error_match",
    [
        ({"return_value": _response(500)}, "knowledge base returned HTTP 500"),
        ({"return_value": _response(401)}, "knowledge base returned HTTP 401"),
        ({"return_value": _response(404)}, "knowledge base returned HTTP 404"),
        ({"return_value": _response(301)}, "knowledge base returned HTTP 301"),
        ({"return_value": _response(302)}, "knowledge base returned HTTP 302"),
        (
            {"side_effect": httpx.ConnectError("connection refused")},
            r"could not reach the knowledge base \(ConnectError\)",
        ),
        (
            {"side_effect": httpx.ReadTimeout("timed out")},
            r"could not reach the knowledge base \(ReadTimeout\)",
        ),
        (
            {
                "return_value": httpx.Response(
                    200,
                    content=b"<html>not json</html>",
                    request=httpx.Request("GET", ARTICLE_SEARCH_URL),
                )
            },
            "malformed payload",
        ),
        ({"return_value": _response(200, ["not", "a", "dict"])}, "malformed payload"),
    ],
    ids=[
        "http_500",
        "http_401",
        "http_404",
        "redirect_301",
        "redirect_302",
        "connect_error",
        "timeout",
        "invalid_json",
        "unexpected_shape",
    ],
)
@pytest.mark.usefixtures("async_client_cls")
async def test_arun_raises_tool_exception_on_error(
    tool, http_client, get_kwargs, error_match
):
    http_client.get.configure_mock(**get_kwargs)

    with pytest.raises(ToolException, match=error_match):
        await tool._arun(search="runner registration")


@pytest.mark.asyncio
async def test_settings_are_configurable(
    tool, http_client, async_client_cls, monkeypatch
):
    monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__BASE_URL", "https://kb.example.com/")
    monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__CONNECT_TIMEOUT_SECONDS", "0.5")
    http_client.get.return_value = _response(
        200,
        {
            "results": [
                {**_article(1), "html_url": "https://kb.example.com/hc/articles/1"},
                _article(2),
            ]
        },
    )

    response = await tool._arun(search="query")

    http_client.get.assert_awaited_once_with(
        "https://kb.example.com/api/v2/help_center/articles/search",
        params={"query": "query", "per_page": 4},
    )
    timeout = async_client_cls.call_args.kwargs["timeout"]
    assert timeout.read == 3.0
    assert timeout.connect == 0.5
    # Results are checked against the configured host, not the default one.
    assert json.loads(response) == {
        "search_results": [
            {**_expected(1), "url": "https://kb.example.com/hc/articles/1"}
        ]
    }


def test_tool_metadata(tool):
    assert tool.name == "gitlab_support_kb_search"
    assert tool.args_schema is SupportKbSearchInput
    assert tool.trust_level == ToolTrustLevel.UNTRUSTED_EXTERNAL
    assert tool.allowed_flows == frozenset({"support_assistant"})


@pytest.mark.parametrize(
    "guidance",
    [
        "generic terms from the error message, with identifying details removed",
        "generic error text and feature terms only",
        "tokens, secrets, hostnames, IP addresses, file paths, or personal or customer data",
    ],
)
def test_description_tells_the_model_to_keep_queries_generic(tool, guidance):
    assert guidance in " ".join(tool.description.split())


@pytest.mark.parametrize("search", ["", "x" * 501])
def test_input_rejects_empty_and_overlong_queries(search):
    with pytest.raises(ValidationError):
        SupportKbSearchInput(search=search)


@pytest.mark.parametrize("search", ["x", "x" * 500])
def test_input_accepts_queries_within_bounds(search):
    assert SupportKbSearchInput(search=search).search == search


def test_format_display_message(tool):
    message = tool.format_display_message(SupportKbSearchInput(search="test search"))

    assert message == "Searching GitLab Support KB for: 'test search'"


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, False),
        ("false", False),
        ("true", True),
        ("1", True),
    ],
)
def test_enabled_defaults_to_off_and_is_read_at_call_time(
    monkeypatch, env_value, expected
):
    if env_value is not None:
        monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", env_value)

    assert SupportKbSearchSettings().enabled is expected
    assert SupportKbSearch.is_deployed() is expected
