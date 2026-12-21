import pytest
from langchain_core.messages import AIMessage, HumanMessage
from structlog.testing import capture_logs

from ai_gateway.models.v2.web_search_support import WEB_SEARCH_MAX_PER_REQUEST
from duo_workflow_service.entities.server_tool_blocks import (
    _MAX_USES_EXCEEDED_ERROR_CODE,
    _SEARCH_UNFINISHED_CARD_TEXT,
    BLOCKED_WEBSITE_MESSAGE,
    SEARCH_LIMIT_REACHED_CARD_TEXT,
    AgentTextSegment,
    ServerToolBoundary,
    ServerToolResults,
    _blocked_pages_note,
    _is_anthropic_server_tool_result_block,
    _is_anthropic_server_tool_use_block,
    _on_denylist,
    discarded_server_tool_cards,
    fetched_urls,
    native_web_call,
    split_content_around_server_tools,
    warn_unmatched_server_tool_results,
)
from duo_workflow_service.entities.state import MessageTypeEnum, ToolStatus
from tests.duo_workflow_service.ui_chat_log_contract import (
    assert_client_valid_tool_info,
)


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"}, True),
        ({"type": "tool_use", "id": "toolu_1", "name": "read_file"}, False),
        ({"type": "text", "text": "hello"}, False),
        ({"type": "web_search_tool_result", "tool_use_id": "srvtu_1"}, False),
        ({}, False),
        ("not-a-dict", False),
        (None, False),
    ],
)
def test_is_anthropic_server_tool_use_block(block, expected):
    assert _is_anthropic_server_tool_use_block(block) is expected


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"type": "web_search_tool_result", "tool_use_id": "srvtu_1"}, True),
        ({"type": "web_fetch_tool_result", "tool_use_id": "srvtu_1"}, True),
        ({"type": "code_execution_tool_result", "tool_use_id": "srvtu_1"}, True),
        ({"type": "tool_result", "tool_use_id": "toolu_1"}, False),
        ({"type": "server_tool_use", "id": "srvtu_1"}, False),
        ({"type": "text", "text": "hello"}, False),
        ({}, False),
        ("not-a-dict", False),
    ],
)
def test_is_anthropic_server_tool_result_block(block, expected):
    assert _is_anthropic_server_tool_result_block(block) is expected


def test_build_ui_chat_log_anthropic_pending_without_result():
    use_block = {
        "type": "server_tool_use",
        "id": "srvtu_1",
        "name": "web_search",
        "input": {"query": "latest AI research"},
    }

    entry = ServerToolResults([use_block]).build_ui_chat_log(use_block)

    assert entry["message_type"] == MessageTypeEnum.TOOL
    assert entry["message_sub_type"] == "web_search"
    assert entry["status"] == ToolStatus.PENDING
    assert entry["content"] == "Using web_search"
    assert entry["message_id"] == "srvtu_1"
    assert entry["tool_info"]["name"] == "web_search"
    assert entry["tool_info"]["args"] == {"query": "latest AI research"}
    # No result yet -> no tool_response key.
    assert "tool_response" not in entry["tool_info"]


@pytest.mark.parametrize(
    ("partial_json", "args"),
    [
        ('{"url": "https://x"}', {"url": "https://x"}),
        ('{"url": "https:', {}),
    ],
)
def test_build_ui_chat_log_anthropic_reads_streamed_input(partial_json, args):
    use_block = {
        "type": "server_tool_use",
        "id": "srvtu_1",
        "name": "web_fetch",
        "input": {},
        "partial_json": partial_json,
    }

    entry = ServerToolResults([use_block]).build_ui_chat_log(use_block)

    assert entry["tool_info"]["args"] == args


def test_build_ui_chat_log_anthropic_success_with_result():
    result_content = [{"type": "web_search_result", "url": "https://x", "title": "X"}]
    content = [
        {
            "type": "server_tool_use",
            "id": "srvtu_1",
            "name": "web_search",
            "input": {"query": "gitlab duo"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtu_1",
            "content": result_content,
        },
    ]

    entry = ServerToolResults(content).build_ui_chat_log(
        content[0], component_name="chat"
    )

    assert entry["status"] == ToolStatus.SUCCESS
    assert entry["message_id"] == "srvtu_1"
    assert entry["component_name"] == "chat"
    # Rendered as a string, not stored as the result list: the CLI and IDE
    # validate tool_response as a string and drop the chat log otherwise.
    assert entry["tool_info"]["tool_response"] == "X: https://x"
    assert_client_valid_tool_info(entry["tool_info"])


def test_build_ui_chat_log_anthropic_defaults_for_missing_fields():
    entry = ServerToolResults([]).build_ui_chat_log({"type": "server_tool_use"})

    assert entry["message_sub_type"] == "server_tool"
    assert entry["tool_info"]["name"] == "server_tool"
    assert entry["tool_info"]["args"] == {}
    assert entry["message_id"] is None


_PAIRED = [
    {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
    {"type": "web_search_tool_result", "tool_use_id": "srvtu_1", "content": []},
]
_EMPTY_SEARCH = [
    {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "sources": []},
    }
]


@pytest.mark.parametrize(
    "content",
    [pytest.param(_PAIRED, id="anthropic"), pytest.param(_EMPTY_SEARCH, id="openai")],
)
def test_build_ui_chat_log_omits_an_empty_tool_response(content):
    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    assert entry["status"] == ToolStatus.SUCCESS
    assert "tool_response" not in entry["tool_info"]
    assert "sources" not in entry["tool_info"]


def test_build_ui_chat_log_result_never_carries_raw_content():
    leaked_token = "gh" + "p_" + "1234567890abcdefghijklmnopqrstuvwxyz"
    content = [
        {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtu_1",
            "content": [
                {"type": "web_search_result", "snippet": f"token {leaked_token}"}
            ],
        },
    ]

    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    # A web_search_result block with no text and no url renders as a marker,
    # and nothing inside it -- a leaked token included -- reaches the card.
    tool_response = entry["tool_info"]["tool_response"]
    assert isinstance(tool_response, str)
    assert leaked_token not in tool_response


def test_build_ui_chat_log_lists_the_sources_by_title_and_url():
    """The card the CLI and IDE show for a web search names the sources, not N identical markers."""
    content = [
        {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtu_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://docs.example/a",
                    "title": "A",
                    "encrypted_content": "Q" * 40,
                },
                {"type": "web_search_result", "url": "https://docs.example/b"},
            ],
        },
    ]

    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    assert entry["tool_info"]["tool_response"] == (
        "A: https://docs.example/a\nhttps://docs.example/b"
    )


_ANTHROPIC_SOURCES = [
    {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
    {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtu_1",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://docs.example/a",
                "title": "A",
                "encrypted_content": "Q" * 40,
                "page_age": "1 day",
            },
            {"type": "web_search_result", "url": "javascript:alert(1)", "title": "X"},
            {"type": "web_search_result", "url": "ftp://docs.example/c", "title": "Z"},
            {"type": "web_search_result", "url": "data:text/html,x", "title": "D"},
            {"type": "web_search_result", "url": "http://[not-closed", "title": "Y"},
            {"type": "web_search_result", "url": "HTTPS://docs.example/b"},
            {"type": "web_search_result", "url": "https://docs.example/e", "title": ""},
        ],
    },
]
_OPENAI_SOURCES = [
    {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {
            "type": "search",
            "sources": [
                {"type": "url", "url": "https://docs.example/a", "title": "A"},
                {"type": "url", "url": "javascript:alert(1)", "title": "X"},
                {"type": "url", "url": "ftp://docs.example/c", "title": "Z"},
                {"type": "url", "url": "data:text/html,x", "title": "D"},
                {"type": "url", "url": "http://[not-closed", "title": "Y"},
                {"type": "url", "url": "HTTPS://docs.example/b"},
                {"type": "url", "url": "https://docs.example/e", "title": ""},
            ],
        },
    }
]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_ANTHROPIC_SOURCES, id="anthropic"),
        pytest.param(_OPENAI_SOURCES, id="openai"),
    ],
)
def test_build_ui_chat_log_carries_the_sources_for_the_web_card(content):
    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    # Only title and http(s) url, scheme in any case; a malformed url must not raise.
    # A missing or empty title falls back to the url.
    assert entry["tool_info"]["sources"] == [
        {"title": "A", "url": "https://docs.example/a"},
        {"title": "Y", "url": "http://[not-closed"},
        {"title": "HTTPS://docs.example/b", "url": "HTTPS://docs.example/b"},
        {"title": "https://docs.example/e", "url": "https://docs.example/e"},
    ]
    assert isinstance(entry["tool_info"]["tool_response"], str)
    assert_client_valid_tool_info(entry["tool_info"])


def test_build_ui_chat_log_redacts_secrets_in_the_query_and_sources():
    token = "glpat-AAAAABBBBCCCCDDDDEEEE"
    content = [
        {
            "type": "server_tool_use",
            "id": "srvtu_1",
            "name": "web_search",
            "input": {"query": f"use {token}"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtu_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": f"https://docs.example/a?token={token}",
                    "title": f"Token {token}",
                },
            ],
        },
    ]

    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    assert entry["tool_info"]["args"] == {"query": "use [REDACTED]"}
    assert entry["tool_info"]["sources"] == [
        {"title": "Token [REDACTED]", "url": "https://docs.example/a?token=[REDACTED]"}
    ]


@pytest.mark.parametrize(
    ("tool", "error_code", "expected"),
    [
        ("web_search", _MAX_USES_EXCEEDED_ERROR_CODE, SEARCH_LIMIT_REACHED_CARD_TEXT),
        ("web_fetch", _MAX_USES_EXCEEDED_ERROR_CODE, SEARCH_LIMIT_REACHED_CARD_TEXT),
        ("web_search", "too_many_requests", "too_many_requests"),
    ],
)
def test_build_ui_chat_log_maps_only_the_limit_error(tool, error_code, expected):
    content = [
        {"type": "server_tool_use", "id": "srvtu_1", "name": tool},
        {
            "type": f"{tool}_tool_result",
            "tool_use_id": "srvtu_1",
            "content": {"type": f"{tool}_tool_result_error", "error_code": error_code},
        },
    ]

    entry = ServerToolResults(content).build_ui_chat_log(content[0])

    assert entry["status"] == ToolStatus.FAILURE
    assert entry["tool_info"]["tool_response"] == expected
    assert "sources" not in entry["tool_info"]
    assert_client_valid_tool_info(entry["tool_info"])


def _openai_call(status):
    block = {"type": "web_search_call", "id": "ws_1", "action": {"type": "search"}}
    if status is not None:
        block["status"] = status
    return block


def _finished_openai_calls(count, status="completed"):
    return [
        {**_openai_call(status), "id": f"ws_done_{index}"} for index in range(count)
    ]


@pytest.mark.parametrize("status", ["searching", "in_progress", None])
def test_build_ui_chat_log_openai_unfinished_call(status):
    block = _openai_call(status)
    results = ServerToolResults([block])

    streaming = results.build_ui_chat_log(block)
    final = results.build_ui_chat_log(block, settled=True)

    assert streaming["status"] == ToolStatus.PENDING
    assert "tool_response" not in streaming["tool_info"]
    assert final["status"] == ToolStatus.FAILURE
    assert "sources" not in final["tool_info"]
    assert_client_valid_tool_info(final["tool_info"])


@pytest.mark.parametrize(
    ("finished_count", "finished_status", "expected"),
    [
        (0, "completed", _SEARCH_UNFINISHED_CARD_TEXT),
        (WEB_SEARCH_MAX_PER_REQUEST - 1, "completed", _SEARCH_UNFINISHED_CARD_TEXT),
        (WEB_SEARCH_MAX_PER_REQUEST, "completed", SEARCH_LIMIT_REACHED_CARD_TEXT),
        (WEB_SEARCH_MAX_PER_REQUEST, "failed", SEARCH_LIMIT_REACHED_CARD_TEXT),
    ],
)
def test_build_ui_chat_log_openai_unfinished_call_text(
    finished_count, finished_status, expected
):
    block = _openai_call("searching")
    content = [*_finished_openai_calls(finished_count, finished_status), block]

    final = ServerToolResults(content).build_ui_chat_log(block, settled=True)

    assert final["tool_info"]["tool_response"] == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [("completed", ToolStatus.SUCCESS), ("failed", ToolStatus.FAILURE)],
)
def test_build_ui_chat_log_openai_final_status_is_kept_when_finished(status, expected):
    block = _openai_call(status)

    entry = ServerToolResults([block]).build_ui_chat_log(block, settled=True)

    assert entry["status"] == expected
    assert entry["tool_info"].get("tool_response") not in (
        SEARCH_LIMIT_REACHED_CARD_TEXT,
        _SEARCH_UNFINISHED_CARD_TEXT,
    )


@pytest.mark.parametrize(
    ("content", "expected_events"),
    [
        pytest.param(_PAIRED, [], id="a-paired-result-is-quiet"),
        pytest.param(
            [
                _PAIRED[0],
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtu_other",
                    "content": [],
                },
            ],
            [
                {
                    "event": "Server tool result has no matching server tool use block",
                    "log_level": "warning",
                    "tool_use_id": "srvtu_other",
                    "block_type": "web_search_tool_result",
                }
            ],
            id="an-unmatched-anthropic-result",
        ),
        pytest.param(
            [{"type": "web_search_call", "id": "ws_1", "action": {"type": "search"}}],
            [],
            id="a-mapped-openai-action-is-quiet",
        ),
        pytest.param(
            [{"type": "web_search_call", "id": "ws_1", "action": {"type": "unknown"}}],
            [
                {
                    "event": "Server tool call has an unmapped action type; card falls back to web_search",
                    "log_level": "warning",
                    "action_type": "unknown",
                }
            ],
            id="an-unmapped-openai-action",
        ),
    ],
)
def test_warn_unmatched_server_tool_results(content, expected_events):
    with capture_logs() as logs:
        warn_unmatched_server_tool_results(content)

    assert logs == expected_events


def test_split_content_around_server_tools_splits_on_openai_calls():
    content = [
        {"type": "reasoning", "id": "rs_1", "summary": []},  # skipped
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        {"type": "text", "text": "Done."},
    ]

    segments = list(split_content_around_server_tools(content, "resp_1"))

    assert segments == [
        ServerToolBoundary(block=content[1], index=0),
        AgentTextSegment(key="resp_1:seg1", text="Done.", index=1),
    ]


def test_split_content_around_server_tools_segments_and_boundaries():
    content = [
        {"type": "text", "text": "Let me "},
        "search.",  # bare string block -> merged into the leading segment
        {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
        {"type": "web_search_tool_result", "tool_use_id": "srvtu_1"},  # skipped
        {"type": "text", "text": "Done."},
    ]

    segments = list(split_content_around_server_tools(content, "msg-1"))

    assert segments == [
        AgentTextSegment(key="msg-1", text="Let me search.", index=0),
        ServerToolBoundary(block=content[2], index=0),
        AgentTextSegment(key="msg-1:seg1", text="Done.", index=1),
    ]


def test_split_content_around_server_tools_skips_empty_segments():
    # Adjacent tool calls (no text between) yield no empty AGENT segment.
    content = [
        {"type": "server_tool_use", "id": "srvtu_1", "name": "web_search"},
        {"type": "server_tool_use", "id": "srvtu_2", "name": "web_fetch"},
    ]

    segments = list(split_content_around_server_tools(content, "msg-1"))

    assert segments == [
        ServerToolBoundary(block=content[0], index=0),
        ServerToolBoundary(block=content[1], index=1),
    ]


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            {
                "type": "server_tool_use",
                "name": "web_search",
                "input": {"query": "gitlab duo"},
            },
            "web_search",
        ),
        (
            {
                "type": "server_tool_use",
                "name": "web_fetch",
                "input": {"url": "https://x"},
            },
            "web_fetch",
        ),
        ({"type": "server_tool_use", "name": "code_execution", "input": {}}, None),
        ({"type": "web_search_call", "action": {"type": "search"}}, "web_search"),
        # An unmapped action falls back to `web_search`, matching the card builder.
        ({"type": "web_search_call", "action": {"type": "unknown"}}, "web_search"),
        ({"type": "web_search_call", "action": {"type": "open_page"}}, "web_fetch"),
        (
            {"type": "web_search_call", "action": {"type": "find_in_page"}},
            "find_in_page",
        ),
        ({"type": "tool_use", "name": "read_file", "input": {}}, None),
        # The fallback tool answers to the same name; only the type tells them apart.
        (
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "web_search",
                "input": {"query": "gitlab duo"},
            },
            None,
        ),
        ({"name": "web_search", "input": {}}, None),
        ({}, None),
        ("a plain text block", None),
        (None, None),
    ],
)
def test_native_web_call(block, expected):
    assert native_web_call(block) == expected


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            {
                "type": "server_tool_use",
                "name": "web_fetch",
                "input": {"url": "https://x"},
            },
            ["https://x"],
        ),
        (
            {
                "type": "web_search_call",
                "action": {"type": "open_page", "url": "https://x"},
            },
            ["https://x"],
        ),
        ({"type": "server_tool_use", "name": "web_fetch", "input": {}}, []),
        (
            {
                "type": "server_tool_use",
                "name": "web_fetch",
                "input": {},
                "partial_json": '{"url": "https://x"}',
            },
            ["https://x"],
        ),
        (
            {
                "type": "server_tool_use",
                "name": "web_fetch",
                "input": {},
                "partial_json": '{"url": "https:',
            },
            [],
        ),
        ({"type": "web_search_call", "action": {"type": "open_page"}}, []),
        ({"type": "server_tool_use", "name": "web_fetch", "input": {"url": 1}}, []),
        (
            {"type": "web_search_call", "action": {"type": "open_page", "url": {}}},
            [],
        ),
    ],
)
def test_fetched_urls(block, expected):
    assert fetched_urls(block) == expected


_PAGE = "https://docs.example.com/page"


def _openai_page_call(action_type, results=None, status="completed"):
    block = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": status,
        "action": {"type": action_type, "url": _PAGE},
    }
    if results is not None:
        block["results"] = results
    return [block], block


def _anthropic_fetch_error(error_code="url_not_allowed"):
    content = [
        {
            "type": "server_tool_use",
            "id": "srvtu_1",
            "name": "web_fetch",
            "input": {"url": _PAGE},
        },
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtu_1",
            "content": {
                "type": "web_fetch_tool_result_error",
                "error_code": error_code,
            },
        },
    ]
    return content, content[0]


@pytest.mark.parametrize(
    ("call", "denied_domains", "blocked_url", "status", "tool_response"),
    [
        pytest.param(
            _openai_page_call("open_page"),
            ["example.com"],
            _PAGE,
            ToolStatus.FAILURE,
            BLOCKED_WEBSITE_MESSAGE,
            id="openai_open_page_denied",
        ),
        # OpenAI read the page anyway.
        pytest.param(
            _openai_page_call(
                "open_page", [{"type": "text_result", "snippet": "Page text"}]
            ),
            ["example.com"],
            None,
            ToolStatus.SUCCESS,
            _PAGE,
            id="openai_open_page_denied_but_read",
        ),
        pytest.param(
            _openai_page_call("open_page", status="in_progress"),
            ["example.com"],
            None,
            ToolStatus.PENDING,
            None,
            id="openai_open_page_denied_still_streaming",
        ),
        pytest.param(
            _openai_page_call("open_page"),
            ["example.org"],
            None,
            ToolStatus.SUCCESS,
            _PAGE,
            id="openai_open_page_allowed",
        ),
        # `find_in_page` searches a page already open.
        pytest.param(
            _openai_page_call("find_in_page"),
            ["example.com"],
            None,
            ToolStatus.SUCCESS,
            _PAGE,
            id="openai_find_in_page",
        ),
        pytest.param(
            _anthropic_fetch_error(),
            ["example.com"],
            _PAGE,
            ToolStatus.FAILURE,
            BLOCKED_WEBSITE_MESSAGE,
            id="anthropic_denied",
        ),
        # robots.txt raises the same code.
        pytest.param(
            _anthropic_fetch_error(),
            [],
            None,
            ToolStatus.FAILURE,
            "url_not_allowed",
            id="anthropic_no_denylist",
        ),
        pytest.param(
            _anthropic_fetch_error("url_not_accessible"),
            ["example.com"],
            None,
            ToolStatus.FAILURE,
            "url_not_accessible",
            id="anthropic_other_error",
        ),
    ],
)
def test_blocked_page(
    deny_web_search, call, denied_domains, blocked_url, status, tool_response
):
    content, call_block = call
    deny_web_search(denied_domains)
    results = ServerToolResults(content)

    entry = results.build_ui_chat_log(call_block)

    assert results.blocked_url(call_block) == blocked_url
    assert entry["status"] == status
    assert entry["tool_info"].get("tool_response") == tool_response
    assert_client_valid_tool_info(entry["tool_info"])


@pytest.mark.parametrize(
    ("url", "denied", "expected"),
    [
        ("https://docs.example.com/a", ["example.com"], True),
        ("https://EXAMPLE.com", ["example.com"], True),
        ("https://example.com./a", ["example.com"], True),
        ("https://notexample.com", ["example.com"], False),
        ("not a url", ["example.com"], False),
        ("https://[example.com/a", ["example.com"], False),
        (None, ["example.com"], False),
        ("https://example.com", [], False),
    ],
)
def test_on_denylist(url, denied, expected):
    assert _on_denylist(url, denied) is expected


@pytest.mark.parametrize(
    ("denied_domains", "trailing", "streaming", "expected"),
    [
        pytest.param(
            ["example.com"],
            [{"type": "text", "text": "Found it elsewhere."}],
            True,
            ["msg_1", "srvtu_1", "msg_1:blocked", "msg_1:seg1"],
            id="before_the_next_text",
        ),
        pytest.param(
            ["example.com"],
            [],
            False,
            ["msg_1", "srvtu_1", "msg_1:blocked"],
            id="no_text_after",
        ),
        # Later tool calls may still arrive, so the note waits for text.
        pytest.param(
            ["example.com"],
            [],
            True,
            ["msg_1", "srvtu_1"],
            id="no_text_yet_while_streaming",
        ),
        pytest.param([], [], False, ["msg_1", "srvtu_1"], id="not_blocked"),
    ],
)
def test_segments_place_the_note_after_the_first_block(
    deny_web_search, denied_domains, trailing, streaming, expected
):
    content, _ = _anthropic_fetch_error()
    content = [{"type": "text", "text": "Opening it."}, *content, *trailing]
    deny_web_search(denied_domains)

    segments = ServerToolResults(content).segments("msg_1", streaming=streaming)

    assert [
        segment.key if isinstance(segment, AgentTextSegment) else segment.block["id"]
        for segment in segments
    ] == expected


def test_segments_skip_the_note_without_a_message_id(deny_web_search):
    content, _ = _anthropic_fetch_error()
    deny_web_search(["example.com"])

    segments = ServerToolResults(content).segments(None)

    assert not any(isinstance(segment, AgentTextSegment) for segment in segments)


@pytest.mark.parametrize(
    ("urls", "expected"),
    [
        pytest.param(
            ["https://docs.example.com/a"],
            "GitLab Duo couldn't open pages on docs.example.com. "
            "Your organization's settings block it for web search.",
            id="one_website",
        ),
        # Retries of one page.
        pytest.param(
            ["https://docs.example.com/a", "http://docs.example.com/a#"],
            "GitLab Duo couldn't open pages on docs.example.com. "
            "Your organization's settings block it for web search.",
            id="retries_named_once",
        ),
        pytest.param(
            ["https://a.example/page", "https://b.example/page"],
            "GitLab Duo couldn't open pages on a.example, b.example. "
            "Your organization's settings block them for web search.",
            id="two_websites",
        ),
    ],
)
def test_blocked_pages_note(urls, expected):
    assert _blocked_pages_note(urls) == expected


_SEARCH_CALL = {
    "type": "server_tool_use",
    "id": "srvtu_1",
    "name": "web_search",
    "input": {"query": "gitlab duo"},
}
_SEARCH_RESULT = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtu_1",
    "content": [{"type": "web_search_result", "url": "https://x", "title": "X"}],
}


def test_discarded_response_gets_a_card_per_call_cancelled_without_a_result():
    unanswered = {**_SEARCH_CALL, "id": "srvtu_2"}
    discarded = AIMessage(
        content=[
            _SEARCH_CALL,
            _SEARCH_RESULT,
            {"type": "text", "text": "Cut o"},
            unanswered,
        ]
    )

    answered_card, cancelled_card = discarded_server_tool_cards(
        discarded, component_name="agent"
    )

    assert answered_card["message_id"] == "srvtu_1"
    assert answered_card["status"] == ToolStatus.SUCCESS
    assert answered_card["component_name"] == "agent"
    assert answered_card["tool_info"]["sources"] == [{"title": "X", "url": "https://x"}]
    assert cancelled_card["message_id"] == "srvtu_2"
    assert cancelled_card["status"] == ToolStatus.CANCELLED
    assert not discarded_server_tool_cards(HumanMessage(content="Hi"))
    assert not discarded_server_tool_cards(AIMessage(content="Here it is."))


@pytest.mark.parametrize(
    ("call_block", "settled", "expected"),
    [
        pytest.param(_SEARCH_CALL, False, ToolStatus.SUCCESS, id="result"),
        pytest.param(_SEARCH_CALL, True, ToolStatus.SUCCESS, id="result-settled"),
        pytest.param(
            {**_SEARCH_CALL, "id": "srvtu_2"},
            False,
            ToolStatus.PENDING,
            id="no-result-streaming",
        ),
        pytest.param(
            {**_SEARCH_CALL, "id": "srvtu_2"},
            True,
            ToolStatus.CANCELLED,
            id="no-result-settled",
        ),
    ],
)
def test_search_card_status(call_block, settled, expected):
    results = ServerToolResults([_SEARCH_CALL, _SEARCH_RESULT])

    card = results.build_ui_chat_log(call_block, settled=settled)

    assert card["status"] == expected
