import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable

from ai_gateway.models.v2.openai import _WEB_SEARCH_INCLUDES, ChatOpenAI
from ai_gateway.models.v2.web_search_support import blocked_sites_note

_DEFAULTS = list(_WEB_SEARCH_INCLUDES)
# Stands in for an include entry nothing to do with web search.
_UNRELATED_INCLUDE = "reasoning.encrypted_content"


@pytest.mark.parametrize(
    ("constructor", "expected_reasoning"),
    [
        # The prompt's block keeps its summary; the bound level replaces its effort.
        (
            {"reasoning": {"summary": "auto", "effort": "low"}},
            {"summary": "auto", "effort": "high"},
        ),
        # Without a block, langchain-openai builds one itself.
        ({}, {"effort": "high"}),
    ],
)
def test_bound_reasoning_effort_wins_over_the_reasoning_block(
    constructor, expected_reasoning
):
    chat = ChatOpenAI(
        model="gpt-5-4", api_key="test", use_responses_api=True, **constructor
    )

    payload = chat._get_request_payload([HumanMessage("hi")], reasoning_effort="high")

    assert payload["reasoning"] == expected_reasoning
    assert "reasoning_effort" not in payload


def test_reasoning_effort_stays_a_chat_completions_param():
    chat = ChatOpenAI(model="gpt-5-4", api_key="test", use_responses_api=False)

    payload = chat._get_request_payload([HumanMessage("hi")], reasoning_effort="high")

    assert payload["reasoning_effort"] == "high"
    assert "reasoning" not in payload


@pytest.mark.parametrize(
    ("bind_tools_params", "expected_tools"),
    [
        (
            {"web_search_options": {}},
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_issue",
                        "parameters": [],
                        "strict": False,
                    },
                },
                {"type": "web_search"},
            ],
        ),
        (
            {"web_search_options": {"blocked_domains": ["evil.com"]}},
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_issue",
                        "parameters": [],
                        "strict": False,
                    },
                },
                {
                    "type": "web_search",
                    "filters": {"blocked_domains": ["evil.com"]},
                },
            ],
        ),
        (
            {},
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_issue",
                        "parameters": [],
                        "strict": False,
                    },
                }
            ],
        ),
    ],
)
def test_bind_tools_with_web_search_options(bind_tools_params, expected_tools):
    """Test that web search tool is added when web_search_options is in bind_tools_params."""
    chat = ChatOpenAI(model="gpt-4", api_key="test")

    existing_tools = [{"name": "get_issue", "parameters": []}]
    result = chat.bind_tools(
        tools=existing_tools,
        **bind_tools_params,
    )

    assert isinstance(result, Runnable)
    assert result.kwargs["tools"] == expected_tools


@pytest.mark.parametrize(
    ("field_include", "bind_kwargs", "expected_include"),
    [
        pytest.param(None, {}, None, id="no-web-search-no-include"),
        pytest.param(
            None, {"web_search_options": {}}, _DEFAULTS, id="web-search-adds-defaults"
        ),
        pytest.param(
            [_UNRELATED_INCLUDE],
            {"web_search_options": {}},
            [_UNRELATED_INCLUDE, *_DEFAULTS],
            id="field-include-would-otherwise-be-dropped",
        ),
        pytest.param(
            _DEFAULTS,
            {"web_search_options": {}},
            _DEFAULTS,
            id="entries-already-asked-for-are-not-repeated",
        ),
        pytest.param(
            [_UNRELATED_INCLUDE],
            {"web_search_options": {}, "include": ["file_search_call.results"]},
            ["file_search_call.results", *_DEFAULTS],
            id="bound-include-takes-precedence-over-the-field",
        ),
    ],
)
def test_bind_tools_merges_include(field_include, bind_kwargs, expected_include):
    chat = ChatOpenAI(model="gpt-4", api_key="test", include=field_include)

    result = chat.bind_tools(tools=[], **bind_kwargs)

    assert result.kwargs.get("include") == expected_include


@pytest.mark.parametrize(
    ("bind_tools_params", "expected_max_tool_calls"),
    [
        pytest.param({"web_search_options": {}}, 5, id="web-search-is-capped"),
        pytest.param({}, None, id="no-web-search-no-cap"),
    ],
)
def test_bind_tools_caps_web_search_calls(bind_tools_params, expected_max_tool_calls):
    chat = ChatOpenAI(model="gpt-5", api_key="test", use_responses_api=True)

    result = chat.bind_tools(tools=[], **bind_tools_params)
    payload = chat._get_request_payload([HumanMessage("hi")], **result.kwargs)

    assert payload.get("max_tool_calls") == expected_max_tool_calls


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([HumanMessage("hi")], id="first-request"),
        pytest.param(
            [
                HumanMessage("hi"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "get_issue", "args": {}, "id": "call_1"}],
                ),
                ToolMessage("issue", tool_call_id="call_1"),
            ],
            id="after-tool-call",
        ),
    ],
)
@pytest.mark.parametrize(
    ("bind_tools_params", "expected_notes"),
    [
        pytest.param(
            {"web_search_options": {"blocked_domains": ["python.org", "evil.com"]}},
            [
                {
                    "role": "developer",
                    "content": blocked_sites_note(["python.org", "evil.com"]),
                }
            ],
            id="denylist",
        ),
        pytest.param({"web_search_options": {}}, [], id="no-denylist"),
        pytest.param({}, [], id="no-web-search"),
    ],
)
def test_request_tells_the_model_which_sites_are_blocked(
    messages, bind_tools_params, expected_notes
):
    chat = ChatOpenAI(model="gpt-5", api_key="test", use_responses_api=True)

    result = chat.bind_tools(tools=[], **bind_tools_params)
    payload = chat._get_request_payload(messages, **result.kwargs)

    notes = [item for item in payload["input"] if item.get("role") == "developer"]
    assert notes == expected_notes
    assert (
        payload["input"][len(payload["input"]) - len(expected_notes) :]
        == expected_notes
    )
