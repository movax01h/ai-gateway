# This test module covers DuoBaseTool and all its helper methods (_paginate_get,
# _process_http_response, _validate_*_url, _check_tier_access, etc.).
# Splitting it would scatter related tests across multiple files and reduce
# cohesion. The line count is expected to grow as new base-tool features are added.
import json
from contextlib import nullcontext
from typing import Any, Type
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import structlog
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field
from structlog.testing import capture_logs

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError
from duo_workflow_service.tools.duo_base_tool import (
    DuoBaseTool,
    format_tool_display_message,
    log_failed_request,
)
from lib.feature_flags.context import FeatureFlag


class DummyTool(DuoBaseTool):
    name: str = "dummy_tool"
    description: str = "A dummy tool for testing"
    args_schema: Type[BaseModel] = BaseModel

    async def _execute(self, *args, **kwargs):
        return "dummy result"


class DummyToolWithArgs(DuoBaseTool):
    name: str = "dummy_tool_with_args"
    description: str = "A dummy tool with args for testing"

    class ArgsSchema(BaseModel):
        param1: str = Field(description="First parameter")
        param2: int = Field(description="Second parameter")
        optional_param: str = Field(default="default", description="Optional parameter")

    args_schema: Type[BaseModel] = ArgsSchema

    async def _execute(self, param1, param2, optional_param="default"):
        return f"{param1} {param2} {optional_param}"


class DummyToolWithResponseHandling(DuoBaseTool):
    name: str = "dummy_tool_with_response"
    description: str = "A dummy tool that uses tool_response in display message"

    class ArgsSchema(BaseModel):
        action: str = Field(description="Action to perform")

    args_schema: Type[BaseModel] = ArgsSchema

    def format_display_message(self, args: ArgsSchema, tool_response: str = "") -> str:
        base_msg = f"Performing {args.action}"
        if tool_response:
            return f"{base_msg} - Result: {tool_response[:50]}..."
        return base_msg

    async def _execute(self, action):
        return f"Completed {action}"


@pytest.fixture(name="gitlab_client_mock")
def gitlab_client_mock_fixture():
    mock = Mock()
    mock.aget = AsyncMock()
    return mock


@pytest.fixture(name="tool_with_client")
def tool_with_client_fixture(gitlab_client_mock):
    return DummyTool(
        metadata={
            "gitlab_client": gitlab_client_mock,
        }
    )


def test_gitlab_client():
    tool = DummyTool(metadata={})
    with pytest.raises(RuntimeError, match="gitlab_client is not set"):
        _ = tool.gitlab_client

    client = MagicMock()
    tool = DummyTool(metadata={"gitlab_client": client})
    assert tool.gitlab_client == client


def test_display_sources_defaults_to_empty_list():
    assert DummyTool(metadata={}).display_sources("output") == []


def test_format_display_message_with_dict_args():
    tool = DummyTool(metadata={})
    args = {"key1": "value1", "key2": "value2"}

    result = tool.format_display_message(args)

    assert result == "Using dummy_tool: key1=value1, key2=value2"


def test_format_display_message_with_pydantic_args():
    tool = DummyToolWithArgs(metadata={})

    args = DummyToolWithArgs.ArgsSchema(param1="test", param2=123)

    result = tool.format_display_message(args)

    assert (
        result
        == "Using dummy_tool_with_args: param1=test, param2=123, optional_param=default"
    )


def test_format_display_message_inheritance():

    class CustomTool(DummyTool):
        name: str = "custom_tool"

        def format_display_message(self, args, _tool_response: Any = None):
            return f"Overridden in child: {args}"

    tool = CustomTool(metadata={})
    args = {"test": "value"}

    result = tool.format_display_message(args)

    assert result == "Overridden in child: {'test': 'value'}"


def test_gitlab_host_property_when_set():
    metadata = {"gitlab_host": "gitlab.example.com"}
    tool = DummyTool(metadata=metadata)

    assert tool.gitlab_host == "gitlab.example.com"


def test_gitlab_host_property_when_not_set():
    tool = DummyTool(metadata={})

    with pytest.raises(RuntimeError, match="gitlab_host is not set"):
        _ = tool.gitlab_host


def test_workflow_id_property_when_set():
    metadata = {"workflow_id": "abc-123"}
    tool = DummyTool(metadata=metadata)

    assert tool.workflow_id == "abc-123"


def test_workflow_id_property_when_not_set():
    tool = DummyTool(metadata={})

    assert tool.workflow_id == ""


def test_format_tool_display_message_non_duo_base_tool_child():
    mock_tool = MagicMock(spec=BaseTool)
    args = {"test": "value"}

    assert format_tool_display_message(mock_tool, args) is None


def test_format_tool_display_message_for_tool_without_args_schema():
    mock_tool = MagicMock(spec=DuoBaseTool)
    mock_tool.format_display_message.return_value = "Tool msg"
    args = {"test": "value"}

    assert format_tool_display_message(mock_tool, args) == "Tool msg"
    mock_tool.format_display_message.assert_called_once_with(args, None)


class DummyArgsModel(BaseModel):
    """Minimal Pydantic model that mirrors the 'args' dict in the tests."""

    test: str


class ErrorArgsModel(BaseModel):
    """Model that raises on instantiation so we can hit the except-branch."""

    test: str

    def model_post_init(self, __context):
        """Raise an error after initialization to test error handling."""
        raise RuntimeError("Something went wrong")


def test_format_tool_display_message_for_tool_with_pydantic_args_schema():
    mock_tool = MagicMock(spec=DuoBaseTool)
    mock_tool.args_schema = DummyArgsModel
    mock_tool.format_display_message.return_value = "Tool msg"
    args = {"test": "value"}

    result = format_tool_display_message(mock_tool, args)

    assert result == "Tool msg"
    mock_tool.format_display_message.assert_called_once()
    passed_instance = mock_tool.format_display_message.call_args.args[0]
    assert isinstance(passed_instance, DummyArgsModel)
    assert passed_instance.test == "value"


def test_format_tool_display_message_for_tool_with_pydantic_args_schema_and_tool_response():
    mock_tool = MagicMock(spec=DuoBaseTool)
    mock_tool.args_schema = DummyArgsModel
    mock_tool.format_display_message.return_value = "Tool msg with response"
    args = {"test": "value"}
    tool_response = "Success: Data retrieved"

    result = format_tool_display_message(mock_tool, args, tool_response)

    assert result == "Tool msg with response"
    mock_tool.format_display_message.assert_called_once()
    call_args = mock_tool.format_display_message.call_args
    passed_instance = call_args.args[0]
    passed_tool_response = call_args.args[1]
    assert isinstance(passed_instance, DummyArgsModel)
    assert passed_instance.test == "value"
    assert passed_tool_response == tool_response


def test_format_tool_display_message_for_tool_with_args_schema_when_error():
    mock_tool = MagicMock(spec=DuoBaseTool)
    mock_tool.args_schema = ErrorArgsModel
    args = {"test": "value"}

    with patch.object(
        DuoBaseTool,
        "format_display_message",
        return_value="Using MagicMock: test=value",
    ) as mock_parent_method:
        result = format_tool_display_message(mock_tool, args)
        assert result == "Using MagicMock: test=value"

        mock_parent_method.assert_called_once_with(mock_tool, args, None)

        mock_tool.format_display_message.assert_not_called()


def test_format_tool_display_message_with_tool_that_uses_response():
    """Test that tools can use tool_response parameter in their display messages."""
    tool = DummyToolWithResponseHandling(metadata={})
    args = {"action": "data_processing"}

    # Test without tool_response
    result = format_tool_display_message(tool, args)
    assert result == "Performing data_processing"

    # Test with tool_response
    tool_response = "Successfully processed 100 records in 2.5 seconds"
    result = format_tool_display_message(tool, args, tool_response)
    assert (
        result
        == "Performing data_processing - Result: Successfully processed 100 records in 2.5 seconds..."
    )


@pytest.mark.parametrize(
    "response,expected_result,should_raise",
    [
        ("string_response", "string_response", False),
        ({"key": "value"}, {"key": "value"}, False),
        (42, 42, False),
        (None, None, False),
        (GitLabHttpResponse(200, {"data": "success"}), {"data": "success"}, False),
        (GitLabHttpResponse(201, "created"), "created", False),
        (GitLabHttpResponse(299, [1, 2, 3]), [1, 2, 3], False),
        (GitLabHttpResponse(301, {"redirect": "moved"}), None, True),
        (GitLabHttpResponse(400, {"error": "bad request"}), None, True),
        (GitLabHttpResponse(404, "not found"), None, True),
        (GitLabHttpResponse(500, {"error": "internal server error"}), None, True),
    ],
)
def test_process_http_response(response, expected_result, should_raise):
    tool = DummyTool()

    if should_raise:
        with pytest.raises(
            ToolException, match=r"Request failed \(test_identifier\): HTTP \d+"
        ):
            tool._process_http_response("test_identifier", response)
    else:
        result = tool._process_http_response("test_identifier", response)
        assert result == expected_result


@pytest.mark.parametrize(
    ("status_code", "expected_level"),
    [
        (301, "error"),
        (400, "warning"),
        (403, "warning"),
        (404, "warning"),
        (499, "warning"),
        (500, "error"),
        (503, "error"),
    ],
)
def test_process_http_response_log_level(status_code, expected_level):
    tool = DummyTool()
    logger = structlog.stdlib.get_logger("test")

    with capture_logs() as cap_logs, pytest.raises(ToolException):
        tool._process_http_response(
            "Get repository file", GitLabHttpResponse(status_code, "body"), logger
        )

    assert cap_logs == [
        {
            "event": "Get repository file request failed",
            "log_level": expected_level,
            "status_code": status_code,
            "response_body": "body",
        }
    ]


@pytest.mark.parametrize(
    ("status_code", "expected_level"),
    [(404, "warning"), (500, "error"), ("unknown", "error")],
)
def test_log_failed_request(status_code, expected_level):
    with capture_logs() as cap_logs:
        log_failed_request(
            structlog.stdlib.get_logger("test"),
            "Request failed",
            status_code,
            project_id=1,
        )

    assert cap_logs == [
        {
            "event": "Request failed",
            "log_level": expected_level,
            "status_code": status_code,
            "project_id": 1,
        }
    ]


def test_process_http_response_error_message_truncation():
    tool = DummyTool()

    # Create a long error message (over 300 characters)
    long_error_body = "A" * 400
    response = GitLabHttpResponse(500, long_error_body)

    with pytest.raises(ToolException) as exc_info:
        tool._process_http_response("test_identifier", response)

    error_message = str(exc_info.value)
    # Verify the message contains the expected prefix and truncated body
    expected_prefix = "Request failed (test_identifier): HTTP 500: "
    truncated_body = "A" * 300  # Should be truncated to exactly 300 chars
    expected_message = expected_prefix + truncated_body

    assert error_message == expected_message
    assert len(error_message) == len(expected_prefix) + 300


@pytest.mark.parametrize(
    "project_id,resource_type,resource_iid,note_id,discussions,expected_result",
    [
        (
            "456",
            "merge_requests",
            99,
            2001,
            [
                {
                    "id": "mr-discussion-123",
                    "notes": [
                        {"id": 2001, "body": "MR comment"},
                    ],
                }
            ],
            {"discussionId": "mr-discussion-123"},
        ),
        # Success: multiple discussions
        (
            "123",
            "issues",
            42,
            202,
            [
                {
                    "id": "discussion1",
                    "notes": [
                        {"id": 101, "body": "Comment 1"},
                        {"id": 102, "body": "Comment 2"},
                    ],
                },
                {
                    "id": "discussion2",
                    "notes": [
                        {"id": 201, "body": "Comment 3"},
                        {"id": 202, "body": "Comment 4"},
                    ],
                },
            ],
            {"discussionId": "discussion2"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_success(
    tool_with_client,
    gitlab_client_mock,
    project_id,
    resource_type,
    resource_iid,
    note_id,
    discussions,
    expected_result,
):
    """Test successfully finding discussion ID."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = json.dumps(discussions)
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    result = await tool_with_client._get_discussion_id_from_note_rest(
        project_id=project_id,
        resource_type=resource_type,
        resource_iid=resource_iid,
        note_id=note_id,
    )

    assert result == expected_result
    gitlab_client_mock.aget.assert_called_once_with(
        path=f"/api/v4/projects/{project_id}/{resource_type}/{resource_iid}/discussions",
        params={"page": "1", "per_page": 100},
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_pagination(
    tool_with_client, gitlab_client_mock
):
    """Test pagination when note is on a later page."""
    # First page of discussions
    page1_discussions = [
        {
            "id": "discussion1",
            "notes": [
                {"id": 101, "body": "Comment 1"},
                {"id": 102, "body": "Comment 2"},
            ],
        },
        {
            "id": "discussion2",
            "notes": [
                {"id": 201, "body": "Comment 3"},
            ],
        },
    ]

    # Second page of discussions (contains the note we're looking for)
    page2_discussions = [
        {
            "id": "discussion3",
            "notes": [
                {"id": 301, "body": "Comment 4"},
                {"id": 302, "body": "Comment 5"},
            ],
        },
        {
            "id": "discussion4",
            "notes": [
                {"id": 401, "body": "Comment 6"},
            ],
        },
    ]

    mock_response_page1 = Mock()
    mock_response_page1.is_success.return_value = True
    mock_response_page1.body = json.dumps(page1_discussions)
    mock_response_page1.headers = {"X-Next-Page": "2"}

    mock_response_page2 = Mock()
    mock_response_page2.is_success.return_value = True
    mock_response_page2.body = json.dumps(page2_discussions)
    mock_response_page2.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.side_effect = [mock_response_page1, mock_response_page2]

    result = await tool_with_client._get_discussion_id_from_note_rest(
        project_id="123",
        resource_type="merge_requests",
        resource_iid=42,
        note_id=301,  # This note is on page 2
    )

    assert result == {"discussionId": "discussion3"}
    # Verify that we made two API calls (page 1 and page 2)
    assert gitlab_client_mock.aget.call_count == 2
    gitlab_client_mock.aget.assert_any_call(
        path="/api/v4/projects/123/merge_requests/42/discussions",
        params={"page": "1", "per_page": 100},
        parse_json=False,
    )
    gitlab_client_mock.aget.assert_any_call(
        path="/api/v4/projects/123/merge_requests/42/discussions",
        params={"page": "2", "per_page": 100},
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_pagination_lowercase_headers(
    tool_with_client, gitlab_client_mock
):
    """Pagination follows lowercase header names, as the Node executor sends them when it runs HTTP actions."""
    gitlab_client_mock.aget.side_effect = [
        GitLabHttpResponse(
            status_code=200,
            body=json.dumps([{"id": "discussion1", "notes": [{"id": 101}]}]),
            headers={"x-next-page": "2"},
        ),
        GitLabHttpResponse(
            status_code=200,
            body=json.dumps([{"id": "discussion2", "notes": [{"id": 201}]}]),
            headers={"x-next-page": ""},
        ),
    ]

    result = await tool_with_client._get_discussion_id_from_note_rest(
        project_id="123",
        resource_type="merge_requests",
        resource_iid=42,
        note_id=201,
    )

    assert result == {"discussionId": "discussion2"}
    assert gitlab_client_mock.aget.call_count == 2


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_not_found(
    tool_with_client, gitlab_client_mock
):
    """Test when note is not found in discussions."""
    discussions = [
        {
            "id": "discussion1",
            "notes": [
                {"id": 101, "body": "Comment 1"},
                {"id": 102, "body": "Comment 2"},
            ],
        },
    ]

    mock_response_page1 = Mock()
    mock_response_page1.is_success.return_value = True
    mock_response_page1.body = json.dumps(discussions)
    mock_response_page1.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response_page1

    with pytest.raises(ToolException, match="Note 999 not found in this issue"):
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="issues",
            resource_iid=42,
            note_id=999,
        )


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_api_failure(
    tool_with_client, gitlab_client_mock
):
    """Test when API call fails."""
    mock_response = Mock()
    mock_response.is_success.return_value = False
    mock_response.status_code = 500
    mock_response.body = None

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(
        ToolException,
        match=r"Failed to fetch /api/v4/projects/123/issues/42/discussions",
    ):
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="issues",
            resource_iid=42,
            note_id=1,
        )


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_api_failure_mid_pagination(
    tool_with_client, gitlab_client_mock
):
    """Test that an API failure on a subsequent page is handled gracefully."""
    page1_discussions = [
        {
            "id": "discussion1",
            "notes": [{"id": 101, "body": "Comment 1"}],
        },
    ]

    mock_response_page1 = Mock()
    mock_response_page1.is_success.return_value = True
    mock_response_page1.body = json.dumps(page1_discussions)
    mock_response_page1.headers = {"X-Next-Page": "2"}

    mock_response_page2 = Mock()
    mock_response_page2.is_success.return_value = False
    mock_response_page2.status_code = 500
    mock_response_page2.body = None

    gitlab_client_mock.aget.side_effect = [mock_response_page1, mock_response_page2]

    with pytest.raises(
        ToolException,
        match=r"Failed to fetch /api/v4/projects/123/merge_requests/42/discussions",
    ):
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="merge_requests",
            resource_iid=42,
            note_id=999,
        )

    assert gitlab_client_mock.aget.call_count == 2


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_max_pages_safety_net(
    tool_with_client, gitlab_client_mock
):
    """Test that the max-pages safety net prevents infinite loops."""
    page_with_one_discussion = [
        {
            "id": "discussion1",
            "notes": [{"id": 101, "body": "Comment 1"}],
        },
    ]

    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = json.dumps(page_with_one_discussion)
    # Always return a next-page header to simulate a misbehaving API
    mock_response.headers = {"X-Next-Page": "2"}

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(ToolException, match="Note 999 not found in this merge request"):
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="merge_requests",
            resource_iid=42,
            note_id=999,
        )

    assert gitlab_client_mock.aget.call_count == 100


@pytest.mark.parametrize(
    "exception_msg",
    [
        "Connection timeout",
        "Network error",
        "Invalid response",
    ],
)
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_api_exception(
    tool_with_client, gitlab_client_mock, exception_msg
):
    """Test when API call raises an exception."""
    gitlab_client_mock.aget.side_effect = Exception(exception_msg)

    with pytest.raises(ToolException, match=exception_msg):
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="issues",
            resource_iid=42,
            note_id=1,
        )


def _discussions_page(
    first_id: int, count: int = 2, next_page: str = ""
) -> GitLabHttpResponse:
    """Build a /discussions page whose discussion N holds a single note with id N."""
    discussions = [
        {"id": f"discussion{note_id}", "notes": [{"id": note_id}]}
        for note_id in range(first_id, first_id + count)
    ]
    return GitLabHttpResponse(
        status_code=200,
        body=json.dumps(discussions),
        headers={"X-Next-Page": next_page},
    )


def _lookup_log_entries(cap_logs):
    return [
        entry for entry in cap_logs if entry["event"] == "Discussion lookup by note_id"
    ]


@pytest.mark.parametrize(
    "resource_type,note_id,expected_discussion,expected_calls",
    [
        ("merge_requests", 2, "discussion2", 1),
        ("merge_requests", 5, "discussion5", 2),
        ("issues", 1, "discussion1", 1),
    ],
)
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_early_stop_enabled(
    enable_feature_flags,
    tool_with_client,
    gitlab_client_mock,
    resource_type,
    note_id,
    expected_discussion,
    expected_calls,
):
    """With the flag on, pagination stops on the page that holds the note."""
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(4, next_page="3"),
        _discussions_page(7),
    ]

    with enable_feature_flags(FeatureFlag.DAP_DISCUSSION_LOOKUP_EARLY_STOP):
        result = await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type=resource_type,
            resource_iid=42,
            note_id=note_id,
        )

    assert result == {"discussionId": expected_discussion}
    assert gitlab_client_mock.aget.call_count == expected_calls


@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_early_stop_disabled_reads_all_pages(
    tool_with_client, gitlab_client_mock
):
    """With the flag off, every page is read even when the note is on page 1."""
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(4),
    ]

    result = await tool_with_client._get_discussion_id_from_note_rest(
        project_id="123",
        resource_type="merge_requests",
        resource_iid=42,
        note_id=2,
    )

    assert result == {"discussionId": "discussion2"}
    assert gitlab_client_mock.aget.call_count == 2


@pytest.mark.parametrize("flag_on", [True, False])
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_not_found_reads_all_pages(
    enable_feature_flags,
    tool_with_client,
    gitlab_client_mock,
    flag_on,
):
    """A note that is never found reads every page, whatever the flag state.

    Pages are short but carry X-Next-Page, so pages_read counts requests, not items.
    """
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(4, next_page="3"),
        _discussions_page(7),
    ]
    flag_context = (
        enable_feature_flags(FeatureFlag.DAP_DISCUSSION_LOOKUP_EARLY_STOP)
        if flag_on
        else nullcontext()
    )

    with flag_context, capture_logs() as cap_logs:
        with pytest.raises(
            ToolException, match="Note 999 not found in this merge request."
        ):
            await tool_with_client._get_discussion_id_from_note_rest(
                project_id="123",
                resource_type="merge_requests",
                resource_iid=42,
                note_id=999,
            )

    assert gitlab_client_mock.aget.call_count == 3
    entries = _lookup_log_entries(cap_logs)
    assert len(entries) == 1
    assert entries[0]["pages_read"] == 3
    assert entries[0]["found"] is False
    assert entries[0]["early_stop"] is flag_on


@pytest.mark.parametrize(
    "flag_on,expected_pages_read",
    [(True, 1), (False, 2)],
)
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_logs_lookup(
    enable_feature_flags,
    tool_with_client,
    gitlab_client_mock,
    flag_on,
    expected_pages_read,
):
    """One log line per lookup reports the pages read and the flag state."""
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(4),
    ]
    flag_context = (
        enable_feature_flags(FeatureFlag.DAP_DISCUSSION_LOOKUP_EARLY_STOP)
        if flag_on
        else nullcontext()
    )

    with flag_context, capture_logs() as cap_logs:
        await tool_with_client._get_discussion_id_from_note_rest(
            project_id="123",
            resource_type="merge_requests",
            resource_iid=42,
            note_id=2,
        )

    entries = _lookup_log_entries(cap_logs)
    assert len(entries) == 1
    assert entries[0]["pages_read"] == expected_pages_read
    assert entries[0]["found"] is True
    assert entries[0]["early_stop"] is flag_on
    assert entries[0]["resource_type"] == "merge_requests"
    assert entries[0]["note_id"] == 2


@pytest.mark.parametrize("body", ["", "[]"])
@pytest.mark.asyncio
async def test_get_discussion_id_from_note_rest_empty_body_logs_one_page(
    tool_with_client, gitlab_client_mock, body
):
    """An empty response is one request, so pages_read is 1."""
    gitlab_client_mock.aget.return_value = GitLabHttpResponse(
        status_code=200, body=body, headers={}
    )

    with capture_logs() as cap_logs:
        with pytest.raises(ToolException, match="not found in this issue"):
            await tool_with_client._get_discussion_id_from_note_rest(
                project_id="123",
                resource_type="issues",
                resource_iid=42,
                note_id=1,
            )

    entries = _lookup_log_entries(cap_logs)
    assert len(entries) == 1
    assert entries[0]["pages_read"] == 1
    assert entries[0]["found"] is False


@pytest.mark.asyncio
async def test_paginate_get_stop_when_matches_page(
    tool_with_client, gitlab_client_mock
):
    """Pagination stops after the page for which stop_when returns True."""
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(3, next_page="3"),
        _discussions_page(5),
    ]

    result = await tool_with_client._paginate_get(
        "/api/v4/projects/1/issues/2/discussions",
        stop_when=lambda page: any(item["id"] == "discussion3" for item in page),
    )

    assert [item["id"] for item in result] == [
        "discussion1",
        "discussion2",
        "discussion3",
        "discussion4",
    ]
    assert gitlab_client_mock.aget.call_count == 2


@pytest.mark.asyncio
async def test_paginate_get_stop_when_never_matches(
    tool_with_client, gitlab_client_mock
):
    """A predicate that never matches reads every page and is called once per request."""
    gitlab_client_mock.aget.side_effect = [
        _discussions_page(1, next_page="2"),
        _discussions_page(3, next_page="3"),
        _discussions_page(5),
    ]
    stop_when = Mock(return_value=False)

    result = await tool_with_client._paginate_get(
        "/api/v4/projects/1/issues/2/discussions", stop_when=stop_when
    )

    assert len(result) == 6
    assert gitlab_client_mock.aget.call_count == 3
    assert stop_when.call_count == 3


class ToolOptionsTestTool(DuoBaseTool):
    name: str = "test_tool"
    description: str = "A test tool for tool_options"

    class ArgsSchema(BaseModel):
        value: str = Field(description="A value parameter")
        flag: bool = Field(default=False, description="A boolean flag")

    args_schema: Type[BaseModel] = ArgsSchema

    async def _execute(self, value: str, **kwargs: Any) -> str:
        kwargs = self._apply_tool_options(kwargs)
        flag = kwargs.pop("flag", False)
        return json.dumps({"value": value, "flag": flag})


def test_apply_tool_options_overrides_llm_value():
    tool = ToolOptionsTestTool(metadata={})
    # pylint: disable=attribute-defined-outside-init
    tool._tool_options = {"test_tool": {"flag": True}}
    # pylint: enable=attribute-defined-outside-init

    # LLM passes flag=False, but tool_options should override to True
    kwargs = {"flag": False, "other": "value"}
    result = tool._apply_tool_options(kwargs)

    assert result["flag"] is True
    assert result["other"] == "value"


def test_apply_tool_options_with_matching_llm_value():
    tool = ToolOptionsTestTool(metadata={})
    # pylint: disable=attribute-defined-outside-init
    tool._tool_options = {"test_tool": {"flag": True}}
    # pylint: enable=attribute-defined-outside-init

    # LLM also passes flag=True
    kwargs = {"flag": True}
    result = tool._apply_tool_options(kwargs)

    assert result["flag"] is True


def test_apply_tool_options_empty_respects_llm_choice():
    tool = ToolOptionsTestTool(metadata={})
    tool._tool_options = {}  # pylint: disable=attribute-defined-outside-init

    kwargs = {"flag": False}
    result = tool._apply_tool_options(kwargs)

    assert result["flag"] is False


def test_apply_tool_options_no_attribute():
    tool = ToolOptionsTestTool(metadata={})

    kwargs = {"flag": False}
    result = tool._apply_tool_options(kwargs)

    assert result["flag"] is False


def test_apply_tool_options_different_tool_name():
    tool = ToolOptionsTestTool(metadata={})
    # pylint: disable=attribute-defined-outside-init
    tool._tool_options = {"other_tool": {"flag": True}}
    # pylint: enable=attribute-defined-outside-init

    kwargs = {"flag": False}
    result = tool._apply_tool_options(kwargs)

    assert result["flag"] is False


@pytest.mark.asyncio
async def test_paginate_get_single_page(tool_with_client, gitlab_client_mock):
    """All items fit on one page; no further requests are made."""
    items = [{"id": 1}, {"id": 2}]
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = json.dumps(items)
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    result = await tool_with_client._paginate_get("/api/v4/projects/1/issues/2/notes")

    assert result == items
    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/issues/2/notes",
        params={"page": "1", "per_page": 100},
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_paginate_get_multiple_pages(tool_with_client, gitlab_client_mock):
    """Items span multiple pages; all are collected in order."""
    page1 = [{"id": 1}, {"id": 2}]
    page2 = [{"id": 3}]

    mock_page1 = Mock()
    mock_page1.is_success.return_value = True
    mock_page1.body = json.dumps(page1)
    mock_page1.headers = {"X-Next-Page": "2"}

    mock_page2 = Mock()
    mock_page2.is_success.return_value = True
    mock_page2.body = json.dumps(page2)
    mock_page2.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.side_effect = [mock_page1, mock_page2]

    result = await tool_with_client._paginate_get("/api/v4/projects/1/issues/2/notes")

    assert result == page1 + page2
    assert gitlab_client_mock.aget.call_count == 2
    gitlab_client_mock.aget.assert_any_call(
        path="/api/v4/projects/1/issues/2/notes",
        params={"page": "1", "per_page": 100},
        parse_json=False,
    )
    gitlab_client_mock.aget.assert_any_call(
        path="/api/v4/projects/1/issues/2/notes",
        params={"page": "2", "per_page": 100},
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_paginate_get_extra_params(tool_with_client, gitlab_client_mock):
    """Extra query parameters are forwarded on every request."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = json.dumps([{"id": 1}])
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    await tool_with_client._paginate_get(
        "/api/v4/projects/1/notes",
        extra_params={"sort": "asc"},
    )

    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/notes",
        params={"page": "1", "per_page": 100, "sort": "asc"},
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_paginate_get_non_success_response_raises(
    tool_with_client, gitlab_client_mock
):
    """A non-success HTTP response raises ToolException with status code and response body."""
    mock_response = Mock()
    mock_response.is_success.return_value = False
    mock_response.status_code = 403
    mock_response.body = '{"message": "403 Forbidden"}'

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(
        ToolException,
        match=r'Failed to fetch /api/v4/projects/1/notes: HTTP 403, response=\{"message": "403 Forbidden"\}',
    ):
        await tool_with_client._paginate_get("/api/v4/projects/1/notes")


@pytest.mark.asyncio
async def test_paginate_get_non_success_response_no_body_raises(
    tool_with_client, gitlab_client_mock
):
    """A non-success HTTP response with no body raises ToolException with status code only."""
    mock_response = Mock()
    mock_response.is_success.return_value = False
    mock_response.status_code = 403
    mock_response.body = None

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(
        ToolException,
        match=r"Failed to fetch /api/v4/projects/1/notes: HTTP 403$",
    ):
        await tool_with_client._paginate_get("/api/v4/projects/1/notes")


@pytest.mark.asyncio
async def test_paginate_get_max_pages_safety_net(tool_with_client, gitlab_client_mock):
    """Pagination stops after max_pages even if the server keeps returning a next page."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = json.dumps([{"id": 1}])
    # Always signal another page to simulate a misbehaving server
    mock_response.headers = {"X-Next-Page": "2"}

    gitlab_client_mock.aget.return_value = mock_response

    result = await tool_with_client._paginate_get(
        "/api/v4/projects/1/notes", max_pages=3
    )

    # 3 pages × 1 item each
    assert len(result) == 3
    assert gitlab_client_mock.aget.call_count == 3


@pytest.mark.asyncio
async def test_paginate_get_empty_body(tool_with_client, gitlab_client_mock):
    """An empty response body is treated as an empty page."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.body = None
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    result = await tool_with_client._paginate_get("/api/v4/projects/1/notes")

    assert result == []


@pytest.mark.asyncio
async def test_paginate_get_invalid_json_raises(tool_with_client, gitlab_client_mock):
    """A response body that is not valid JSON raises ToolException with endpoint and status code."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.status_code = 200
    mock_response.body = "<html>Not JSON</html>"
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(
        ToolException,
        match=r"Failed to parse JSON from /api/v4/projects/1/notes: HTTP 200",
    ):
        await tool_with_client._paginate_get("/api/v4/projects/1/notes")


@pytest.mark.asyncio
async def test_paginate_get_non_list_response_raises(
    tool_with_client, gitlab_client_mock
):
    """A JSON response that is not a list raises ToolException with the actual type name."""
    mock_response = Mock()
    mock_response.is_success.return_value = True
    mock_response.status_code = 200
    mock_response.body = json.dumps({"id": 1, "title": "unexpected object"})
    mock_response.headers = {"X-Next-Page": ""}

    gitlab_client_mock.aget.return_value = mock_response

    with pytest.raises(
        ToolException,
        match=r"Unexpected response format from /api/v4/projects/1/notes: expected list, got dict",
    ):
        await tool_with_client._paginate_get("/api/v4/projects/1/notes")


@pytest.mark.parametrize(
    "project_id,expected",
    [
        (None, None),
        (13, 13),
        ("13", "13"),
        ("13#", "13%23"),
        ("my project", "my%20project"),
        (" namespace/project ", "namespace%2Fproject"),
        ("namespace%2Fproject", "namespace%2Fproject"),
        ("namespace%2fproject", "namespace%2Fproject"),
        ("namespace/project", "namespace%2Fproject"),
        ("group/subgroup/project", "group%2Fsubgroup%2Fproject"),
        ("/namespace/project/", "namespace%2Fproject"),
        ("/namespace%2Fproject%2F", "namespace%2Fproject"),
        ("group%2Fsubgroup/project", "group%2Fsubgroup%2Fproject"),
        ("https://gitlab.com/namespace/project", "namespace%2Fproject"),
        ("https://gitlab.com/namespace/project/", "namespace%2Fproject"),
        (
            "https://gitlab.com/namespace/project/-/merge_requests/3",
            "namespace%2Fproject",
        ),
        ("https://gitlab.com/namespace/project/-/tree/main", "namespace%2Fproject"),
    ],
)
def test_normalize_project_id(project_id, expected):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.com"})

    assert tool._normalize_project_id(project_id) == expected


def test_normalize_project_id_self_managed_host():
    tool = DummyTool(metadata={"gitlab_host": "gitlab.example.com"})

    assert (
        tool._normalize_project_id("https://gitlab.example.com/namespace/project")
        == "namespace%2Fproject"
    )


@pytest.mark.parametrize(
    "project_id,error",
    [
        (
            "https://gitlab.com/namespace/project",
            "URL netloc 'gitlab.com' does not match gitlab_host 'gitlab.example.com'",
        ),
        ("https://gitlab.example.com/", "Could not extract project path from URL"),
    ],
)
def test_normalize_project_id_rejects_invalid_url(project_id, error):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.example.com"})

    with pytest.raises(GitLabUrlParseError, match=error):
        tool._normalize_project_id(project_id)


@pytest.mark.parametrize(
    "group_id,expected",
    [
        ("13", "13"),
        ("group/subgroup", "group%2Fsubgroup"),
        ("group%2Fsubgroup", "group%2Fsubgroup"),
        (" /group/subgroup/ ", "group%2Fsubgroup"),
        ("https://gitlab.com/group/subgroup", "group%2Fsubgroup"),
        ("https://gitlab.com/groups/group/subgroup", "group%2Fsubgroup"),
        ("https://gitlab.com/groups/group/subgroup/-/epics", "group%2Fsubgroup"),
    ],
)
def test_normalize_group_id(group_id, expected):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.com"})

    assert tool._normalize_group_id(group_id) == expected


def test_normalize_group_id_rejects_other_host():
    tool = DummyTool(metadata={"gitlab_host": "gitlab.example.com"})

    with pytest.raises(GitLabUrlParseError, match="does not match gitlab_host"):
        tool._normalize_group_id("https://gitlab.com/groups/group")


@pytest.mark.parametrize(
    "url",
    [None, "https://gitlab.example.com/namespace/project"],
)
def test_validate_project_url_rejects_foreign_project_id_url(url):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.example.com"})

    result = tool._validate_project_url(url, "https://gitlab.com/namespace/project")

    assert result == (
        None,
        [
            "Failed to parse 'project_id': URL netloc 'gitlab.com' does not match "
            "gitlab_host 'gitlab.example.com'"
        ],
    )


def test_validate_merge_request_url_rejects_foreign_project_id_url():
    tool = DummyTool(metadata={"gitlab_host": "gitlab.example.com"})

    result = tool._validate_merge_request_url(
        None, "https://gitlab.com/namespace/project", 42
    )

    assert result == (
        None,
        42,
        [
            "Failed to parse 'project_id': URL netloc 'gitlab.com' does not match "
            "gitlab_host 'gitlab.example.com'"
        ],
    )


@pytest.mark.parametrize(
    "url,project_id",
    [
        (None, "namespace/project"),
        (None, "https://gitlab.com/namespace/project/"),
        ("https://gitlab.com/namespace/project", "namespace/project"),
        ("https://gitlab.com/namespace/project", "namespace%2Fproject"),
    ],
)
def test_validate_project_url_normalizes_project_id(url, project_id):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.com"})

    result = tool._validate_project_url(url, project_id)

    assert result == ("namespace%2Fproject", [])


@pytest.mark.parametrize(
    "url,project_id,merge_request_iid",
    [
        (None, "namespace/project", 42),
        (None, "https://gitlab.com/namespace/project/", 42),
        (
            "https://gitlab.com/namespace/project/-/merge_requests/42",
            "namespace/project",
            None,
        ),
        (
            "https://gitlab.com/namespace/project/-/merge_requests/42",
            "namespace%2Fproject",
            None,
        ),
    ],
)
def test_validate_merge_request_url_normalizes_project_id(
    url, project_id, merge_request_iid
):
    tool = DummyTool(metadata={"gitlab_host": "gitlab.com"})

    result = tool._validate_merge_request_url(url, project_id, merge_request_iid)

    assert result == ("namespace%2Fproject", 42, [])
