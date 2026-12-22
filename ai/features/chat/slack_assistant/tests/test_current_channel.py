import json

import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from ai.features.chat.slack_assistant.components.current_channel import (
    SlackCurrentChannelHistory,
    SlackCurrentChannelHistoryInput,
    SlackCurrentChannelReplies,
    SlackCurrentChannelRepliesInput,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse

BODY = {
    "channel": "G1",
    "messages": ['<message author="<@U1>" ts="1.0">\nhi\n</message>'],
    "next_cursor": "next",
}


def _metadata(gl_http_client):
    return {"gitlab_client": gl_http_client, "workflow_id": "123"}


@pytest.mark.asyncio
async def test_history_reads_the_session_channel(gl_http_client):
    gl_http_client.aget.return_value = GitLabHttpResponse(status_code=200, body=BODY)
    tool = SlackCurrentChannelHistory(metadata=_metadata(gl_http_client))

    result = await tool._execute(latest="1712345678.123456", limit=10)

    assert json.loads(result) == BODY
    gl_http_client.aget.assert_awaited_once_with(
        path="/api/v4/ai/duo_workflows/workflows/123/slack/channel_history"
        "?latest=1712345678.123456&limit=10",
        parse_json=True,
    )


@pytest.mark.asyncio
async def test_replies_read_a_thread_in_the_session_channel(gl_http_client):
    gl_http_client.aget.return_value = GitLabHttpResponse(status_code=200, body=BODY)
    tool = SlackCurrentChannelReplies(metadata=_metadata(gl_http_client))

    await tool._execute(ts="1.5", cursor="abc")

    gl_http_client.aget.assert_awaited_once_with(
        path="/api/v4/ai/duo_workflows/workflows/123/slack/thread_replies?ts=1.5&cursor=abc&limit=20",
        parse_json=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body", "expected"),
    [
        (404, {"message": "404 Not Found"}, "not available in this session"),
        (
            403,
            {"message": "403 Forbidden - Session is not running"},
            "not available in this session",
        ),
        (429, {"message": {"error": "rate_limited"}}, "rate limited"),
        (422, {"message": {"error": "not_in_channel"}}, "not a member of this channel"),
        (
            422,
            {"message": {"error": "thread_not_found"}},
            "No message with that timestamp",
        ),
        (
            422,
            {"message": {"error": "something_new"}},
            "Slack could not return the messages",
        ),
        (500, "oops", "Slack could not return the messages"),
    ],
)
async def test_errors_become_messages_the_model_can_relay(
    gl_http_client, status_code, body, expected
):
    gl_http_client.aget.return_value = GitLabHttpResponse(
        status_code=status_code, body=body
    )
    tool = SlackCurrentChannelHistory(metadata=_metadata(gl_http_client))

    with pytest.raises(ToolException, match=expected) as error:
        await tool._execute()

    assert "scope" not in str(error.value).replace("Do not suggest changing scopes", "")


def test_inputs_reject_malformed_timestamps_and_large_limits():
    with pytest.raises(ValidationError):
        SlackCurrentChannelRepliesInput(ts="1; DROP")
    with pytest.raises(ValidationError):
        SlackCurrentChannelHistoryInput(latest="yesterday")
    with pytest.raises(ValidationError):
        SlackCurrentChannelHistoryInput(limit=51)


def test_display_messages_describe_the_read(gl_http_client):
    history = SlackCurrentChannelHistory(metadata=_metadata(gl_http_client))
    replies = SlackCurrentChannelReplies(metadata=_metadata(gl_http_client))

    assert (
        history.format_display_message(SlackCurrentChannelHistoryInput())
        == "Reading earlier messages in this channel"
    )
    assert (
        replies.format_display_message(SlackCurrentChannelRepliesInput(ts="1.5"))
        == "Reading a thread in this channel"
    )


def test_inputs_take_no_channel():
    for schema in (SlackCurrentChannelHistoryInput, SlackCurrentChannelRepliesInput):
        assert "channel" not in schema.model_fields


@pytest.mark.parametrize(
    ("registry_flow_id", "enabled"),
    [("slack_assistant", True), ("chat", False), (None, False)],
)
def test_only_the_slack_assistant_flow_gets_the_tools_pre_approved(
    tool_metadata, registry_flow_id, enabled
):
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab"],
        preapproved_tools=["read_only_gitlab"],
        tool_metadata=tool_metadata,
        registry_flow_id=registry_flow_id,
    )

    for name in ("slack_current_channel_history", "slack_current_channel_replies"):
        assert (name in registry._enabled_tools) is enabled
        if enabled:
            assert registry.is_preapproved(name)
