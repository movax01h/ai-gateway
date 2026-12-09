from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException
from structlog.testing import capture_logs

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.gitlab.mailbox import (
    MAX_MAILBOX_MESSAGES_PER_RUN,
    MailboxListError,
    MailboxMessage,
    queued_mailbox_messages,
)


def _listed(number: int = 1, **fields: Any) -> dict[str, Any]:
    """A queued message as GitLab lists it."""
    return {
        "id": number,
        "correlation_id": f"00000000-0000-4000-8000-{number:012d}",
        "event_type": "mailbox_message",
        "event_status": "queued",
        "message": f"message {number}",
        **fields,
    }


def _client(
    body: Any, status_code: int = 200, headers: Optional[dict[str, str]] = None
) -> AsyncMock:
    client = AsyncMock()
    client.aget.return_value = GitLabHttpResponse(
        status_code=status_code, body=body, headers=headers
    )
    return client


@pytest.mark.asyncio
async def test_it_asks_for_one_page_of_the_sessions_queued_mailbox_messages():
    client = _client([_listed(1), _listed(2)])

    messages = await queued_mailbox_messages(client, "123")

    client.aget.assert_awaited_once_with(
        path="/api/v4/ai/duo_workflows/workflows/123/events",
        params={"event_type": "mailbox_message", "per_page": 100},
        parse_json=True,
    )
    # Each message keeps its row's ID, which the checkpoint save names to consume it, and GitLab's order.
    assert messages == [
        MailboxMessage(id="00000000-0000-4000-8000-000000000001", text="message 1"),
        MailboxMessage(id="00000000-0000-4000-8000-000000000002", text="message 2"),
    ]


@pytest.mark.asyncio
async def test_a_session_with_no_queued_message_lists_none():
    assert await queued_mailbox_messages(_client([]), "123") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body,headers",
    [
        ([_listed(number) for number in range(MAX_MAILBOX_MESSAGES_PER_RUN + 20)], {}),
        (
            [_listed(number) for number in range(MAX_MAILBOX_MESSAGES_PER_RUN)],
            {"X-Next-Page": "2"},
        ),
    ],
    ids=["a longer answer than the page asked for", "a next page"],
)
async def test_it_takes_no_more_than_one_save_can_name_and_says_that_more_are_queued(
    body, headers
):
    with capture_logs() as logs:
        messages = await queued_mailbox_messages(_client(body, headers=headers), "123")

    assert [message.text for message in messages] == [
        f"message {number}" for number in range(MAX_MAILBOX_MESSAGES_PER_RUN)
    ]
    [warning] = [log for log in logs if log["log_level"] == "warning"]
    assert "More mailbox messages are queued than one run takes" in warning["event"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,body",
    [
        (500, {"message": "boom"}),
        (404, {"message": "404 Not found"}),
        (200, {"message": "not a list"}),
        (200, ["not an object"]),
        (200, [_listed(correlation_id=None)]),
        (200, [_listed(correlation_id="  ")]),
        (200, [_listed(correlation_id="row-1")]),
        (200, [_listed(message=None)]),
        (200, [_listed(event_type="message")]),
        (
            200,
            [{key: value for key, value in _listed().items() if key != "event_type"}],
        ),
        (200, [_listed(event_status="consumed")]),
        (200, [_listed(1), _listed(2, message=7)]),
    ],
    ids=[
        "500",
        "404",
        "not a list",
        "an item that is not an object",
        "an item with no ID",
        "an item with a blank ID",
        "an ID that is not a UUID",
        "an item with no text",
        "an event of another type",
        "an item that does not say its type",
        "an item that is not queued",
        "one item of several",
    ],
)
async def test_an_answer_it_cannot_use_is_an_error_with_a_fixed_text(status_code, body):
    with pytest.raises(MailboxListError) as raised, capture_logs() as logs:
        await queued_mailbox_messages(_client(body, status_code), "123")

    # The text reaches the client, so it holds nothing of GitLab's answer. The log does.
    assert str(raised.value) == (
        "The session's messages could not be read from GitLab. Try again."
    )
    assert [log["log_level"] for log in logs] == ["error"]


@pytest.mark.asyncio
async def test_a_call_that_raises_is_the_same_error():
    client = AsyncMock()
    client.aget.side_effect = ToolException("The executor did not answer.")

    with pytest.raises(MailboxListError) as raised:
        await queued_mailbox_messages(client, "123")

    assert isinstance(raised.value.__cause__, ToolException)


@pytest.mark.asyncio
async def test_a_full_page_with_no_next_page_takes_every_message_and_warns_of_nothing():
    body = [_listed(number) for number in range(MAX_MAILBOX_MESSAGES_PER_RUN)]

    with capture_logs() as logs:
        messages = await queued_mailbox_messages(_client(body), "123")

    assert len(messages) == MAX_MAILBOX_MESSAGES_PER_RUN
    assert logs == []


@pytest.mark.asyncio
async def test_an_empty_next_page_header_is_the_last_page():
    with capture_logs() as logs:
        messages = await queued_mailbox_messages(
            _client([_listed()], headers={"X-Next-Page": ""}), "123"
        )

    assert len(messages) == 1
    assert logs == []


@pytest.mark.asyncio
async def test_no_log_line_holds_the_text_of_a_message():
    with capture_logs() as logs:
        await queued_mailbox_messages(
            _client([_listed(message="a private text")]), "123"
        )
        with pytest.raises(MailboxListError):
            await queued_mailbox_messages(
                _client([_listed(message="a private text", event_status="returned")]),
                "123",
            )

    assert logs
    assert "a private text" not in repr(logs)


@pytest.mark.asyncio
async def test_a_failed_list_logs_the_status_and_not_the_answer():
    with capture_logs() as logs, pytest.raises(MailboxListError):
        await queued_mailbox_messages(
            _client({"message": "a private text"}, status_code=500), "123"
        )

    assert [log["status_code"] for log in logs] == [500]
    assert "a private text" not in repr(logs)


_TOO_BIG = ToolException(
    "Failed to execute action: exceeded size limit of the gRPC message"
)


@pytest.mark.asyncio
async def test_a_page_too_big_for_one_grpc_message_is_asked_for_again_with_half_as_many():
    client = AsyncMock()
    client.aget.side_effect = [
        _TOO_BIG,
        _TOO_BIG,
        GitLabHttpResponse(
            status_code=200, body=[_listed(1), _listed(2)], headers={"X-Next-Page": "2"}
        ),
    ]

    with capture_logs() as logs:
        messages = await queued_mailbox_messages(client, "123")

    assert [
        call.kwargs["params"]["per_page"] for call in client.aget.call_args_list
    ] == [
        MAX_MAILBOX_MESSAGES_PER_RUN,
        MAX_MAILBOX_MESSAGES_PER_RUN // 2,
        MAX_MAILBOX_MESSAGES_PER_RUN // 4,
    ]
    assert [message.text for message in messages] == ["message 1", "message 2"]
    # The rest wait for the next run.
    assert "More mailbox messages are queued than one run takes" in logs[-1]["event"]


@pytest.mark.asyncio
async def test_one_message_too_big_for_a_grpc_message_is_the_list_error():
    client = AsyncMock()
    client.aget.side_effect = _TOO_BIG

    with pytest.raises(MailboxListError):
        await queued_mailbox_messages(client, "123")

    assert client.aget.call_args_list[-1].kwargs["params"]["per_page"] == 1
