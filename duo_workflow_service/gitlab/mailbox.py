"""The call a run makes when it starts to list the session's queued mailbox messages.

GitLab consumes a message with the first checkpoint save that names it (`GitLabWorkflow`).
"""

import re
from dataclasses import dataclass
from typing import Any

import structlog

from duo_workflow_service.checkpointer.mailbox_ledger import (
    MAX_CONSUMED_MESSAGES_PER_SAVE,
)
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.gitlab.http_client import (
    GitlabHttpClient,
    is_response_size_limit_error,
)

__all__ = [
    "MAILBOX_CAPABILITY",
    "MAX_MAILBOX_MESSAGES_PER_RUN",
    "MailboxListError",
    "MailboxMessage",
    "queued_mailbox_messages",
]

log = structlog.stdlib.get_logger("mailbox")

# GitLab declares it for a session whose messages it keeps as mailbox rows.
MAILBOX_CAPABILITY = "mailbox"

# A run takes no more than one checkpoint save can name, and the rest stay queued.
# GitLab's own page cap (`Kaminari.config.max_per_page`) is 100 as well, so raising the
# save cap alone would leave this list at 100.
MAX_MAILBOX_MESSAGES_PER_RUN = MAX_CONSUMED_MESSAGES_PER_SAVE

_MAILBOX_EVENT_TYPE = "mailbox_message"
# A mailbox message's ID is a UUID. GitLab stores it in lower case, and the check accepts either case.
_MESSAGE_ID = re.compile(
    r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z", re.IGNORECASE
)


class MailboxListError(InvalidRequestException):
    """Raised when the session's queued mailbox messages can't be listed, or the answer can't be used.

    The run doesn't start and the rows stay queued. As an ``InvalidRequestException`` the session is not dropped and
    gets no error entry. The server answers it as a fault on the service side, not as bad input.
    """

    def __init__(self) -> None:
        super().__init__(
            "The session's messages could not be read from GitLab. Try again."
        )


@dataclass(frozen=True, slots=True)
class MailboxMessage:
    """One queued message: the ID the checkpoint save names to consume it, and its text."""

    id: str
    text: str


async def queued_mailbox_messages(
    client: GitlabHttpClient, workflow_id: str
) -> list[MailboxMessage]:
    """List the session's queued mailbox messages, oldest first, at most `MAX_MAILBOX_MESSAGES_PER_RUN` of them.

    A page of large messages can be more than one gRPC message holds, and Workhorse then aborts the answer. The call
    then asks for half as many, down to one, as the checkpoint walk does, and the rest wait for the next run.

    Raises `MailboxListError` when the call fails, or GitLab doesn't answer with a list of queued mailbox messages.
    """
    per_page = MAX_MAILBOX_MESSAGES_PER_RUN
    while True:
        try:
            response = await client.aget(
                path=f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/events",
                params={"event_type": _MAILBOX_EVENT_TYPE, "per_page": per_page},
                parse_json=True,
            )
            break
        except Exception as error:
            if is_response_size_limit_error(error) and per_page > 1:
                per_page //= 2
                log.warning(
                    "Mailbox messages exceeded the gRPC message size limit; asking for fewer",
                    workflow_id=workflow_id,
                    per_page=per_page,
                )
                continue
            log.error(
                "Failed to list mailbox messages",
                workflow_id=workflow_id,
                exc_info=error,
            )
            raise MailboxListError() from error

    if not response.is_success():
        # The status only: an error body can echo a message's text.
        log.error(
            "Failed to list mailbox messages",
            workflow_id=workflow_id,
            status_code=response.status_code,
        )
        raise MailboxListError()

    listed = response.body
    # One unusable item fails the whole list on purpose: the run doesn't start, and part of the list isn't delivered.
    # The row then stays queued and every start fails on it. Taking it out of the queue is gitlab-org/gitlab#644488.
    if not isinstance(listed, list) or not all(_is_message(item) for item in listed):
        log.error(
            "Unexpected mailbox messages response",
            workflow_id=workflow_id,
            response_type=type(listed).__name__,
        )
        raise MailboxListError()

    if len(listed) > per_page or response.headers.get("X-Next-Page"):
        log.warning(
            "More mailbox messages are queued than one run takes; the rest wait for the next run",
            workflow_id=workflow_id,
        )
    return [
        MailboxMessage(id=item["correlation_id"], text=item["message"])
        for item in listed[:per_page]
    ]


def _is_message(item: Any) -> bool:
    """Whether a listed item is a mailbox message the run can deliver and the save can name."""
    if not isinstance(item, dict):
        return False
    message_id, text = item.get("correlation_id"), item.get("message")
    if not isinstance(message_id, str) or not _MESSAGE_ID.match(message_id):
        return False
    if not isinstance(text, str):
        return False
    # Another type or status means GitLab didn't apply the filter.
    return (
        item.get("event_type") == _MAILBOX_EVENT_TYPE
        and item.get("event_status") == "queued"
    )
