"""An in-memory GitLab that keeps a session's mailbox messages and consumes them with a checkpoint save.

It adds to `InMemoryRails` the list of the queued messages, and what GitLab does with `consumed_message_ids`: it
stores the checkpoint and consumes the messages the save names as one step, or refuses both. It also checks every
save it accepts, so a test that reads `violations` knows that no message was consumed without its checkpoint:

- Never early: a save names a message only when its checkpoint holds the message.
- Never late: a stored checkpoint that holds a message leaves no row of it queued.

`lost_messages` is the check on what is left when the requests are over: every consumed message is in the newest
checkpoint of the lineage whose save consumed it.
"""

import asyncio
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse
from uuid import uuid4

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.json_encoder.encoder import CustomEncoder
from tests.duo_workflow_service.checkpointer.in_memory_rails import (
    GraphQLTipRails,
    InMemoryRails,
)

__all__ = [
    "DIE_AFTER",
    "DIE_BEFORE",
    "FAIL",
    "LOSE_REPLY",
    "SEND_TWICE",
    "Dead",
    "GraphQLTipMailboxRails",
    "MailboxRails",
    "Save",
]

# What can happen to one checkpoint save of a request.
# GitLab stores nothing and answers 500.
FAIL = "fail"
# GitLab stores the save, and the answer never arrives.
LOSE_REPLY = "lose reply"
# GitLab stores the save, the answer is lost, and the HTTP client sends the same save again.
SEND_TWICE = "send twice"
# The gateway dies before the save reaches GitLab.
DIE_BEFORE = "die before"
# The gateway dies after GitLab stored the save, before the answer arrives.
DIE_AFTER = "die after"

# GitLab refuses a save that names more messages, or an ID in another form.
_MAX_CONSUMED_MESSAGES = 100
_UUID = re.compile(
    r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z", re.I
)
# The channel an agent renders a message into.
_HISTORY = "conversation_history"
# What GitLab's event entity exposes.
_LISTED_FIELDS = ("id", "correlation_id", "event_type", "event_status", "message")


class Dead(Exception):
    """The gateway is gone: nothing it sends arrives, and nothing comes back."""


@dataclass(frozen=True)
class Save:
    """One checkpoint save as it reached GitLab."""

    status_code: int
    thread_ts: str
    consumed_message_ids: tuple[str, ...]
    checkpoint_ns: Optional[str]


class MailboxRails(InMemoryRails):
    """GitLab with a session's mailbox messages, and a checkpoint save that consumes them."""

    def __init__(self) -> None:
        super().__init__()
        self._mailbox: list[dict[str, Any]] = []
        # Every request, oldest first: the method, the path, and the body or the query.
        self.requests: list[tuple[str, str, Any]] = []
        # Every checkpoint save that reached GitLab, oldest first.
        self.saves: list[Save] = []
        self.violations: list[str] = []
        # What happens to the nth checkpoint save of the current request, counted from 1.
        self.faults: dict[int, str] = {}
        # The nth checkpoint save of the current request waits for its event before GitLab handles it.
        self.holds: dict[int, asyncio.Event] = {}
        # What the list of the queued messages answers in place of the messages.
        self.list_answer: Optional[GitLabHttpResponse] = None
        # Whether the gateway of the current request died. Called when it dies at a save, to end what it runs.
        self.dead = False
        self.on_death: Optional[Callable[[], Any]] = None
        self._saves_in_request = 0
        # Set when GitLab refuses a save with 409, for a test whose model call runs in a thread.
        self.refused = threading.Event()

    def queue(self, message: str) -> str:
        """Add a queued mailbox message, as GitLab does when the user sends one, and return its ID."""
        message_id = str(uuid4())
        self._mailbox.append(
            {
                "id": len(self._mailbox) + 1,
                "correlation_id": message_id,
                "event_type": "mailbox_message",
                "event_status": "queued",
                "message": message,
                "consumed_in": None,
            }
        )
        return message_id

    def hand_back(self, message_id: str) -> None:
        """Hand a message back to the user, as GitLab does with the queued ones when the session is stopped."""
        self._row(message_id)["event_status"] = "returned"

    def status_of(self, message_id: str) -> str:
        return self._row(message_id)["event_status"]

    def queued(self) -> list[dict[str, Any]]:
        """The queued messages, oldest first, as GitLab lists them."""
        return [
            {key: row[key] for key in _LISTED_FIELDS}
            for row in self._mailbox
            if row["event_status"] == "queued"
        ]

    def begin_request(
        self,
        faults: Optional[dict[int, str]] = None,
        holds: Optional[dict[int, asyncio.Event]] = None,
    ) -> None:
        """A new request to a gateway that is alive: its saves are counted from 1 again."""
        self.faults = dict(faults or {})
        self.holds = dict(holds or {})
        self.dead = False
        self.on_death = None
        self._saves_in_request = 0

    def consumed_message_ids_sent(self) -> list[tuple[int, tuple[str, ...]]]:
        """Each checkpoint save that named messages: GitLab's answer and the IDs."""
        return [
            (save.status_code, save.consumed_message_ids)
            for save in self.saves
            if save.consumed_message_ids
        ]

    def renders(self, text: str, checkpoint: Optional[dict[str, Any]] = None) -> int:
        """How many times a checkpoint's history holds `text`, in the newest top-level checkpoint when none is given."""
        if checkpoint is None:
            stored = self.stored()
            if not stored:
                return 0
            checkpoint = stored[-1]["checkpoint"]
        return _history(checkpoint).count(text)

    def list_calls(self) -> int:
        """How many times the gateway listed the queued messages."""
        return sum(
            1 for method, path, _ in self.requests if method == "GET" and _lists(path)
        )

    def lost_messages(self) -> list[str]:
        """The consumed messages that the newest checkpoint of their lineage doesn't hold."""
        lost = []
        for row in self._mailbox:
            if row["event_status"] != "consumed":
                continue
            lineage = [
                stored
                for stored in self._rows
                if stored["checkpoint_ns"] == row["consumed_in"]
            ]
            newest = max(lineage, key=lambda stored: stored["thread_ts"])
            if row["message"] not in _history(newest["checkpoint"]):
                lost.append(row["message"])
        return lost

    async def aget(
        self, path: str, object_hook: Optional[Callable] = None, **kwargs: Any
    ) -> GitLabHttpResponse:
        self._alive()
        params = kwargs.get("params") or {}
        self.requests.append(("GET", path, params))
        if _lists(path):
            return self._list_queued(params)
        return await super().aget(path, object_hook=object_hook, **kwargs)

    async def apost(
        self, path: str, body: Optional[str] = None, **kwargs: Any
    ) -> GitLabHttpResponse:
        self._alive()
        payload = json.loads(body or "{}")
        self.requests.append(("POST", path, payload))
        if path.endswith("/checkpoint_writes_batch"):
            return await super().apost(path, body, **kwargs)
        return await self._save_checkpoint(path, body, payload)

    async def apatch(
        self, path: str, body: Optional[str] = None, **kwargs: Any
    ) -> GitLabHttpResponse:
        self._alive()
        self.requests.append(("PATCH", path, json.loads(body or "{}")))
        return await super().apatch(path, body, **kwargs)

    def _alive(self) -> None:
        if self.dead:
            raise Dead("The gateway died.")

    def _die(self) -> None:
        self.dead = True
        if self.on_death is not None:
            self.on_death()
        raise Dead("The gateway died.")

    def _list_queued(self, params: dict[str, Any]) -> GitLabHttpResponse:
        if self.list_answer is not None:
            return self.list_answer
        if params.get("event_type") != "mailbox_message":
            # The list without the filter never has a mailbox message in it.
            return GitLabHttpResponse(status_code=200, body=[])
        # GitLab serves at most 100 for each page.
        per_page = min(int(params.get("per_page", 20)), 100)
        queued = self.queued()
        return GitLabHttpResponse(
            status_code=200,
            body=queued[:per_page],
            headers={"X-Next-Page": "2" if len(queued) > per_page else ""},
        )

    def _row(self, message_id: str) -> dict[str, Any]:
        return next(row for row in self._mailbox if row["correlation_id"] == message_id)

    async def _save_checkpoint(
        self, path: str, body: Optional[str], payload: dict[str, Any]
    ) -> GitLabHttpResponse:
        self._saves_in_request += 1
        nth = self._saves_in_request
        if (hold := self.holds.get(nth)) is not None:
            await hold.wait()
            self._alive()
        fault = self.faults.get(nth)
        if fault == DIE_BEFORE:
            self._die()
        if fault == FAIL:
            self._record(500, payload)
            return GitLabHttpResponse(status_code=500, body={"message": "Failed."})

        response = await self._store_and_consume(path, body, payload)
        if fault == DIE_AFTER:
            self._die()
        if fault == SEND_TWICE and response.is_success():
            return await self._store_and_consume(path, body, payload)
        if fault == LOSE_REPLY and response.is_success():
            return GitLabHttpResponse(status_code=504, body={"message": "No reply."})
        return response

    async def _store_and_consume(
        self, path: str, body: Optional[str], payload: dict[str, Any]
    ) -> GitLabHttpResponse:
        """Store the checkpoint and consume the messages it names, or do neither."""
        named = payload.get("consumed_message_ids")
        if named is not None and not _well_formed(named):
            self._record(400, payload)
            return GitLabHttpResponse(
                status_code=400, body={"message": "consumed_message_ids is invalid"}
            )
        ids = set(named or ())
        rows = [row for row in self._mailbox if row["correlation_id"] in ids]
        if len(rows) != len(ids) or any(
            row["event_status"] not in ("queued", "consumed") for row in rows
        ):
            self._record(409, payload)
            self.refused.set()
            return GitLabHttpResponse(
                status_code=409,
                body={
                    "message": "A message in consumed_message_ids is not a queued or"
                    " consumed mailbox message of this workflow"
                },
            )

        # The HTTP client sends a save again when the answer was lost. GitLab keeps one row for it.
        self._rows = [
            row for row in self._rows if row["thread_ts"] != payload["thread_ts"]
        ]
        response = await super().apost(path, body)
        self._check(payload, ids)
        for row in rows:
            if row["event_status"] == "queued":
                row["event_status"] = "consumed"
                row["consumed_in"] = payload.get("checkpoint_ns") or None
        self._record(response.status_code, payload)
        return response

    def _record(self, status_code: int, payload: dict[str, Any]) -> None:
        named = payload.get("consumed_message_ids") or ()
        self.saves.append(
            Save(
                status_code=status_code,
                thread_ts=payload.get("thread_ts", ""),
                consumed_message_ids=tuple(map(str, named)),
                checkpoint_ns=payload.get("checkpoint_ns") or None,
            )
        )

    def _check(self, payload: dict[str, Any], ids: set[str]) -> None:
        """Check the save GitLab just stored, in whichever lineage it is."""
        history = _history(self._rows[-1]["checkpoint"])
        for row in self._mailbox:
            held = row["message"] in history
            named = row["correlation_id"] in ids
            if named and not held:
                self.violations.append(
                    f"early: save {payload['thread_ts']} names {row['message']!r}, and its checkpoint doesn't hold it"
                )
            if held and not named and row["event_status"] == "queued":
                self.violations.append(
                    f"late: save {payload['thread_ts']} holds {row['message']!r}, and leaves its row queued"
                )


class GraphQLTipMailboxRails(MailboxRails, GraphQLTipRails):
    """`MailboxRails` that hands each request the tip as GraphQL's `latestCheckpoint` does."""


def _lists(path: str) -> bool:
    return urlparse(path).path.endswith("/events")


def _well_formed(named: Any) -> bool:
    return (
        isinstance(named, list)
        and len(named) <= _MAX_CONSUMED_MESSAGES
        and all(isinstance(item, str) and _UUID.match(item) for item in named)
    )


def _history(checkpoint: dict[str, Any]) -> str:
    history = (checkpoint.get("channel_values") or {}).get(_HISTORY)
    return json.dumps(history, cls=CustomEncoder)
