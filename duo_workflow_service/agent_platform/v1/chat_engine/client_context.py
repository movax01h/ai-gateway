"""A notice from the client, sent the way clients can today: in the request's `agent_platform_client_context` envelope.

Until clients write notices to the session's mailbox (ADR-003), the envelope is how a client tells the agent about a
request's situation, such as where the user mentioned it and how to answer, without the user seeing it. It belongs to
the request that brings it, so it reaches the agent as a notice with that request's message, and a request without one
brings none. A flow that declares the envelope reads it itself instead.

The engine reads the envelope for the agent, so the engine declares what it reads: the version constraint and schema
below, checked like any envelope a flow declares.
"""

from collections.abc import Iterable
from typing import Any, Final, Optional
from uuid import uuid4

from duo_workflow_service.agent_platform.core.inbox.message import Notice
from duo_workflow_service.agent_platform.core.inbox.part import TextPart

__all__ = [
    "CLIENT_CONTEXT_CATEGORY",
    "CLIENT_CONTEXT_SCHEMA",
    "CLIENT_CONTEXT_VERSION_CONSTRAINT",
    "client_context_notices",
]

CLIENT_CONTEXT_CATEGORY: Final = "agent_platform_client_context"
CLIENT_CONTEXT_VERSION_CONSTRAINT: Final = "^1.0.0"
CLIENT_CONTEXT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "additionalProperties": True,
    "properties": {"content": {"type": "string"}},
    "required": ["content"],
}


def client_context_notices(
    payload: dict[str, Any],
    recipients: Iterable[Optional[str]] = (None,),
) -> list[Notice]:
    """The notices for the client context a request brought.

    Args:
        payload: The envelope's content, resolved and checked against ``CLIENT_CONTEXT_SCHEMA``.
        recipients: Where the messages it came with go, ``None`` for unaddressed ones. Each gets the notice, so it
            reaches every agent a message of the request reaches.

    Returns:
        One notice per distinct recipient with the envelope's text, or none for a blank text.
    """
    text = payload["content"]
    if not text.strip():
        return []
    return [
        Notice(
            id=f"notice-{uuid4()!s}",
            content=(TextPart(type="text", text=text),),
            recipient=recipient,
        )
        for recipient in dict.fromkeys(recipients)
    ]
