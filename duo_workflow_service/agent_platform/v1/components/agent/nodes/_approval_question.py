"""The question a tool approval asks, defined once for the node that shows it and the node that waits on it."""

from typing import Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage

from duo_workflow_service.agent_platform.core.inbox import Address, Question

__all__ = ["approval_question"]


def approval_question(
    history: Sequence[BaseMessage], asker: Optional[Address] = None
) -> Question:
    """What a tool approval asks: an approval of the last message's calls that need one.

    The question's ID is the ID of the ``AIMessage`` the calls came with, which the agent keeps in its history.

    Args:
        history: The agent's conversation history, ending with the message the approval guards.
        asker: The address of the component the gate asks for.

    Raises:
        RuntimeError: If the last message has no ID to answer to.
    """
    guarded = history[-1] if history else None
    if not isinstance(guarded, AIMessage) or not guarded.id:
        raise RuntimeError("No message with an ID found to ask approval for")
    return Question(in_reply_to=guarded.id, asker=str(asker) if asker else None)
