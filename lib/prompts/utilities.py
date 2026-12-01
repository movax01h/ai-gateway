"""Shared prompt utilities for ai_gateway and duo_workflow_service.

This module contains utility functions for working with prompts that are used by both services and have minimal
dependencies.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, cast

from langchain_core.messages import SystemMessage
from langchain_core.prompt_values import ChatPromptValue, PromptValue
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.prompts.chat import MessageLikeRepresentation

from lib.feature_roots import default_project_root
from lib.session_owner.prompt import render_session_owner_block

__all__ = [
    "PromptSource",
    "ResolvedPromptTemplate",
    "merge_leading_system_messages",
    "prompt_template_to_messages",
    "render_security_block",
]

_SECURITY_BLOCK = (
    default_project_root()
    .joinpath(
        "ai", "shared", "common", "prompts", "tool_output_security", "1.0.0.jinja"
    )
    .read_text(encoding="utf-8")
    .rstrip("\n")
)


def render_security_block() -> str:
    """Return the tool output security policy.

    The text is the same in every session, so it can sit in the shared prompt prefix and be read from the prompt cache.
    The session owner is named in a separate block, see ``render_session_owner_block``.
    """
    return _SECURITY_BLOCK


def _is_system_message(message: MessageLikeRepresentation) -> bool:
    return isinstance(message, tuple) and str(message[0]).startswith("system")


def _insert_security_blocks(messages: list[MessageLikeRepresentation]) -> None:
    """Insert the static policy after the first system message and the session owner after the leading system run.

    The policy goes right behind the first system message, ahead of any session-specific system content, so the prefix
    up to it is the same in every session. The session owner differs per user and goes after the run of system messages
    that starts with the first one. Prompts without a system message get no block, as before.
    """
    first = next((i for i, m in enumerate(messages) if _is_system_message(m)), None)
    if first is None:
        return

    end = first
    while end < len(messages) and _is_system_message(messages[end]):
        end += 1

    # Each block is its own message, so neither needs a separator after it.
    # The owner goes in first: it sits after the policy, so inserting it does not shift the policy's position.
    if session_owner_block := render_session_owner_block():
        messages.insert(end, ("system", session_owner_block))
    messages.insert(first + 1, ("system", render_security_block()))


def merge_leading_system_messages(prompt: PromptValue) -> PromptValue:
    """Merge the leading run of system messages into one, for models that accept only one system message.

    Some chat templates (for example Qwen 3.x) reject any system message that is not the first message. Merging after
    rendering, instead of joining template strings, keeps text that Jinja would drop after an ``{% extends %}`` block.
    """
    messages = prompt.to_messages()
    end = 0
    while end < len(messages) and isinstance(messages[end], SystemMessage):
        end += 1

    if end < 2:
        return prompt

    merged = SystemMessage(content="\n\n".join(m.text for m in messages[:end]))
    return ChatPromptValue(messages=[merged, *messages[end:]])


def prompt_template_to_messages(
    tpl: dict[str, str | list[str]],
    tool_output_security: bool = True,
) -> Sequence[MessageLikeRepresentation]:
    """Convert a prompt template dictionary to a sequence of message representations.

    Automatically inserts the tool output security instruction as its own system message, directly after the first
    system message. The text is static, so the prefix up to and including it is byte-identical across sessions and is
    read from the prompt cache. When GitLab named the session owner, a second system message names them, after the
    leading run of system messages.
    Automatically appends an optional ``MessagesPlaceholder("history")`` when not already
    present, to prevent silent infinite loops when AgentNode passes history but the template
    does not declare it.

    Args:
        tpl: A dictionary mapping role names to content strings or lists of strings. If the
            role is "placeholder", it creates a MessagesPlaceholder instead of a tuple. When
            a role maps to a list of strings, each item becomes a separate message with that
            role, enabling multiple system messages for prompt caching purposes.
        tool_output_security: When True, insert the tool-output security block as a system
            message after the first system message. Set False for prompts without tool
            output, such as code completion.

    Returns:
        A sequence of message-like representations suitable for ChatPromptTemplate.

    Example:
        >>> tpl = {"system": "You are helpful", "placeholder": "history", "user": "Hello"}
        >>> messages = prompt_template_to_messages(tpl)
        >>> Returns: [("system", "You are helpful"), ("system", "<security>"), MessagesPlaceholder("history"),
        ...           ("user", "Hello")]

        >>> tpl = {"system": ["Static part", "Dynamic part"], "user": "Hello"}
        >>> messages = prompt_template_to_messages(tpl)
        >>> Returns: [("system", "Static part"), ("system", "<security>"), ("system", "Dynamic part"),
        ...           ("user", "Hello"), ...]
    """
    messages: list[MessageLikeRepresentation] = []
    for role, content in tpl.items():
        if role == "placeholder":
            messages.append(MessagesPlaceholder(cast(str, content)))
        else:
            msgs = [content] if isinstance(content, str) else content
            messages.extend((role, msg) for msg in msgs)

    if tool_output_security:
        _insert_security_blocks(messages)

    # Automatically add optional history placeholder if not present to prevent
    # silent infinite loops when AgentNode passes history but template doesn't declare it
    if not any(
        isinstance(m, MessagesPlaceholder) and m.variable_name == "history"
        for m in messages
    ):
        messages.append(MessagesPlaceholder("history", optional=True))

    return messages


class PromptSource(NamedTuple):
    """One template string a prompt renders, with the block it was written in.

    Attributes:
        block: The role or block the string was written in, such as `system`, `user` or `message`.
        text: The template source.
        provided_by_engine: Variables the component that renders this block passes to it at render, which an author
            never provides. The format only records which block they belong to; it supplies none of them, and a
            render without them still fails. Nothing downstream matches on block names.
    """

    block: str
    text: str
    provided_by_engine: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ResolvedPromptTemplate:
    """What a prompt renders, with its format resolved away.

    Whatever builds a model call reads this instead of the raw `prompt_template` or `template`, so it sees the same
    object either way.

    Attributes:
        prefix: The messages sent on every model call, including the history placeholder: where the author put
            it, or last.
        tail: The one user message rendered per batch of messages a component claims together and stored in its
            history, or None for a prompt in the old format, which stores no message of its own. One message, not a
            sequence: a structured `message` block renders as content blocks of this message, never as several.
    """

    prefix: Sequence[MessageLikeRepresentation]
    tail: Optional[MessageLikeRepresentation] = None

    @property
    def security_block_index(self) -> Optional[int]:
        """The index of the static tool output policy message in ``prefix``, or None when the prefix has none.

        The prefix up to and including this message is the same in every session, which is where the default cache
        breakpoint goes.
        """
        policy = ("system", render_security_block())
        return next((i for i, m in enumerate(self.prefix) if m == policy), None)
