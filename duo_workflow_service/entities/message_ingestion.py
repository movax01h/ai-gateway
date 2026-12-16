"""Shared user-message ingestion stages, consumed by every chat engine.

The legacy ``chat.Workflow`` and the engine-owned chat-partial path build user
turns from the same raw inputs: text, additional context, and (once the
attachments contract lands) multimodal content blocks. These helpers are the
single place that message shape is defined; the per-engine callers stay thin.
"""

import html
import re
from collections.abc import Mapping
from typing import Any, Optional, Union

from langchain_core.messages import HumanMessage
from langchain_core.messages.content import (
    PlainTextContentBlock,
    create_plaintext_block,
)

from duo_workflow_service.workflows.type_definitions import AdditionalContext

__all__ = [
    "ATTACHMENTS_KWARG",
    "ContentBlock",
    "assemble_user_message",
    "attached_document_blocks",
    "document_text_block",
    "is_attached_document",
    "non_blank_text_block",
    "split_text_blocks",
]

# Where a user message keeps the records of its session files. The checkpoint keeps
# ``additional_kwargs``, and the prompt layer renders only ``additional_context``.
ATTACHMENTS_KWARG = "attachments"

# Element type of a langchain message content list. The ``str`` arm exists for
# compatibility with ``HumanMessage(content=...)`` (``list`` is invariant);
# these helpers only ever produce dict blocks.
ContentBlock = Union[str, dict[str, Any]]

# The request items that are documents the user attached to the message: the Duo CLI's `@` files and an IDE's
# selections. Both are plain text with a path, so they become one block type; `context` keeps the difference.
_ATTACHED_DOCUMENTS = {"file": None, "snippet": "A selection from this file"}
# Not a category, so not in `_ATTACHED_DOCUMENTS`: `gitlab-lsp` sends it as a selection with `source: "output"`.
_OUTPUT_SELECTION_CONTEXT = "A selection from this output channel"

# The frame an attached document reads in. Its own tags are the only thing encoded in the document, so a file that
# contains them can't close the frame early.
_DOCUMENT_TAG = "attached_document"
_DOCUMENT_TAG_IN_TEXT = re.compile(rf"<(\s*/?\s*{_DOCUMENT_TAG})", re.IGNORECASE)


def is_attached_document(item: AdditionalContext) -> bool:
    """Whether a request item is a document attached to the message rather than context for the session."""
    return item.category in _ATTACHED_DOCUMENTS


def attached_document_blocks(
    additional_context: Optional[list[AdditionalContext]],
) -> list[PlainTextContentBlock]:
    """The documents attached to a message, as LangChain `text-plain` blocks titled with their path."""
    return [
        create_plaintext_block(
            text=item.content,
            title=_document_title(item),
            context=_document_context(item),
        )
        for item in additional_context or []
        if is_attached_document(item) and item.content
    ]


def _document_title(item: AdditionalContext) -> Optional[str]:
    # The path in the workspace, as the agent's file tools take it. The ID can be no path at all: `gitlab-lsp` gives
    # an `@` file its absolute URI and an editor selection a random `editor_selection:<uuid>`. An output channel's
    # selection has no path, so its channel name stands in for it.
    metadata = item.metadata or {}
    title = metadata.get("fileName" if _is_output_selection(item) else "relativePath")
    if isinstance(title, str) and title:
        return title
    return item.id or None


def _document_context(item: AdditionalContext) -> Optional[str]:
    if _is_output_selection(item):
        return _OUTPUT_SELECTION_CONTEXT
    # `gitlab-lsp` sends an editor selection as a `file` item with the `snippet` subtype.
    if (item.metadata or {}).get("subType") == "snippet":
        return _ATTACHED_DOCUMENTS["snippet"]
    return _ATTACHED_DOCUMENTS[item.category]


def _is_output_selection(item: AdditionalContext) -> bool:
    return (item.metadata or {}).get("source") == "output"


def document_text_block(document: Mapping[str, Any]) -> dict[str, str]:
    """A `text-plain` block as a text block that every model client sends, framed with its title and context.

    Model clients disagree on `text-plain`: Anthropic's sends a native document, OpenAI's and Google's refuse it. As
    text it reads the same on every model, and a history that holds it survives a change of model. The content stays
    as the client sent it, as `read_file` returns a file verbatim, so an edit can match it exactly.
    """
    attributes = "".join(
        f' {key}="{html.escape(value, quote=True)}"'
        for key in ("title", "context")
        if isinstance(value := document.get(key), str)
    )
    text = _DOCUMENT_TAG_IN_TEXT.sub(r"&lt;\1", document["text"])
    return {
        "type": "text",
        "text": f"<{_DOCUMENT_TAG}{attributes}>\n{text}\n</{_DOCUMENT_TAG}>",
    }


def non_blank_text_block(text: str) -> list[ContentBlock]:
    """Wrap text as a one-element text-block list, or empty if blank.

    Providers reject degenerate text blocks, so every path that builds list content must apply the same blankness rule;
    this is that rule's one home.
    """
    return [{"type": "text", "text": text}] if text.strip() else []


def assemble_user_message(
    text: str,
    additional_context: Optional[list[AdditionalContext]] = None,
    content_blocks: Optional[list[dict[str, Any]]] = None,
    attachments: Optional[list[dict[str, Any]]] = None,
) -> HumanMessage:
    """Build the user-turn ``HumanMessage`` a chat engine appends to history.

    Without ``content_blocks`` this reproduces the legacy shape exactly: string
    content plus the additional-context metadata the prompt layer renders. With
    blocks, content becomes a list carrying the text block first, so multimodal
    payloads ride the message without any per-engine format. ``attachments`` are
    the turn's session file records, kept under :data:`ATTACHMENTS_KWARG`.
    """
    additional_kwargs: dict[str, Any] = {"additional_context": additional_context}
    if attachments:
        additional_kwargs[ATTACHMENTS_KWARG] = list(attachments)
    if not content_blocks:
        return HumanMessage(content=text, additional_kwargs=additional_kwargs)

    blocks: list[ContentBlock] = non_blank_text_block(text)
    blocks.extend(content_blocks)
    return HumanMessage(content=blocks, additional_kwargs=additional_kwargs)


def split_text_blocks(content: list[Any]) -> tuple[str, list[Any]]:
    """Split list content into its leading text and the blocks that follow it.

    Returns the text pieces before the first non-text block joined with newlines, and every block from there on in its
    original order. Callers that re-render text through a jinja template use this to keep non-text blocks (e.g. images)
    out of the template path, which would otherwise flatten them to their repr. Text after the first image stays where
    it is, so a label written just before its image (see ``attachment_content_blocks``) still sits next to it, and the
    model can tell several images apart.
    """
    texts: list[str] = []
    for index, block in enumerate(content):
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        else:
            return "\n".join(texts), list(content[index:])
    return "\n".join(texts), []
