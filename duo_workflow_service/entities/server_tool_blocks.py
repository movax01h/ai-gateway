"""Project server-side tool content blocks (e.g. web search) to UiChatLog."""

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from typing import Any, Iterator, Optional, TypeGuard, Union
from urllib.parse import urlsplit

import structlog

from ai_gateway.models.v2._model_compat import streamed_tool_input
from ai_gateway.models.v2.web_search_support import WEB_SEARCH_MAX_PER_REQUEST
from duo_workflow_service.entities import _openai_web_search as openai_web_search
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    SourceLink,
    ToolStatus,
    UiChatLog,
    build_tool_info,
)
from duo_workflow_service.security.secret_redaction import redact_secrets_for_ui

log = structlog.stdlib.get_logger("server_tool_blocks")

WEB_SEARCH_TOOL_NAME = "web_search"
WEB_FETCH_TOOL_NAME = "web_fetch"
FIND_IN_PAGE_TOOL_NAME = "find_in_page"
BLOCKED_WEBSITE_MESSAGE = "Blocked for web search"
SEARCH_LIMIT_REACHED_CARD_TEXT = "Skipped: the web search limit was reached."
_SEARCH_UNFINISHED_CARD_TEXT = "Skipped: the web search did not finish."
# Anthropic's error code for a web tool past its ``max_uses``.
_MAX_USES_EXCEEDED_ERROR_CODE = "max_uses_exceeded"

# Set by the workflow from its config.
web_search_denied_domains: ContextVar[Sequence[str]] = ContextVar(
    "web_search_denied_domains", default=()
)


def native_web_call(call_block: Any) -> Optional[str]:
    """The web tool the provider ran itself, on either provider's shape.

    The fallback tool answers to the same name, so only the block type tells them apart.
    """
    if openai_web_search.is_call_block(call_block):
        return openai_web_search.tool_name(call_block)

    if _is_anthropic_server_tool_use_block(call_block) and call_block.get("name") in (
        WEB_SEARCH_TOOL_NAME,
        WEB_FETCH_TOOL_NAME,
    ):
        return call_block["name"]
    return None


def native_web_call_succeeded(call_block: dict, content: list) -> bool:
    """Whether the provider completed this call without an error, even when it found nothing.

    OpenAI marks the call block itself; Anthropic reports the outcome in the paired result block, and a call with no
    result block never completed.
    """
    if openai_web_search.is_call_block(call_block):
        return call_block.get("status") == "completed"

    result = next(
        (
            block
            for block in content
            if _is_anthropic_server_tool_result_block(block)
            and block.get("tool_use_id") == call_block.get("id")
        ),
        None,
    )
    if result is None:
        return False
    outcome = result.get("content")
    return not (
        isinstance(outcome, dict)
        and str(outcome.get("type", "")).endswith("_tool_result_error")
    )


def fetched_urls(call_block: dict) -> list[str]:
    """Every page a fetch call read; one OpenAI ``open_page`` can read several."""
    if openai_web_search.is_call_block(call_block):
        return openai_web_search.read_urls(call_block)
    tool_input = call_block.get("input") or streamed_tool_input(call_block)
    url = tool_input.get("url") if isinstance(tool_input, dict) else None
    return [url] if isinstance(url, str) and url else []


def _is_anthropic_server_tool_use_block(block: Any) -> TypeGuard[dict]:
    """Matches any ``*_tool_use`` type; bare ``tool_use`` excluded by the ``_`` prefix."""
    return isinstance(block, dict) and str(block.get("type", "")).endswith("_tool_use")


def _is_anthropic_server_tool_result_block(block: Any) -> TypeGuard[dict]:
    """Matches any ``*_tool_result`` type; bare ``tool_result`` excluded by the ``_`` prefix."""
    return isinstance(block, dict) and str(block.get("type", "")).endswith(
        "_tool_result"
    )


def _is_server_tool_call_block(block: Any) -> TypeGuard[dict]:
    return _is_anthropic_server_tool_use_block(
        block
    ) or openai_web_search.is_call_block(block)


def discarded_server_tool_cards(
    message: Any, *, component_name: Optional[str] = None
) -> list[UiChatLog]:
    """The cards for the server-tool calls ``message`` holds the results of.

    For a response that is thrown away and retried. No later response repeats a result, and the copy of the response the
    history stores does not hold it, so the cards are written here, from the response as the model sent it, or never.
    A call without a result gets a cancelled card, see ``ServerToolResults.build_ui_chat_log``.
    """
    results = ServerToolResults(getattr(message, "content", None))
    return [
        results.build_ui_chat_log(
            segment.block, component_name=component_name, settled=True
        )
        for segment in results.segments(None)
        if isinstance(segment, ServerToolBoundary)
    ]


def source_links(tool_response: Any) -> list[SourceLink]:
    """``{title, url}`` per http(s) source; no snippets or encrypted payloads."""
    items = tool_response if isinstance(tool_response, list) else []
    links: list[SourceLink] = []
    for item in items:
        url = item.get("url") if isinstance(item, dict) else None
        if isinstance(url, str) and url.lower().startswith(("https://", "http://")):
            title = item.get("title")
            if not (isinstance(title, str) and title):
                title = url
            links.append({"title": title, "url": url})
    return links


def text_segment_id(message_id: Optional[str], tool_count: int) -> Optional[str]:
    """Message id for the text segment after ``tool_count`` tool calls."""
    return message_id if tool_count == 0 else f"{message_id}:seg{tool_count}"


@dataclass
class AgentTextSegment:
    """A run of assistant text between two server-tool boundaries."""

    key: Optional[str]
    text: str
    index: int  # number of tool boundaries seen before this segment


@dataclass
class ServerToolBoundary:
    """A server-tool call block, in its position within the content stream."""

    block: dict
    index: int  # 0-based position among tool boundaries


ServerToolSegment = Union[AgentTextSegment, ServerToolBoundary]


def split_content_around_server_tools(
    content: list, message_id: Optional[str]
) -> Iterator[ServerToolSegment]:
    """Yield ordered text segments and the server-tool blocks that split them.

    Sole source of segmentation and keying, shared by the streaming and final-message paths.
    """
    tool_count = 0
    parts: list[str] = []

    def emit_accumulated_text() -> Iterator[AgentTextSegment]:
        """Emit the text accumulated since the last tool boundary, if any."""
        text = "".join(parts)
        if text:
            yield AgentTextSegment(
                text_segment_id(message_id, tool_count), text, tool_count
            )

    for block in content:
        if _is_server_tool_call_block(block):
            yield from emit_accumulated_text()
            parts = []
            yield ServerToolBoundary(block, tool_count)
            tool_count += 1
        elif _is_anthropic_server_tool_result_block(block):
            continue
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif isinstance(block, str):
            parts.append(block)
    yield from emit_accumulated_text()


def warn_unmatched_server_tool_results(content: Any) -> None:
    """Log server-tool blocks we could not place: a result with no call, an unknown action type."""
    blocks: list = content if isinstance(content, list) else []
    use_ids = {
        block.get("id")
        for block in blocks
        if _is_anthropic_server_tool_use_block(block)
    }
    for block in blocks:
        if (
            _is_anthropic_server_tool_result_block(block)
            and block.get("tool_use_id") not in use_ids
        ):
            log.warning(
                "Server tool result has no matching server tool use block",
                tool_use_id=block.get("tool_use_id"),
                block_type=block.get("type"),
            )
        elif openai_web_search.is_call_block(
            block
        ) and not openai_web_search.is_known_action(block):
            log.warning(
                "Server tool call has an unmapped action type; card falls back to web_search",
                action_type=(block.get("action") or {}).get("type"),
            )


class ServerToolResults:
    """The results behind each server-tool call in a message, and the TOOL card built from them.

    Anthropic pairs every call with a ``*_tool_result`` block; OpenAI emits none, so its
    results are reassembled from the whole message.
    """

    def __init__(self, content: Any):
        self._blocks: list = content if isinstance(content, list) else []
        self._denied_domains = web_search_denied_domains.get()

    @cached_property
    def _anthropic(self) -> dict[str, dict]:
        return {
            block["tool_use_id"]: block
            for block in self._blocks
            if _is_anthropic_server_tool_result_block(block)
            and block.get("tool_use_id")
        }

    @cached_property
    def _openai(self) -> dict[str, list[dict]]:
        """OpenAI results per call id, computed on first use: Anthropic messages never ask."""
        return openai_web_search.results_by_call_id(self._blocks)

    def build_ui_chat_log(
        self,
        call_block: dict,
        *,
        component_name: Optional[str] = None,
        settled: bool = False,
    ) -> UiChatLog:
        """The card for ``call_block``.

        ``settled`` says the message is complete, so no result will follow. An Anthropic call without a result is then
        ``CANCELLED``: the provider does not run a server tool that shares a response with a client tool call. An OpenAI
        call that is still ``PENDING`` will never run, so it becomes a ``FAILURE`` card. While the message streams (not
        ``settled``) a call stays ``PENDING``, since its result can still arrive.

        Args:
            call_block: The server-tool call block.
            component_name: Stamped on the card.
            settled: The message is complete, so no result will follow.
        """
        tool_response: Any
        if openai_web_search.is_call_block(call_block):
            name, args, status = openai_web_search.card_fields(call_block)
            tool_response = self._openai.get(call_block.get("id", ""))
            if settled and status == ToolStatus.PENDING:
                # ``max_tool_calls`` is per response; fewer finished calls means it was cut off for another reason.
                status = ToolStatus.FAILURE
                tool_response = (
                    SEARCH_LIMIT_REACHED_CARD_TEXT
                    if openai_web_search.finished_call_count(self._blocks)
                    >= WEB_SEARCH_MAX_PER_REQUEST
                    else _SEARCH_UNFINISHED_CARD_TEXT
                )
        else:
            result = self._anthropic.get(call_block.get("id", ""))
            name = call_block.get("name") or "server_tool"
            args = call_block.get("input") or streamed_tool_input(call_block)
            if result:
                status = ToolStatus.SUCCESS
            else:
                status = ToolStatus.CANCELLED if settled else ToolStatus.PENDING
            tool_response = (result or {}).get("content")
            if _is_result_error(tool_response):
                status = ToolStatus.FAILURE
                error_code = tool_response.get("error_code")
                if (
                    name in (WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME)
                    and error_code == _MAX_USES_EXCEEDED_ERROR_CODE
                ):
                    tool_response = SEARCH_LIMIT_REACHED_CARD_TEXT
                else:
                    tool_response = error_code

        if self.blocked_url(call_block) is not None:
            status, tool_response = ToolStatus.FAILURE, BLOCKED_WEBSITE_MESSAGE

        # The card shows args and sources verbatim, so they get the redaction a streamed client tool card's args get.
        # Empty means no key on both paths; `status` already says the search ran.
        tool_info = build_tool_info(
            name, redact_secrets_for_ui(args, tool_name=name), tool_response or None
        )
        if links := source_links(tool_response):
            tool_info["sources"] = redact_secrets_for_ui(links, tool_name=name)

        return UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            message_sub_type=name,
            content=f"Using {name}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=status,
            correlation_id=None,
            tool_info=tool_info,
            additional_context=None,
            message_id=call_block.get("id"),
            component_name=component_name,
        )

    def blocked_url(self, call_block: dict) -> Optional[str]:
        """The page URL a call could not open because the denylist blocks it.

        OpenAI reports no error, only an ``open_page`` with no results. Anthropic's ``url_not_allowed``
        also covers its own rules (robots.txt, private addresses). So both count only when the denylist matches.
        """
        # A blocked call reads no page besides the one it asked for.
        url = next(iter(fetched_urls(call_block)), None)
        if not _on_denylist(url, self._denied_domains):
            return None

        if openai_web_search.is_call_block(call_block):
            is_fetch = openai_web_search.tool_name(call_block) == WEB_FETCH_TOOL_NAME
            finished = call_block.get("status") == "completed"
            if is_fetch and finished and not call_block.get("results"):
                return url
            return None

        content = (self._anthropic.get(call_block.get("id", "")) or {}).get("content")
        if _is_result_error(content) and content.get("error_code") == "url_not_allowed":
            return url

        return None

    def segments(
        self, message_id: Optional[str], *, streaming: bool = False
    ) -> list[ServerToolSegment]:
        """The message's segments, plus a note before the text after the first blocked page.

        While streaming, the note waits for that text, so tool calls that arrive first stay above it.
        """
        segments = list(split_content_around_server_tools(self._blocks, message_id))
        blocked = [
            (position, url)
            for position, segment in enumerate(segments)
            if isinstance(segment, ServerToolBoundary)
            and (url := self.blocked_url(segment.block)) is not None
        ]
        if not blocked or message_id is None:
            return segments

        first_block = blocked[0][0]
        note_position = next(
            (
                position
                for position in range(first_block, len(segments))
                if isinstance(segments[position], AgentTextSegment)
            ),
            len(segments),
        )
        if streaming and note_position == len(segments):
            return segments

        # Index -1: the note is not part of the model's text.
        note = AgentTextSegment(
            f"{message_id}:blocked",
            _blocked_pages_note([url for _, url in blocked]),
            -1,
        )
        return [*segments[:note_position], note, *segments[note_position:]]


def _on_denylist(url: Optional[str], denied_domains: Sequence[str]) -> bool:
    """Whether ``url``'s host is a denied domain or one of its subdomains."""
    if not url or not denied_domains:
        return False
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False

    return any(
        host == domain or host.endswith(f".{domain}") for domain in denied_domains
    )


def _blocked_pages_note(urls: list[str]) -> str:
    # By host, so retries of one page are named once.
    hosts = list(dict.fromkeys(urlsplit(url).hostname or url for url in urls))
    pronoun = "it" if len(hosts) == 1 else "them"
    return (
        f"GitLab Duo couldn't open pages on {', '.join(hosts)}. "
        f"Your organization's settings block {pronoun} for web search."
    )


def _is_result_error(content: Any) -> TypeGuard[dict]:
    return isinstance(content, dict) and str(content.get("type", "")).endswith(
        "_tool_result_error"
    )
