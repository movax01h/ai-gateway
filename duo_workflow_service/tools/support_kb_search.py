"""Search the GitLab Support knowledge base.

The knowledge base is the Zendesk Help Center served at support.gitlab.com, queried through the public Help Center
article search API (``GET /api/v2/help_center/articles/search``). The endpoint was manually verified on 2026-10-13 to
work without authentication.

The GitLab Support team approved this knowledge base as the source for the agent.
"""

import html
import json
import re
from typing import Any, ClassVar, Optional, Type
from urllib.parse import urlparse

import httpx
import structlog
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

__all__ = ["SupportKbSearch", "SupportKbSearchInput", "SupportKbSearchSettings"]

log = structlog.stdlib.get_logger("support_kb_search")

_DEFAULT_PAGE_SIZE = 4

_ARTICLE_SEARCH_PATH = "/api/v2/help_center/articles/search"

_MAX_QUERY_LENGTH = 500
"""Zendesk documents no limit on the search query.

500 characters fits a full error line. Even percent-encoded as multi-byte UTF-8 it stays under 6 KB, below the 8 KB
request line that HTTP servers commonly accept.
"""

_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
"""Zendesk wraps matched terms in ``<em>`` tags inside the snippet."""


class SupportKbSearchSettings(BaseSettings):
    """Connection settings for the GitLab Support knowledge base."""

    model_config = SettingsConfigDict(env_prefix="AIGW_SUPPORT_KB_SEARCH__")

    enabled: bool = False
    """Opt-in per deployment: the tool sends user text to ``base_url``, so a self-hosted service offers it only when its
    administrator enables it."""

    base_url: str = "https://support.gitlab.com"
    timeout_seconds: float = 10.0
    connect_timeout_seconds: float = 2.0
    """Kept short so a firewalled instance fails fast instead of waiting out ``timeout_seconds``."""


class SupportKbSearchInput(BaseModel):
    """Input for searching the GitLab Support knowledge base.

    Attributes:
        search: Search query matched against knowledge base articles, such as an error message or a feature name and
            symptom.
    """

    search: str = Field(
        description="The search term", min_length=1, max_length=_MAX_QUERY_LENGTH
    )


def _strip_html(text: str) -> str:
    """Remove tags, then decode entities such as ``&quot;`` that Zendesk escapes in snippets."""
    return html.unescape(_HTML_TAG_PATTERN.sub("", text)).strip()


def _is_article_on_host(url: Any, base_host: Optional[str]) -> bool:
    """Whether ``url`` is an https link on the knowledge base host, so results cannot point the user elsewhere.

    URLs with a backslash or userinfo are rejected: ``urlparse`` and browsers disagree on where the host of
    ``https://evil.com\\@support.gitlab.com`` ends, so the parsed hostname cannot be trusted for them.
    """
    if not base_host or not isinstance(url, str) or not url or "\\" in url:
        return False

    try:
        parsed = urlparse(url)
        if parsed.username is not None or parsed.password is not None:
            return False
        return parsed.scheme == "https" and parsed.hostname == base_host
    except ValueError:
        return False


def _parse_results(payload: Any, base_host: Optional[str]) -> list[dict[str, str]]:
    if not isinstance(payload, dict):
        raise ToolException("Support KB search returned a malformed payload")

    results = payload.get("results") or []

    return [
        {
            "title": article.get("title") or "",
            "url": article["html_url"],
            "snippet": _strip_html(article.get("snippet") or ""),
        }
        for article in results
        if isinstance(article, dict)
        and _is_article_on_host(article.get("html_url"), base_host)
    ][:_DEFAULT_PAGE_SIZE]


class SupportKbSearch(DuoBaseTool):
    """Tool that searches the GitLab Support knowledge base for troubleshooting articles.

    Queries the Help Center article search API configured by ``SupportKbSearchSettings`` and returns up to
    ``_DEFAULT_PAGE_SIZE`` articles as JSON, each with its title, URL, and a snippet with HTML tags removed. Articles
    whose URL is not an https link on the configured host are dropped. Results are marked ``UNTRUSTED_EXTERNAL``
    because the article content is fetched from an external service.

    The tool is only offered when ``AIGW_SUPPORT_KB_SEARCH__ENABLED`` is true (see ``is_deployed``).

    Raises:
        ToolException: If the knowledge base cannot be reached, returns an HTTP error or redirect status, or returns a
            malformed payload.
    """

    name: str = "gitlab_support_kb_search"
    description: str = """Search the GitLab Support knowledge base for known issues, workarounds, and
    troubleshooting articles written by the GitLab Support team.

    ## When to Use This Tool:
    - Before preparing a support ticket, to check for a known issue with a documented workaround
    - When the official GitLab documentation does not cover an error, a symptom, or an edge case
    - When the user reports a specific error message or unexpected behavior

    Parameters:
    - search: A concise search query, such as an error message or feature name and symptom (required)

    ## Guidelines for Creating Effective Search Queries:
    - Use generic terms from the error message, with identifying details removed: "502 error Gitaly timeout"
    - Combine the feature and the symptom: "runner registration token invalid"
    - Keep it short, and leave out filler words

    ## Privacy:
    - Build queries from generic error text and feature terms only. The query is sent to an external service
    - Never include tokens, secrets, hostnames, IP addresses, file paths, or personal or customer data
    """

    args_schema: Type[BaseModel] = SupportKbSearchInput
    trust_level: ToolTrustLevel = ToolTrustLevel.UNTRUSTED_EXTERNAL
    # Only the Support Assistant flow may use this tool, which also keeps it out of the public ListTools response.
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"support_assistant"})

    @classmethod
    def is_deployed(cls) -> bool:
        """Whether this deployment opted in to the tool, read at call time so tests and env changes take effect."""
        return SupportKbSearchSettings().enabled

    async def _execute(self, search: str) -> str:
        results = await self._fetch_articles(search)
        return json.dumps({"search_results": results})

    async def _fetch_articles(self, query: str) -> list[dict[str, str]]:
        settings = SupportKbSearchSettings()
        url = f"{settings.base_url.rstrip('/')}{_ARTICLE_SEARCH_PATH}"
        params: dict[str, str | int] = {"query": query, "per_page": _DEFAULT_PAGE_SIZE}

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    settings.timeout_seconds,
                    connect=settings.connect_timeout_seconds,
                )
            ) as client:
                response = await client.get(url, params=params)
        except httpx.HTTPError as exc:
            log.error(
                "Support KB search request could not be completed",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise ToolException(
                f"Support KB search failed: could not reach the knowledge base ({type(exc).__name__})"
            ) from exc

        # Redirects are not followed: the query must only go to the configured host, so any 3xx is an error.
        if response.status_code >= 300:
            log.error(
                "Support KB search request failed",
                status_code=response.status_code,
            )
            raise ToolException(
                f"Support KB search failed: knowledge base returned HTTP {response.status_code}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            log.error(
                "Support KB search returned a payload that is not valid JSON",
                error_type=type(exc).__name__,
            )
            raise ToolException(
                "Support KB search returned a malformed payload"
            ) from exc

        return _parse_results(payload, urlparse(settings.base_url).hostname)

    def format_display_message(
        self, args: SupportKbSearchInput, _tool_response: Any = None
    ) -> str:
        return f"Searching GitLab Support KB for: '{args.search}'"
