import json
import re
from abc import abstractmethod
from textwrap import dedent
from typing import Any, ClassVar, Literal, Optional, Type

import structlog
from langchain.tools import ToolException
from pydantic import BaseModel, Field

from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError
from duo_workflow_service.policies.file_exclusion_policy import FileExclusionPolicy
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

log = structlog.stdlib.get_logger("search")


class BaseSearchInput(BaseModel):
    id: str = Field(description="The ID of the project or group")
    search: str = Field(description="The search term")
    search_type: Literal["projects", "groups"] = Field(
        description="Whether to search in a project or a group"
    )
    order_by: Optional[str] = Field(
        description="Sort results. Allowed value is created_at", default=None
    )
    sort: Optional[str] = Field(
        description="Sort order. Allowed values are asc or desc", default=None
    )


class GitLabSearchBase(DuoBaseTool):
    name: str = ""
    description: str = ""
    args_schema: Type[BaseModel] = BaseModel

    @classmethod
    def _get_description(cls, unique_description: str) -> str:
        # codespell:ignore-begin
        return f"""
        {unique_description}

        Search Term Syntax (for code search only):
        - filename: Search by filename: filename:*spec.rb
        - path: Search by repository location (full or partial matches): path:spec/workers/
        - extension: Search by file extension without . (exact matches only): extension:js
        - blob: Search by Git object ID (exact matches only): blob:998707*
        - Use quotes for exact phrase matches: "exact phrase"
        - Use + to specify AND condition: term1+term2
        - Use | for OR condition: term1|term2
        - Use - to exclude terms: -term
        - Use * for wildcard searches: ter*
        - Use \\ to escape special characters: \\#group
        - Use # for searching by issue or merge request ID: #123
        - Use ! for exact word match: !word
        - Use ~ followed by a number for fuzzy search: word~3
        - Parentheses can be used for grouping: (term1+term2)|term3

        Examples:
        - rails -filename:gemfile.lock: Returns rails in all files except the gemfile.lock file
        - RSpec.describe Resolvers -*builder: Returns RSpec.describe Resolvers that does not start with builder
        - bug | (display +banner): Returns bug or both display and banner
        - helper -extension:yml -extension:js: Returns helper in all files except files with a .yml or .js extension
        - helper path:lib/git: Returns helper in all files with a lib/git* path (for example, spec/lib/gitlab)
        - "hello world": Exact phrase match
        - hello+world: Contains both "hello" AND "world"
        - hello|world: Contains either "hello" OR "world"
        - hello -world: Contains "hello" but NOT "world"
        - hel*o: Matches "hello", "helio", etc.
        - \\#group: Searches for the literal "#group"
        - #123: Searches for issue or merge request with ID 123
        - !important: Matches the exact word "important"
        - hello~2: Fuzzy search for "hello" with up to 2 character differences
        - (hello+world)|"greeting message": Complex query

        Note: If a user is not a member of a private project or a private group, this tool is going to result in a 404 status code.
        """
        # codespell:ignore-end

    @abstractmethod
    async def _execute(self, *args: Any, **kwargs: Any) -> str:
        pass

    def _search_resource_id(self, id: str, search_type: str = "projects") -> str:
        try:
            if search_type == "groups":
                return self._normalize_group_id(id)
            return self._normalize_project_id(id)
        except GitLabUrlParseError as e:
            raise ToolException(f"Failed to parse 'id': {e!s}") from e

    async def _perform_search(self, id: str, params: dict, search_type: str) -> str:
        resource_id = self._search_resource_id(id, search_type)

        url = f"/api/v4/{search_type}/{resource_id}/search"
        response = await self.gitlab_client.aget(path=url, params=params)

        body = self._process_http_response("search", response, log)

        return json.dumps({"search_results": body})

    def format_display_message(
        self, args: BaseSearchInput, _tool_response: Any = None
    ) -> str:
        return self.format_gitlab_search(self.name, args)

    def format_gitlab_search(self, tool_name, args: BaseSearchInput) -> str:
        search_id = args.id
        search_term = args.search
        search_type = args.search_type

        if "issue" in tool_name:
            scope = "issues"
        elif "merge_request" in tool_name:
            scope = "merge requests"
        elif "milestone" in tool_name:
            scope = "milestones"
        elif "project" in tool_name:
            scope = "projects"
        elif "blob" in tool_name:
            scope = "files"
        elif "commit" in tool_name:
            scope = "commits"
        elif "note" in tool_name:
            scope = "comments"
        elif "user" in tool_name:
            scope = "users"
        else:
            scope = "items"

        return (
            f"Search for {scope} with term '{search_term}' in {search_type} {search_id}"
        )


class GroupProjectSearch(GitLabSearchBase):
    name: str = "gitlab_group_project_search"
    unique_description: str = """
    Search for projects within a specified GitLab group.

    Parameters:
    - id: The ID of the group (required)
    - search_type: Must be "groups" for this search (required)
    - search: The search term (required). Do not use regex, use a blank string to search for all projects.
    - order_by: Sort results. Allowed value is 'created_at'
    - sort: Sort order. Allowed values are 'asc' or 'desc'

    Example 1: Search for all projects in group with an ID of 1:
    gitlab_group_project_search(id=1, search="", search_type="groups")

    Example 2: Search for projects with the word "test" in the name, in group ID 100,
    in descending order, ordered by "created_at":
    gitlab_group_project_search(id=100, search="test", search_type="groups", order_by="created_at", sort="desc")
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = BaseSearchInput

    async def _execute(
        self,
        id: str,
        search: str,
        search_type: str,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "projects",
            "search": search,
        }
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)


class IssueSearchInput(BaseSearchInput):
    confidential: Optional[bool] = Field(
        description="Filter by confidentiality", default=None
    )
    state: Optional[str] = Field(description="Filter by state", default=None)


class IssueSearch(GitLabSearchBase):
    name: str = "gitlab_issue_search"
    description: str = "Search issues by keyword in projects or groups."
    args_schema: Type[BaseModel] = IssueSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        confidential: Optional[bool] = None,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
        state: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "issues",
            "search": search,
        }
        if confidential is not None:
            params["confidential"] = str(confidential).lower()
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort
        if state:
            params["state"] = state

        return await self._perform_search(id, params, search_type)


class MilestoneSearch(GitLabSearchBase):
    name: str = "gitlab_milestone_search"
    unique_description: str = """
    Search for milestones in the specified GitLab project or group.

    Parameters:
    - id: The ID of the project or group. In GitLab, a namespace and group are used interchangeably,
            so either a group_id or namespace_id can be used to fill this argument. (required)
    - search_type: Whether to search in a project or a group (required)
    - search: The search term (required)
    - order_by: Sort results. Allowed value is created_at
    - sort: Sort order. Allowed values are asc or desc

    An example tool_call is presented below
    {
        'id': 'toolu_01KqpqRQhTM2pxJrhtTscMWu',
        'name': 'gitlab_milestone_search',
        'type': 'tool_use'
        'input': {
            'id': 123,
            'search_type': 'projects',
            'scope': 'milestones',
            'search': 'Duo Workflow',
        },
    }
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = BaseSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "milestones",
            "search": search,
        }
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)


class UserSearch(GitLabSearchBase):
    name: str = "gitlab__user_search"
    unique_description: str = """
    Search for users in the specified GitLab project or group.

    Parameters:
    - id: The ID of the project or group owned by the authenticated user. In GitLab, a namespace and group are used interchangeably,
            so either a group_id or namespace_id can be used to fill this argument. (required)
    - search_type: Whether to search in a project or a group (required)
    - search: The search term (required)
    - order_by: Sort results. Allowed value is created_at
    - sort: Sort order. Allowed values are asc or desc

    An example tool_call is presented below
    {{
        'id': 'toolu_01KqpqRQhTM2pxJrhtTscMWu',
        'name': 'gitlab_project_user_search',
        'type': 'tool_use'
        'input': {{
            'id': 123,
            'search_type': 'groups',
            'scope': 'users',
            'search': 'Duo Workflow User',
        }},
    }}
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = BaseSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "users",
            "search": search,
        }
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)


class RefSearchInput(BaseSearchInput):
    ref: Optional[str] = Field(
        description="The name of a repository branch or tag to search on (only applicable for project searches)",
        default=None,
    )


# GitLab's search API returns 20 results per page by default and at most 100.
BLOB_SEARCH_DEFAULT_PER_PAGE = 20
BLOB_SEARCH_MAX_PER_PAGE = 100

# Headroom kept under `truncation_config.max_bytes`. A response over that limit
# is cut mid-result, which leaves invalid JSON, so blob search drops whole
# trailing results itself. The margin covers the envelope and secret redaction.
BLOB_SEARCH_SIZE_MARGIN_BYTES = 4 * 1024

INCOMPLETE_MORE_PAGES = (
    "More matches are on the next page. Fetch next_page to see them."
)
INCOMPLETE_TOO_LARGE = (
    "Some matches were left out because the results are too large. "
    "Narrow the query to see them."
)
INCOMPLETE_EXCLUDED = (
    "Some matches are hidden by the project's file exclusion settings."
)


class BaseBlobSearchInput(BaseModel):
    search: str = Field(description="The search term")
    order_by: Optional[str] = Field(
        description="Sort results. Allowed value is created_at", default=None
    )
    sort: Optional[str] = Field(
        description="Sort order. Allowed values are asc or desc", default=None
    )
    ref: Optional[str] = Field(
        description="The name of a repository branch or tag to search on",
        default=None,
    )
    per_page: int = Field(
        default=BLOB_SEARCH_DEFAULT_PER_PAGE,
        ge=1,
        le=BLOB_SEARCH_MAX_PER_PAGE,
        description=(
            f"Results per page (default: {BLOB_SEARCH_DEFAULT_PER_PAGE}, "
            f"max: {BLOB_SEARCH_MAX_PER_PAGE})"
        ),
    )
    page: int = Field(default=1, ge=1, description="Page number to fetch (default: 1)")


class _BlobSearchBase(GitLabSearchBase):
    """Shared by both `gitlab_blob_search` tools: paging, filtering and the response."""

    def _page_params(self, per_page: int, page: int) -> dict[str, int]:
        # Defensive check: tool options are validated at load, so this should not fail.
        if not 1 <= per_page <= BLOB_SEARCH_MAX_PER_PAGE:
            raise ToolException(
                f"Invalid per_page {per_page}: use a value from 1 to "
                f"{BLOB_SEARCH_MAX_PER_PAGE}."
            )
        if page < 1:
            raise ToolException(f"Invalid page {page}: pages start at 1.")
        return {"per_page": per_page, "page": page}

    def _filter_blob_results(self, results: list) -> list:
        """Filter blob search results using FileExclusionPolicy."""
        if not results:
            return results

        policy = FileExclusionPolicy(self.project)
        filtered_results = []
        for result in results:
            file_path = result.get("path") or result.get("filename")
            if not file_path or policy.is_allowed(file_path):
                filtered_results.append(result)

        return filtered_results

    def _trim_to_budget(self, results: list) -> list:
        """Keep the longest prefix of ``results`` whose JSON fits the size budget."""
        budget = self.truncation_config.max_bytes - BLOB_SEARCH_SIZE_MARGIN_BYTES
        size = len(json.dumps({"search_results": []}).encode())

        kept: list = []
        for result in results:
            added = len(json.dumps(result).encode()) + (len(", ") if kept else 0)
            if size + added > budget:
                break
            kept.append(result)
            size += added

        return kept

    def _blob_search_response(
        self, response: Any, body: Any, per_page: int, page: int
    ) -> str:
        """Return the allowed results with `incomplete`, `current_page` and `next_page`.

        `incomplete` lists why matches are missing, one sentence per reason, and is empty when the list is complete.
        """
        if not isinstance(body, list) or not all(isinstance(r, dict) for r in body):
            raise ToolException(
                "Blob search returned a response that is not a list of results. "
                "Retry the search."
            )

        headers = {
            key.lower(): value
            for key, value in getattr(response, "headers", {}).items()
        }
        next_page_header = str(headers.get("x-next-page", "")).strip()
        if next_page_header.isdigit():
            next_page: Optional[int] = int(next_page_header)
        elif len(body) >= per_page:
            # Basic search caps content matches at 100 + offset, so it omits X-Next-Page
            # when per_page >= 100.
            next_page = page + 1
        else:
            next_page = None

        filtered = self._filter_blob_results(body)
        results = self._trim_to_budget(filtered)
        if len(results) < len(filtered):
            # Later pages never show the results dropped here, so only narrowing helps.
            next_page = None

        incomplete = []
        if next_page is not None:
            incomplete.append(INCOMPLETE_MORE_PAGES)
        if len(results) < len(filtered):
            incomplete.append(INCOMPLETE_TOO_LARGE)
        if len(filtered) < len(body):
            incomplete.append(INCOMPLETE_EXCLUDED)

        return json.dumps(
            {
                "search_results": results,
                "incomplete": incomplete,
                "current_page": page,
                "next_page": next_page,
            }
        )


class BlobSearchInput(BaseBlobSearchInput):
    id: str = Field(
        description="The numeric ID or URL-encoded full path of the target project"
    )


class BlobSearch(_BlobSearchBase):
    name: str = "gitlab_blob_search"
    description: str = dedent("""
        Search file content in remote GitLab projects.
        SCOPE: Project-level only (group and instance-wide search not supported).

        Syntax for `search` parameter: keyword [filename:pattern] [path:dir/] [extension:type]
        - keyword: required, case-insensitive
        - filters: optional, space-separated, support `-` prefix excludes, exact literal matching only

        Valid examples:
        - rails filename:gemfile.lock
        - request filename:server -extension:rb path:src/core

        Invalid examples (DO NOT USE):
        - await run filename:*server* (WRONG - contains wildcards)
        """)
    args_schema: Type[BaseModel] = BlobSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        ref: Optional[str] = None,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
        per_page: int = BLOB_SEARCH_DEFAULT_PER_PAGE,
        page: int = 1,
    ) -> str:
        params: dict[str, Any] = {
            "scope": "blobs",
            "search": search,
            **self._page_params(per_page, page),
        }
        if ref:
            params["ref"] = ref
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        url = f"/api/v4/projects/{self._search_resource_id(id)}/search"

        response = await self.gitlab_client.aget(
            path=url, params=params, parse_json=True
        )

        body = self._process_http_response("Blob search", response, log)

        return self._blob_search_response(response, body, per_page, page)


class AdvanceBlobSearchInput(BaseBlobSearchInput):
    api_url: str = Field(
        description=r"Search endpoint. Use '/api/v4/projects/{id}/search' for project-level search, "
        "'/api/v4/groups/{id}/search' for group-level search, or '/api/v4/search' for instance-wide search. "
        "{id} accepts the numeric ID or URL-encoded full path of the target project or group."
    )
    ref: Optional[str] = Field(
        description="The name of a repository branch or tag to search on (only applicable for project searches)",
        default=None,
    )


class AdvanceBlobSearch(_BlobSearchBase):
    name: str = "gitlab_blob_search"
    description: str = dedent("""
        Search file content in remote GitLab projects.

        Syntax for `search` parameter: keyword [filename:pattern] [path:dir/] [extension:type]
        - keyword: required, case-insensitive
        - filters: optional, space-separated, support `-` prefix excludes, exact literal matching only

        Valid examples:
        - rails filename:gemfile.lock
        - request filename:server -extension:rb path:src/core

        Invalid examples (DO NOT USE):
        - await run filename:*server* (WRONG - contains wildcards)
        """)
    args_schema: Type[BaseModel] = AdvanceBlobSearchInput

    supersedes: ClassVar[Optional[Type[DuoBaseTool]]] = BlobSearch
    required_capability: ClassVar[frozenset[str]] = frozenset({"advanced_search"})

    def _validate_and_normalize_api_url(self, api_url: str) -> str:
        """Validate api_url matches allowed patterns and return normalized path."""
        url = api_url.lstrip("/")

        if url == "api/v4/search":
            return "/api/v4/search"

        # regex to match api/v4/(projects|groups)/<resource_id>/search
        # not allowed url traversal like `.` or `../..`
        match = re.match(
            r"^api/v4/(projects|groups)/(?!\.\.?/|\.\.?$)([^/]+)/search$", url
        )
        if match:
            scope, resource_id = match.groups()
            return f"/api/v4/{scope}/{resource_id}/search"

        raise ToolException(
            "Invalid api_url. Use '/api/v4/projects/{id}/search', "
            "'/api/v4/groups/{id}/search', or '/api/v4/search'. "
            "Note: {id} must be a numeric ID or URL-encoded full path."
        )

    async def _execute(
        self,
        *,
        search: str,
        api_url: str,
        ref: Optional[str] = None,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
        per_page: int = BLOB_SEARCH_DEFAULT_PER_PAGE,
        page: int = 1,
    ) -> str:
        api_url = self._validate_and_normalize_api_url(api_url)

        params: dict[str, Any] = {
            "scope": "blobs",
            "search": search,
            **self._page_params(per_page, page),
        }
        if ref and "projects" in api_url:
            params["ref"] = ref
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        response = await self.gitlab_client.aget(
            path=api_url, params=params, parse_json=True
        )

        body = self._process_http_response("advance blob search", response, log)

        return self._blob_search_response(response, body, per_page, page)


class CommitSearch(GitLabSearchBase):
    name: str = "gitlab_commit_search"
    unique_description: str = """
    Search for commits in the specified GitLab project or group.

    Parameters:
    - id: The ID of the project or group. In GitLab, a namespace and group are used interchangeably,
            so either a group_id or namespace_id can be used to fill this argument. (required)
    - search_type: Whether to search in a project or a group (required)
    - search: The search term (required)
    - ref: The name of a repository branch or tag to search on (only applicable for project searches)
    - order_by: Sort results. Allowed value is created_at
    - sort: Sort order. Allowed values are asc or desc

    An example tool_call is presented below
    {
        'id': 'toolu_01KqpqRQhTM2pxJrhtTscMWu',
        'name': 'gitlab_commit_search',
        'type': 'tool_use'
        'input': {
            'id': 123,
            'search_type': 'projects',
            'scope': 'commits',
            'search': 'Duo Workflow',
            'ref': 'main',
        },
    }
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = RefSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        ref: Optional[str] = None,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "commits",
            "search": search,
        }
        if ref and search_type == "projects":
            params["ref"] = ref
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)


class WikiBlobSearch(GitLabSearchBase):
    name: str = "gitlab_wiki_blob_search"
    unique_description: str = """
    Search for wiki blobs in the specified GitLab project or group. In GitLab, a "blob" refers to a file's content in a specific version of the repository.
    This can include source code files, text files, or any other file type stored in the repository.

    Parameters:
    - id: The ID of the project or group. In GitLab, a namespace and group are used interchangeably,
            so either a group_id or namespace_id can be used to fill this argument. (required)
    - search_type: Whether to search in a project or a group (required)
    - search: The search term (required)
    - ref: The name of a repository branch or tag to search on (only applicable for project searches)
    - order_by: Sort results. Allowed value is created_at
    - sort: Sort order. Allowed values are asc or desc

    An example tool_call is presented below
    {
        'id': 'toolu_01KqpqRQhTM2pxJrhtTscMWu',
        'name': 'gitlab_wiki_blob_search',
        'type': 'tool_use'
        'input': {
            'id': 123,
            'search_type': 'projects',
            'scope': 'wiki_blobs',
            'search': 'Duo Workflow',
            'ref': 'main',
        },
    }
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = RefSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        ref: Optional[str] = None,
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "wiki_blobs",
            "search": search,
        }
        if ref and search_type == "projects":
            params["ref"] = ref
        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)


class NoteSearch(GitLabSearchBase):
    name: str = "gitlab_note_search"
    unique_description: str = """
    Search for notes in the specified GitLab project.

    Parameters:
    - id: The ID of the project or group. In GitLab, a namespace and group are used interchangeably,
            so either a group_id or namespace_id can be used to fill this argument. (required)
    - search_type: Whether to search in a project or a group (required)
    - search: The search term (required)
    - order_by: Sort results. Allowed value is created_at
    - sort: Sort order. Allowed values are asc or desc

    An example tool_call is presented below
    {{
        'id': 'toolu_01KqpqRQhTM2pxJrhtTscMWu',
        'name': 'gitlab_project_note_search',
        'type': 'tool_use'
        'input': {{
            'id': 123,
            'search_type': 'groups',
            'scope': 'notes',
            'search': 'Duo Workflow',
        }},
    }}
    """
    description: str = GitLabSearchBase._get_description(unique_description)
    args_schema: Type[BaseModel] = BaseSearchInput

    async def _execute(
        self,
        *,
        id: str,
        search: str,
        search_type: Literal["projects", "groups"],
        order_by: Optional[str] = None,
        sort: Optional[str] = None,
    ) -> str:
        params = {
            "scope": "notes",
            "search": search,
        }

        if order_by:
            params["order_by"] = order_by
        if sort:
            params["sort"] = sort

        return await self._perform_search(id, params, search_type)
