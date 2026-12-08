import json
from abc import abstractmethod
from typing import (
    Any,
    Callable,
    ClassVar,
    List,
    NamedTuple,
    Optional,
    Type,
    cast,
    final,
    overload,
    override,
)
from urllib.parse import quote, unquote, urlparse

import structlog
from langchain_core.tools import BaseTool, ToolException
from packaging.version import Version
from pydantic import BaseModel, Field

from duo_workflow_service.entities.state import ApprovalSource, SourceLink
from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.gitlab.http_client import GitlabHttpClient, GitLabHttpResponse
from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError, GitLabUrlParser
from duo_workflow_service.policies.target_tool_governance import (
    enforce_target_tool_governance,
)
from duo_workflow_service.policies.tool_call_policy import (
    ACCEPTED_DECISIONS,
    ACCEPTED_DECISIONS_AFTER_APPROVAL,
    NoToolCallPolicyCheck,
    ToolCallPolicyCheck,
    ToolCallVerdict,
    other_tool_call,
)
from duo_workflow_service.security.secret_redaction import redact_secrets
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.tier_access_checker import TierAccessChecker
from duo_workflow_service.tools.tool_output_manager import (
    TruncationConfig,
    redact_window,
    truncate_redacted_window,
    truncate_tool_response,
)
from lib.context import (
    current_tool_call_id,
    current_tool_call_name,
    get_approval_source,
    running_tool_call,
)
from lib.feature_flags import FeatureFlag, is_feature_enabled

log = structlog.stdlib.get_logger("workflow")

DESCRIPTION_CHARACTER_LIMIT = 1_048_576

# Tools with a version below this threshold are considered experimental
# and are not exposed via the ListTools API.
STABLE_VERSION_THRESHOLD = Version("1.0.0")


def log_failed_request(
    logger: structlog.stdlib.BoundLogger,
    event: str,
    status_code: Any,
    **kwargs: Any,
) -> None:
    """Log a failed GitLab API request made by a tool.

    A 4xx response usually means the model asked for something that does not exist or is not accessible, for example
    a file path it guessed. The tool raises a ``ToolException`` that is returned to the model, so this is logged as a
    warning. Any other status points at GitLab or at our request and is logged as an error.
    """
    is_client_error = isinstance(status_code, int) and 400 <= status_code < 500
    log_method = logger.warning if is_client_error else logger.error
    log_method(event, status_code=status_code, **kwargs)


class ProjectURLValidationResult(NamedTuple):
    project_id: Optional[str]
    errors: List[str]


class PipelineValidationResult(NamedTuple):
    project_id: Optional[str]
    pipeline_iid: Optional[int]
    errors: List[str]


class MergeRequestValidationResult(NamedTuple):
    project_id: Optional[str]
    merge_request_iid: Optional[int]
    errors: List[str]


def format_tool_display_message(
    tool: BaseTool, args: Any, tool_response: Any = None
) -> Optional[str]:
    if not hasattr(tool, "format_display_message"):
        return None

    try:
        schema = getattr(tool, "args_schema", None)

        if isinstance(schema, type) and issubclass(schema, BaseModel):
            parsed = schema(**args)
            return tool.format_display_message(parsed, tool_response)

    except Exception:
        return DuoBaseTool.format_display_message(tool, args, tool_response)  # type: ignore[arg-type]

    return tool.format_display_message(args, tool_response)


class DuoBaseTool(BaseTool):
    eval_prompts: Optional[List[str]] = None

    # Default truncation configuration - tools can override this class attribute
    truncation_config: TruncationConfig = Field(default_factory=TruncationConfig)

    # Trust level for security wrapping (defaults to UNTRUSTED for fail-secure)
    # Tools that access only local filesystem/git should override to TRUSTED_INTERNAL
    trust_level: ToolTrustLevel = ToolTrustLevel.UNTRUSTED_USER_CONTENT

    # Tool class that this tool supersedes (if any)
    supersedes: ClassVar[Optional[Type["DuoBaseTool"]]] = None

    # Client capabilities required to use this tool (if any).
    # All capabilities in the frozenset must be declared by the client.
    required_capability: ClassVar[frozenset[str]] = frozenset()

    # Semantic version of the tool. Tools with version < 1.0.0 are experimental
    # and not exposed via the ListTools API.
    tool_version: ClassVar[Version] = Version("1.0.0")

    # GitLab licensed feature enum value used for tier access diagnostics (e.g. "SECURITY_DASHBOARD", "EPICS").
    # Must match a value in GitLab's GitlabSubscriptions::LicensedFeatureEnum GraphQL enum.
    # When set, a tier access check is performed if the tool returns an empty or error response.
    tier_check_licensed_feature: ClassVar[Optional[str]] = None

    # Flow Registry flow ids that may use this tool; ``None`` means any flow. Matched against the registry flow id,
    # which only the Flow Registry loader sets, so inline configs never match. Only applied to tools granted by an
    # agent privilege; the registry refuses to import if a default, no-op or capability-dependent tool sets it.
    allowed_flows: ClassVar[Optional[frozenset[str]]] = None

    @property
    def gitlab_client(self) -> GitlabHttpClient:
        client = self.metadata.get("gitlab_client")  # type: ignore
        if not client:
            raise RuntimeError("gitlab_client is not set")
        return client

    @property
    def gitlab_host(self) -> str:
        host = self.metadata.get("gitlab_host")  # type: ignore
        if not host:
            raise RuntimeError("gitlab_host is not set")
        return host

    @property
    def gitlab_relative_url_root(self) -> str:
        """Relative URL root of the instance (e.g. ``/gitlab``), or ``""`` when it is served from the host root."""
        return (self.metadata and self.metadata.get("gitlab_relative_url_root")) or ""

    @property
    def workflow_id(self) -> str:
        return (self.metadata and self.metadata.get("workflow_id")) or ""

    @property
    def can_ask_user(self) -> bool:
        return bool(self.metadata and self.metadata.get("can_ask_user"))

    @property
    def project(self) -> Project:
        return self.metadata and self.metadata.get("project")  # type: ignore

    @override
    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("This tool can only be run asynchronously")

    @override
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_arun" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override _arun. Implement _execute instead."
            )

    def _apply_tool_options(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Apply flow-level tool_options overrides to the given kwargs.

        Tool options take precedence over LLM-provided values for matching
        parameter names. This allows flows to enforce specific parameter
        values (e.g., internal=True) that the LLM cannot override.

        Args:
            kwargs: The keyword arguments to apply overrides to.

        Returns:
            The kwargs dict with overrides applied.
        """
        tool_opts = getattr(self, "_tool_options", {}).get(self.name, {})
        if tool_opts:
            kwargs.update(tool_opts)
        return kwargs

    @override
    @final
    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        """Wrapper that applies truncation and security wrapping to all tool results.

        This method should NOT be overridden by subclasses.

        The redaction-truncation order is intentionally: redact → truncate.

        Rationale: truncation may split a secret/token mid-string, causing some
        pattern-based detectors to no longer match the partial token.  By redacting
        *before* truncation we ensure full secrets are caught before truncation
        can split them.

        A ``str`` result much longer than the truncation limit is the exception. Redacting megabytes on the event
        loop stalls every other session, so ``redact_window`` cuts it first, with margin, and
        ``truncate_redacted_window`` drops that margin again. If truncating the window fails, the call fails. The end
        of the window can hold part of a split secret, so it is not returned untruncated.
        """
        saved_kwargs = dict(kwargs)
        kwargs = self._apply_tool_options(kwargs)
        await self._enforce_tool_call_policies(kwargs)
        await enforce_target_tool_governance(self, kwargs)
        tool_result = await self._execute(*args, **kwargs)

        feature = self._get_required_feature_for_tier_check(saved_kwargs)

        if feature:
            checker = TierAccessChecker(
                tool_name=self.name,
                gitlab_client=self.gitlab_client,
                project=self.project,
                relative_url_root=self.gitlab_relative_url_root,
            )
            await checker.check_tier_access(feature, tool_result, saved_kwargs)

        if isinstance(tool_result, str):
            window = redact_window(tool_result, self.truncation_config)
            if window is not None:
                return truncate_redacted_window(
                    redact_secrets(response=window, tool_name=self.name),
                    tool_name=self.name,
                    truncation_config=self.truncation_config,
                    original_len=len(tool_result),
                )

        # Redaction pass: catch full secrets before truncation splits them
        tool_response = redact_secrets(response=tool_result, tool_name=self.name)

        # Apply truncation (may convert structured types to strings)
        tool_response = truncate_tool_response(
            tool_response=tool_response,
            tool_name=self.name,
            truncation_config=self.truncation_config,
        )

        return tool_response

    def _tool_call_descriptions(self, _kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        return []

    async def tool_call_policy_verdict(
        self, kwargs: dict[str, Any], tool_call_id: str | None = None
    ) -> ToolCallVerdict:
        with running_tool_call(tool_call_id, self.name):
            return await self._tool_call_policy_check().strictest_verdict(
                lambda: self._tool_calls_to_check(self._run_kwargs(kwargs))
            )

    async def _enforce_tool_call_policies(self, kwargs: dict[str, Any]) -> None:
        await self._tool_call_policy_check(
            user_approved=self._user_approved_this_call()
        ).enforce_before_run(self.name, lambda: self._tool_calls_to_check(kwargs))

    def _run_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return self._apply_tool_options(
            dict(cast(dict[str, Any], self._parse_input(kwargs, None)))
        )

    def _tool_calls_to_check(self, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        return self._tool_call_descriptions(kwargs) or [other_tool_call(self.name)]

    def _tool_call_policy_check(
        self, user_approved: bool = False
    ) -> ToolCallPolicyCheck | NoToolCallPolicyCheck:
        if not is_feature_enabled(FeatureFlag.AI_AGENT_TOOL_CALL_POLICIES):
            return NoToolCallPolicyCheck()

        if not self.project:
            return NoToolCallPolicyCheck()

        return ToolCallPolicyCheck(
            gitlab_client=self.gitlab_client,
            project_id=self.project["id"],
            session_id=self.workflow_id,
            can_ask_user=self.can_ask_user,
            tool_call_id=current_tool_call_id.get(),
            user_approved=user_approved,
            accepted_decisions=self._accepted_policy_decisions(),
        )

    def _user_approved_this_call(self) -> bool:
        return (
            current_tool_call_name.get() == self.name
            and get_approval_source(current_tool_call_id.get())
            == ApprovalSource.USER_EXPLICIT
        )

    def _accepted_policy_decisions(self) -> tuple[str, ...]:
        if (
            get_approval_source(current_tool_call_id.get())
            == ApprovalSource.USER_EXPLICIT
        ):
            return ACCEPTED_DECISIONS_AFTER_APPROVAL

        return ACCEPTED_DECISIONS

    @abstractmethod
    async def _execute(self, *args: Any, **kwargs: Any) -> Any:
        """Subclasses MUST implement this method instead of _arun.

        This is where the actual tool logic goes.
        """

    def _get_required_feature_for_tier_check(
        self, _kwargs: dict[str, Any]
    ) -> Optional[str]:
        return self.tier_check_licensed_feature

    @overload
    def _normalize_project_id(self, project_id: None) -> None: ...

    @overload
    def _normalize_project_id(self, project_id: int) -> int: ...

    @overload
    def _normalize_project_id(self, project_id: str) -> str: ...

    def _normalize_project_id(
        self, project_id: Optional[int | str]
    ) -> Optional[int | str]:
        """Return ``project_id`` in the form the REST API expects in ``/projects/:id``.

        Integer IDs are returned unchanged. A full URL goes through ``GitLabUrlParser.parse_project_url``, which checks
        the host against ``gitlab_host`` and drops any ``/-/...`` suffix. Any other string is decoded, stripped of
        whitespace and surrounding slashes, and URL-encoded with ``quote(..., safe="")``, so a value is never sent
        unescaped or encoded twice.

        Raises:
            GitLabUrlParseError: If ``project_id`` is a URL for another host or has no project path.
        """
        if not isinstance(project_id, str):
            return project_id

        parsed = urlparse(project_id.strip())
        if parsed.scheme and parsed.netloc:
            return GitLabUrlParser.parse_project_url(
                parsed.geturl(),
                self.gitlab_host,
                relative_url_root=self.gitlab_relative_url_root,
            )

        return quote(unquote(project_id).strip().strip("/"), safe="")

    def _normalize_group_id(self, group_id: str) -> str:
        """Return ``group_id`` in the form the REST API expects in ``/groups/:id``.

        Works like ``_normalize_project_id``, except that a full URL goes through ``GitLabUrlParser.parse_group_url``,
        which also accepts the ``/groups/...`` form of a group URL.

        Raises:
            GitLabUrlParseError: If ``group_id`` is a URL for another host or has no group path.
        """
        parsed = urlparse(group_id.strip())
        if parsed.scheme and parsed.netloc:
            return GitLabUrlParser.parse_group_url(
                parsed.geturl(),
                self.gitlab_host,
                relative_url_root=self.gitlab_relative_url_root,
            )

        return quote(unquote(group_id).strip().strip("/"), safe="")

    def _validate_project_url(
        self, url: Optional[str], project_id: Optional[int | str]
    ) -> ProjectURLValidationResult:
        """Validate project URL and extract project_id.

        Args:
            url: The GitLab URL to parse
            project_id: The project ID provided by the user

        Returns:
            ProjectURLValidationResult containing:
                - The validated project_id (or None if validation failed)
                - A list of error messages (empty if validation succeeded)
        """
        errors = []
        try:
            project_id = self._normalize_project_id(project_id)
        except GitLabUrlParseError as e:
            return ProjectURLValidationResult(
                None, [f"Failed to parse 'project_id': {e!s}"]
            )

        if not url:
            if not project_id:
                errors.append("'project_id' must be provided when 'url' is not")
            return ProjectURLValidationResult(str(project_id), errors)

        try:
            # Parse URL and validate netloc against gitlab_host
            url_project_id = GitLabUrlParser.parse_project_url(
                url, self.gitlab_host, relative_url_root=self.gitlab_relative_url_root
            )

            # If both URL and project_id are provided, check if they match
            if project_id is not None and str(project_id) != url_project_id:
                errors.append(
                    f"Project ID mismatch: provided '{project_id}' but URL contains '{url_project_id}'"
                )

            # Use the project_id from the URL
            return ProjectURLValidationResult(url_project_id, errors)
        except GitLabUrlParseError as e:
            errors.append(f"Failed to parse URL: {e!s}")
            return ProjectURLValidationResult(str(project_id), errors)

    def _validate_merge_request_url(
        self,
        url: Optional[str],
        project_id: Optional[int | str],
        merge_request_iid: Optional[int],
    ) -> MergeRequestValidationResult:
        """Validate merge request URL and extract project_id and merge_request_iid.

        Args:
            url: The GitLab URL to parse
            project_id: The project ID provided by the user
            merge_request_iid: The merge request IID provided by the user

        Returns:
            MergeRequestValidationResult containing:
                - The validated project_id (or None if validation failed)
                - The validated merge_request_iid (or None if validation failed)
                - A list of error messages (empty if validation succeeded)
        """
        errors = []
        try:
            project_id = self._normalize_project_id(project_id)
        except GitLabUrlParseError as e:
            return MergeRequestValidationResult(
                None, merge_request_iid, [f"Failed to parse 'project_id': {e!s}"]
            )

        if not url:
            if not project_id:
                errors.append("'project_id' must be provided when 'url' is not")
            if not merge_request_iid:
                errors.append("'merge_request_iid' must be provided when 'url' is not")
            return MergeRequestValidationResult(
                None if project_id is None else str(project_id),
                merge_request_iid,
                errors,
            )

        try:
            # Parse URL and validate netloc against gitlab_host
            url_project_id, url_merge_request_iid = (
                GitLabUrlParser.parse_merge_request_url(
                    url,
                    self.gitlab_host,
                    relative_url_root=self.gitlab_relative_url_root,
                )
            )

            # If both URL and IDs are provided, check if they match
            if project_id is not None and str(project_id) != url_project_id:
                errors.append(
                    f"Project ID mismatch: provided '{project_id}' but URL contains '{url_project_id}'"
                )
            if (
                merge_request_iid is not None
                and merge_request_iid != url_merge_request_iid
            ):
                errors.append(
                    f"Merge Request ID mismatch: provided '{merge_request_iid}' but URL contains "
                    f"'{url_merge_request_iid}'"
                )

            # Use the IDs from the URL
            return MergeRequestValidationResult(
                url_project_id, url_merge_request_iid, errors
            )
        except GitLabUrlParseError as e:
            errors.append(f"Failed to parse URL: {e!s}")
            return MergeRequestValidationResult(
                None if project_id is None else str(project_id),
                merge_request_iid,
                errors,
            )

    def _validate_pipeline_url(
        self,
        url: str,
    ) -> PipelineValidationResult:
        """Validate pipeline URL and extract project_id and pipeline_iid.

        Args:
            url: The GitLab URL to parse

        Returns:
            PipelineValidationResult containing:
                - The validated project_id (or None if validation failed)
                - The validated pipeline_iid (or None if validation failed)
                - A list of error messages (empty if validation succeeded)
        """
        errors: List[str] = []

        try:
            # Parse URL and validate netloc against gitlab_host
            url_project_id, url_pipeline_iid = GitLabUrlParser.parse_pipeline_url(
                url, self.gitlab_host, relative_url_root=self.gitlab_relative_url_root
            )

            # Use the IDs from the URL
            return PipelineValidationResult(url_project_id, url_pipeline_iid, errors)
        except GitLabUrlParseError as e:
            errors.append(f"Failed to parse URL: {e!s}")
            return PipelineValidationResult(
                None,
                None,
                errors,
            )

    def format_display_message(
        self, args: Any, _tool_response: Any = None
    ) -> Optional[str]:
        # Handle both dictionary and Pydantic model arguments
        if isinstance(args, dict):
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
        elif isinstance(args, BaseModel):
            # Handle Pydantic model instances
            args_str = ", ".join(f"{k}={v}" for k, v in args.model_dump().items())
        else:
            args_str = str(args)

        return f"Using {self.name}: {args_str}"

    def display_sources(self, _tool_response: Any) -> list[SourceLink]:
        """Web pages the tool card lists as `tool_info.sources`, read from the tool's output."""
        return []

    async def _paginate_get(
        self,
        endpoint: str,
        per_page: int = 100,
        max_pages: int = 100,
        extra_params: Optional[dict[str, Any]] = None,
        stop_when: Optional[Callable[[list[Any]], bool]] = None,
    ) -> list[Any]:
        """Fetch pages from a paginated GitLab REST endpoint, optionally stopping early.

        Iterates through pages using the `X-Next-Page` response header until
        no further pages are available, `max_pages` is reached, or `stop_when`
        returns True for a page.  The safety cap on `max_pages` guards against
        infinite loops caused by a misbehaving server that keeps returning a
        next-page header.  Without `stop_when`, every page is read.

        Args:
            endpoint: The API path to GET (e.g. `/api/v4/projects/1/issues/2/notes`).
            per_page: Number of items to request per page (default 100, GitLab max).
            max_pages: Maximum number of pages to fetch before stopping (default 100).
            extra_params: Additional query parameters merged into every request.
            stop_when: Optional predicate called once with each page's items after they are collected,
                one call per request. When it returns True, pagination stops and the items read so far
                are returned. Defaults to None (read every page).

        Returns:
            A flat list of all items collected across the pages read.

        Raises:
            ToolException: If any page request returns a non-success HTTP status,
                the response body cannot be parsed as JSON, or the parsed response
                is not a list.
        """
        items: list[Any] = []
        next_page = "1"
        page_count = 0

        while next_page and page_count < max_pages:
            page_count += 1
            params: dict[str, Any] = {"page": next_page, "per_page": per_page}
            if extra_params:
                params.update(extra_params)

            response = await self.gitlab_client.aget(
                path=endpoint,
                params=params,
                parse_json=False,
            )

            if not response.is_success():
                log.error(
                    "Paginated GET request failed",
                    endpoint=endpoint,
                    status_code=response.status_code,
                    page=next_page,
                )
                body_snippet = ""
                if response.body:
                    body_str = (
                        response.body
                        if isinstance(response.body, str)
                        else str(response.body)
                    )
                    body_snippet = (
                        body_str[:200] + "..." if len(body_str) > 200 else body_str
                    )
                raise ToolException(
                    f"Failed to fetch {endpoint}: HTTP {response.status_code}"
                    + (f", response={body_snippet}" if body_snippet else "")
                )

            try:
                page_items = json.loads(response.body) if response.body else []
            except json.JSONDecodeError as e:
                body_snippet = (
                    response.body[:200] + "..."
                    if len(response.body) > 200
                    else response.body
                )
                raise ToolException(
                    f"Failed to parse JSON from {endpoint}: HTTP {response.status_code}. "
                    f"Response: {body_snippet}"
                ) from e

            if not isinstance(page_items, list):
                raise ToolException(
                    f"Unexpected response format from {endpoint}: expected list, got {type(page_items).__name__}"
                )
            items.extend(page_items)

            if stop_when is not None and stop_when(page_items):
                return items

            next_page = response.headers.get("X-Next-Page", "")

        return items

    async def _get_discussion_id_from_note_rest(
        self,
        project_id: str,
        resource_type: str,
        resource_iid: int,
        note_id: int,
    ) -> dict:
        """Resolve the REST discussion ID containing the given note_id.

        Args:
            project_id: The project ID
            resource_type: The type of resource ("issues" or "merge_requests")
            resource_iid: The IID of the resource (issue_iid or merge_request_iid)
            note_id: The ID of the note to find

        Returns:
            A dict with discussionId key if found

        Raises:
            ToolException: If the API call fails, the note is not found, or an error occurs
        """
        endpoint = (
            f"/api/v4/projects/{project_id}/{resource_type}/{resource_iid}/discussions"
        )
        try:
            early_stop = is_feature_enabled(
                FeatureFlag.DAP_DISCUSSION_LOOKUP_EARLY_STOP
            )
            pages_read = 0

            def stop_when(page: list[Any]) -> bool:
                # Called once per request, so it also counts the pages read.
                nonlocal pages_read
                pages_read += 1
                return early_stop and any(
                    note.get("id") == note_id
                    for discussion in page
                    for note in discussion.get("notes", [])
                )

            discussions = await self._paginate_get(endpoint, stop_when=stop_when)

            discussion_id = None
            for discussion in discussions:
                for note in discussion.get("notes", []):
                    if note.get("id") == note_id:
                        discussion_id = discussion["id"]
                        break
                if discussion_id is not None:
                    break

            log.info(
                "Discussion lookup by note_id",
                pages_read=pages_read,
                found=discussion_id is not None,
                early_stop=early_stop,
                resource_type=resource_type,
                note_id=note_id,
            )

            if discussion_id is not None:
                return {"discussionId": discussion_id}

            resource_name = (
                "merge request" if resource_type == "merge_requests" else "issue"
            )
            raise ToolException(f"Note {note_id} not found in this {resource_name}.")

        except ToolException:
            raise
        except Exception as e:
            raise ToolException(str(e)) from e

    @staticmethod
    def _process_http_response(
        identifier: str,
        response: Any,
        logger: Optional[structlog.stdlib.BoundLogger] = None,
    ) -> Any:
        """Process HTTP response, logging errors and raising on failure.

        Args:
            identifier: Description of the operation (e.g., "get_user", "/api/v4/projects/1/issues")
            response: The HTTP response to handle
            logger: Optional logger instance. If not provided, uses structlog default

        Returns:
            response.body on success, or response itself if not a GitLabHttpResponse

        Raises:
            ToolException: If response is not successful (non-2xx status code)
        """
        if not isinstance(response, GitLabHttpResponse):
            return response

        if not response.is_success():
            if logger:
                log_failed_request(
                    logger,
                    f"{identifier} request failed",
                    response.status_code,
                    response_body=str(response.body)[:300],
                )

            raise ToolException(
                f"Request failed ({identifier}): HTTP {response.status_code}: {str(response.body)[:300]}"
            )

        return response.body
