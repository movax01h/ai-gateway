import base64
import json
from datetime import datetime, timezone
from typing import Any, List, NamedTuple, Optional, Type, cast
from urllib.parse import quote

import structlog
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, ValidationError

from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError, GitLabUrlParser
from duo_workflow_service.policies.diff_exclusion_policy import DiffExclusionPolicy
from duo_workflow_service.policies.tool_call_policy import file_tool_call
from duo_workflow_service.security.secret_redaction import REDACTED_PLACEHOLDER
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.gitlab_resource_input import ProjectResourceInput
from duo_workflow_service.tools.utils import added_redactions, adds_redactions

logger = structlog.stdlib.get_logger(__name__)

# editorconfig-checker-disable
PROJECT_IDENTIFICATION_DESCRIPTION = """To identify the project you must provide either:
- project_id parameter, or
- A GitLab SaaS URL like:
  - https://gitlab.com/namespace/project
  - https://gitlab.com/namespace/project/-/commits
  - https://gitlab.com/group/subgroup/project
  - https://gitlab.com/group/subgroup/project/-/commits
- A self-managed GitLab URL like:
  - https://gitlab.example.com/namespace/project
  - https://gitlab.example.com/namespace/project/-/commits
  - https://gitlab.example.com/group/subgroup/project
  - https://gitlab.example.com/group/subgroup/project/-/commits
"""

COMMIT_IDENTIFICATION_DESCRIPTION = """To identify a commit you must provide either:
- project_id and commit_sha, or
- A GitLab SaaS URL like:
  - https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6
  - https://gitlab.com/group/subgroup/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6
- A self-managed GitLab URL like:
  - https://gitlab.example.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6
  - https://gitlab.example.com/group/subgroup/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6
"""
# editorconfig-checker-enable


class CommitResourceInput(ProjectResourceInput):
    commit_sha: Optional[str] = Field(
        default=None,
        description="The SHA hash of the commit. Required if URL is not provided.",
    )


class CommitURLValidationResult(NamedTuple):
    project_id: Optional[str]
    commit_sha: Optional[str]
    errors: List[str]


class CommitBaseTool(DuoBaseTool):
    def _validate_commit_url(
        self, url: Optional[str], project_id: Optional[Any], commit_sha: Optional[str]
    ) -> CommitURLValidationResult:
        """Validate commit URL and extract project_id and commit_sha.

        Args:
            url: The GitLab URL to parse
            project_id: The project ID provided by the user
            commit_sha: The commit SHA provided by the user

        Returns:
            CommitURLValidationResult containing:
                - The validated project_id (or None if validation failed)
                - The validated commit_sha (or None if validation failed)
                - A list of error messages (empty if validation succeeded)
        """
        errors = []
        try:
            project_id = self._normalize_project_id(project_id)
        except GitLabUrlParseError as e:
            return CommitURLValidationResult(
                None, commit_sha, [f"Failed to parse 'project_id': {e!s}"]
            )

        if not url:
            if not project_id:
                errors.append("'project_id' must be provided when 'url' is absent")
            if not commit_sha:
                errors.append("'commit_sha' must be provided when 'url' is absent")
            return CommitURLValidationResult(
                str(project_id) if project_id is not None else None, commit_sha, errors
            )

        try:
            # Parse URL and validate netloc against gitlab_host
            url_project_id, url_commit_sha = GitLabUrlParser.parse_commit_url(
                url, self.gitlab_host, relative_url_root=self.gitlab_relative_url_root
            )

            # If both URL and IDs are provided, check if they match
            if project_id is not None and str(project_id) != url_project_id:
                errors.append(
                    f"Project ID mismatch: provided '{project_id}' but URL contains '{url_project_id}'"
                )
            if commit_sha is not None and commit_sha != url_commit_sha:
                errors.append(
                    f"Commit SHA mismatch: provided '{commit_sha}' but URL contains '{url_commit_sha}'"
                )

            return CommitURLValidationResult(url_project_id, url_commit_sha, errors)
        except GitLabUrlParseError as e:
            errors.append(f"Failed to parse URL: {e!s}")
            return CommitURLValidationResult(
                str(project_id) if project_id is not None else None, commit_sha, errors
            )

    async def _get_default_branch(self, project_id: str) -> Optional[str]:
        """Fetch default branch name for a project."""
        response = await self.gitlab_client.aget(f"/api/v4/projects/{project_id}")

        body = self._process_http_response("get default branch", response, logger)

        return body.get("default_branch")

    async def _get_file_content(self, project_id: str, ref: str, file_path: str) -> str:
        """Fetch file content from GitLab and decode it."""
        encoded_file_path = quote(file_path, safe="")
        response = await self.gitlab_client.aget(
            f"/api/v4/projects/{project_id}/repository/files/{encoded_file_path}",
            params={"ref": ref},
        )

        body = self._process_http_response("get file content", response, logger)

        return base64.b64decode(body["content"]).decode("utf-8")

    async def _prepare_actions_data(
        self,
        project_id: str,
        actions: List["CreateCommitAction"],
        ref_to_fetch: str,
    ) -> List[dict[str, Any]]:
        """Prepare list of action dicts for the commit API request."""
        actions_data: list[dict[str, Any]] = []

        for action in actions:
            if action.action not in {"create", "update", "delete", "move"}:
                continue

            if (
                action.action == "update"
                and not action.content
                and action.old_str is not None
                and action.new_str is not None
            ):
                old_str = action.old_str
                new_str = action.new_str

                current_content = await self._get_file_content(
                    project_id, ref_to_fetch, action.file_path
                )

                if old_str not in current_content:
                    raise ToolException(f"old_str not found in {action.file_path}")

                new_content = current_content.replace(old_str, new_str, 1)
                action_dict = action.model_dump(exclude_none=True)
                action_dict["content"] = new_content
            else:
                action_dict = action.model_dump(exclude_none=True)

            action_dict.pop("old_str", None)
            action_dict.pop("new_str", None)
            actions_data.append(action_dict)

        return actions_data

    async def _merge_duplicate_update_actions(
        self,
        project_id: str,
        actions: List["CreateCommitAction"],
        ref_to_fetch: str,
    ) -> List["CreateCommitAction"]:
        """Merge multiple update actions targeting the same file into a single update."""

        updates_by_file: dict[str, List[CreateCommitAction]] = {}
        other_actions: List[CreateCommitAction] = []

        for action in actions:
            if action.action == "update":
                updates_by_file.setdefault(action.file_path, []).append(action)
            else:
                other_actions.append(action)

        merged_actions: List[CreateCommitAction] = []

        for file_path, updates in updates_by_file.items():
            if len(updates) == 1:
                merged_actions.append(updates[0])
                continue

            current_content = await self._get_file_content(
                project_id, ref_to_fetch, file_path
            )

            for update in updates:
                if update.content is not None:
                    current_content = update.content
                elif update.old_str is not None and update.new_str is not None:
                    if update.old_str not in current_content:
                        raise ToolException(
                            f"old_str not found during merge for {file_path}"
                        )
                    current_content = current_content.replace(
                        update.old_str, update.new_str, 1
                    )
                else:
                    raise ToolException(
                        f"Invalid update action for {file_path}: must have content or (old_str/new_str)"
                    )

            merged_actions.append(
                CreateCommitAction(
                    action="update",
                    file_path=file_path,
                    content=current_content,
                )
            )

        return other_actions + merged_actions


class ListCommitsInput(ProjectResourceInput):
    all: Optional[bool] = Field(
        default=False,
        description="When set to true the ref_name parameter is ignored. Default is false.",
    )
    author: Optional[str] = Field(
        default=None,
        description="Search commits by commit author.",
    )
    first_parent: Optional[bool] = Field(
        default=False,
        description="Follow only the first parent commit upon seeing a merge commit. Default is false.",
    )
    order: Optional[str] = Field(
        default=None,
        description="List commits in order. Possible values: default, topo. Default value: default "
        "(chronological order).",
    )
    path: Optional[str] = Field(
        default=None,
        description="The file path to filter commits by.",
    )
    ref_name: Optional[str] = Field(
        default=None,
        description="The name of a repository branch or tag to list commits from. Default is the default branch.",
    )
    since: Optional[str] = Field(
        default=None,
        description="Only commits after or on this date are returned."
        "Use ISO 8601 format when specifying the date (YYYY-MM-DDTHH:MM:SSZ).",
    )
    trailers: Optional[bool] = Field(
        default=False,
        description="Parse and include Git trailers for every commit. Default is false.",
    )
    until: Optional[str] = Field(
        default=None,
        description="Only commits before or on this date are returned."
        "Use ISO 8601 format when specifying the date (YYYY-MM-DDTHH:MM:SSZ).",
    )
    with_stats: Optional[bool] = Field(
        default=False,
        description="Include commit stats. Default is false.",
    )
    page: Optional[int] = Field(
        default=1,
        description="Page number. Default is 1.",
    )


class ListCommits(CommitBaseTool):
    name: str = "list_commits"

    # editorconfig-checker-disable
    description: str = f"""List commits in a GitLab project repository.
    By default, only returns the first 20 commits - use page parameter to get complete results.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    For example:
    - Given project_id 13, the tool call would be:
        list_commits(project_id=13)
    - Given the URL https://gitlab.com/namespace/project, the tool call would be:
        list_commits(url="https://gitlab.com/namespace/project")
    """
    # editorconfig-checker-enable
    args_schema: Type[BaseModel] = ListCommitsInput

    async def _execute(self, **kwargs: Any) -> str:
        url = kwargs.pop("url", None)
        project_id = kwargs.pop("project_id", None)

        project_id, errors = self._validate_project_url(url, project_id)

        if errors:
            raise ToolException("; ".join(errors))

        params = {k: v for k, v in kwargs.items() if v is not None}

        response = await self.gitlab_client.aget(
            path=f"/api/v4/projects/{project_id}/repository/commits",
            params=params,
            parse_json=False,
        )

        body = self._process_http_response("list commits", response, logger)

        return json.dumps({"commits": body})

    def format_display_message(
        self, args: ListCommitsInput, _tool_response: Any = None
    ) -> str:
        if args.url:
            return f"List commits in {args.url}"
        return f"List commits in project {args.project_id}"


class GetCommitInput(CommitResourceInput):
    stats: Optional[bool] = Field(
        default=None,
        description="Include commit stats (additions, deletions, total). Default is true.",
    )


class GetCommit(CommitBaseTool):
    name: str = "get_commit"
    description: str = f"""Get a single commit from a GitLab project repository.

{COMMIT_IDENTIFICATION_DESCRIPTION}

For example:
- Given project_id 13 and commit_sha "6104942438c14ec7bd21c6cd5bd995272b3faff6", the tool call would be:
    get_commit(project_id=13, commit_sha="6104942438c14ec7bd21c6cd5bd995272b3faff6")
- Given the URL https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6, the tool call would be:
    get_commit(url="https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6")
"""
    args_schema: Type[BaseModel] = GetCommitInput

    async def _execute(self, **kwargs: Any) -> str:
        url = kwargs.get("url")
        project_id = kwargs.get("project_id")
        commit_sha = kwargs.get("commit_sha")
        stats = kwargs.get("stats")

        validation_result = self._validate_commit_url(url, project_id, commit_sha)

        if validation_result.errors:
            raise ToolException("; ".join(validation_result.errors))

        params = {}
        if stats is not None:
            params["stats"] = str(stats).lower()

        response = await self.gitlab_client.aget(
            path=f"/api/v4/projects/{validation_result.project_id}/repository/commits/{validation_result.commit_sha}",
            params=params,
            parse_json=False,
        )

        body = self._process_http_response("get commit", response, logger)

        return json.dumps({"commit": body})

    def format_display_message(
        self, args: GetCommitInput, _tool_response: Any = None
    ) -> str:
        if args.url:
            return f"Read commit {args.url}"
        return f"Read commit {args.commit_sha} in project {args.project_id}"


class GetCommitDiff(CommitBaseTool):
    name: str = "get_commit_diff"
    description: str = f"""Get the diff of a specific commit in a GitLab project.

    {COMMIT_IDENTIFICATION_DESCRIPTION}

    For example:
    - Given project_id 13 and commit_sha "6104942438c14ec7bd21c6cd5bd995272b3faff6", the tool call would be:
        get_commit_diff(project_id=13, commit_sha="6104942438c14ec7bd21c6cd5bd995272b3faff6")
    - Given the URL https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6, the tool call would be:
        get_commit_diff(url="https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6")
    """
    args_schema: Type[BaseModel] = CommitResourceInput

    async def _execute(self, **kwargs: Any) -> str:
        url = kwargs.get("url")
        project_id = kwargs.get("project_id")
        commit_sha = kwargs.get("commit_sha")

        project_id, commit_sha, errors = self._validate_commit_url(
            url, project_id, commit_sha
        )

        if errors:
            raise ToolException("; ".join(errors))

        response = await self.gitlab_client.aget(
            path=f"/api/v4/projects/{project_id}/repository/commits/{commit_sha}/diff",
            parse_json=False,
        )

        body = self._process_http_response("get commit diff", response, logger)

        # Parse the response and apply diff exclusion policy
        diff_data = json.loads(body)
        diff_policy = DiffExclusionPolicy(self.project)
        filtered_diff, excluded_files = diff_policy.filter_allowed_diffs(diff_data)

        result: dict[str, Any] = {"diff": filtered_diff}

        if len(excluded_files) > 0:
            result["excluded_files"] = excluded_files
            result["excluded_reason"] = (
                DiffExclusionPolicy.format_llm_exclusion_message(excluded_files)
            )

        return json.dumps(result)

    def format_display_message(
        self, args: CommitResourceInput, tool_response: Any = None
    ) -> str:
        excluded_files_msg = ""
        if tool_response:
            excluded_files = json.loads(tool_response.content).get("excluded_files")
            excluded_files_msg = DiffExclusionPolicy.format_user_exclusion_message(
                excluded_files
            )

        if args.url:
            return f"Get diff for commit {args.url}{excluded_files_msg}"
        return f"Get diff for commit {args.commit_sha} in project {args.project_id}{excluded_files_msg}"


class GetCommitComments(CommitBaseTool):
    name: str = "get_commit_comments"
    description: str = f"""Get the comments on a specific commit in a GitLab project.

    {COMMIT_IDENTIFICATION_DESCRIPTION}

    For example:
    - Given project_id 13 and commit_sha "6104942438c14ec7bd21c6cd5bd995272b3faff6", the tool call would be:
        get_commit_comments(project_id=13, commit_sha="6104942438c14ec7bd21c6cd5bd995272b3faff6")
    - Given the URL https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6, the tool call would be:
        get_commit_comments(url="https://gitlab.com/namespace/project/-/commit/6104942438c14ec7bd21c6cd5bd995272b3faff6")
    """
    args_schema: Type[BaseModel] = CommitResourceInput

    async def _execute(self, **kwargs: Any) -> str:
        url = kwargs.get("url")
        project_id = kwargs.get("project_id")
        commit_sha = kwargs.get("commit_sha")

        project_id, commit_sha, errors = self._validate_commit_url(
            url, project_id, commit_sha
        )

        if errors:
            raise ToolException("; ".join(errors))

        response = await self.gitlab_client.aget(
            path=f"/api/v4/projects/{project_id}/repository/commits/{commit_sha}/comments",
            parse_json=False,
        )

        body = self._process_http_response("get commit comments", response, logger)

        return json.dumps({"comments": body})

    def format_display_message(
        self, args: CommitResourceInput, _tool_response: Any = None
    ) -> str:
        if args.url:
            return f"Get comments for commit {args.url}"
        return f"Get comments for commit {args.commit_sha} in project {args.project_id}"


class CreateCommitAction(BaseModel):
    """Model representing a single action to be performed in a commit.

    For 'update' actions:
        - You can provide either 'content' (full file content),
        OR ('old_str' and 'new_str') for a partial update (recommended for large files).
    """

    action: str = Field(
        description="The action to perform: 'create', 'delete', 'move', or 'update'."
    )
    file_path: str = Field(
        description="Full path to the file. For example: 'lib/class.rb'."
    )
    previous_path: Optional[str] = Field(
        default=None,
        description="Original full path to the file being moved. Only considered for 'move' action.",
    )
    content: Optional[str] = Field(
        default=None,
        description="File content, required for 'create' and 'update' actions. For 'update', you can also omit "
        "'content' and supply 'old_str' and 'new_str' for a partial edit (recommended for large files). "
        "For 'move' actions without content, existing file content is preserved.",
    )
    old_str: Optional[str] = Field(
        default=None,
        description="(Alternative to content) The exact block of text to replace in the file. "
        "Please provide at least one line above and below the target code or heading, "
        "to make the match unique across the file.",
    )
    new_str: Optional[str] = Field(
        default=None,
        description="(Alternative to content) The replacement block for the matched section. "
        "Include the same lines above and below unchanged; only change the target line(s) in the middle.",
    )
    encoding: Optional[str] = Field(
        default=None, description="'text' or 'base64'. Default is 'text'."
    )
    last_commit_id: Optional[str] = Field(
        default=None,
        description="Last known file commit ID. Only considered in 'update', 'move', and 'delete' actions.",
    )


_COMMIT_FILE_OPERATIONS = {"create": "write", "update": "edit", "delete": "delete"}


def _commit_file_operations(action: Any) -> list[tuple[str, str]]:
    try:
        action = CreateCommitAction.model_validate(action)
    except ValidationError:
        return []

    if action.action == "move" and action.previous_path:
        return [("delete", action.previous_path), ("write", action.file_path)]

    operation = _COMMIT_FILE_OPERATIONS.get(action.action)

    return [(operation, action.file_path)] if operation else []


class CreateCommitInput(ProjectResourceInput):
    """Input model for creating a commit in a GitLab repository."""

    branch: Optional[str] = Field(
        default=None,
        description=(
            "Name of the branch to commit into. "
            "If not provided, the tool automatically creates a new branch based on "
            "`start_branch`, `start_sha`, or the project’s default branch. "
            "Optionally, you can also specify `start_project`."
        ),
    )
    commit_message: str = Field(description="Commit message.")
    actions: List[CreateCommitAction] = Field(
        description="JSON array of file actions. Each action requires 'action' and 'file_path'. "
        "For 'create' and 'update' actions, you must provide either 'content' (full file) "
        "or ('old_str' and 'new_str') for a partial update."
    )
    start_branch: Optional[str] = Field(
        default=None, description="Name of the branch to start the new branch from."
    )
    start_sha: Optional[str] = Field(
        default=None, description="SHA of the commit to start the new branch from."
    )
    start_project: Optional[str] = Field(
        default=None,
        description="The ID or URL-encoded path of the project to start the new branch from.",
    )
    author_email: Optional[str] = Field(
        default=None, description="Author's email address."
    )
    author_name: Optional[str] = Field(default=None, description="Author's name.")


class CreateCommit(CommitBaseTool):
    """Tool to create a commit with multiple file actions in a GitLab repository."""

    trust_level: ToolTrustLevel = ToolTrustLevel.TRUSTED_INTERNAL

    name: str = "create_commit"

    # editorconfig-checker-disable
    description: str = """Create a commit with multiple file actions in a GitLab repository.

    To identify the project you must provide either:
    - project_id parameter, or
    - A GitLab SaaS URL like:
      - https://gitlab.com/namespace/project
      - https://gitlab.com/namespace/project/-/commits
      - https://gitlab.com/group/subgroup/project
      - https://gitlab.com/group/subgroup/project/-/commits
    - A self-managed GitLab URL like:
      - https://gitlab.example.com/namespace/project
      - https://gitlab.example.com/namespace/project/-/commits
      - https://gitlab.example.com/group/subgroup/project
      - https://gitlab.example.com/group/subgroup/project/-/commits

    Actions can include creating, updating, deleting, moving, or changing file permissions.
    Each action requires at minimum an 'action' type and 'file_path'.

    For example:
    - Creating a new file requires 'action': 'create', 'file_path', and 'content'
    - Updating a file requires 'action': 'update', 'file_path', and 'content'
    - Deleting a file requires 'action': 'delete' and 'file_path'
    - Moving a file requires 'action': 'move', 'file_path', and 'previous_path'

    Partial edit (recommended for large files):
    You can update a file by providing only the partial block to replace using `old_str`
    (with at least one line above and below the target for uniqueness) and `new_str`
    (same block, but with your intended change). This will perform a precise in-place edit on the backend.

    Example:
    - Updating a heading in a markdown file:
        - 'action': 'update'
        - 'file_path': 'README.md'
        - 'old_str': "# Getting started\n\nTo make it easy for you to get started with GitLab..."
        - 'new_str': "# Start\n\nTo make it easy for you to get started with GitLab..."

    After successfully creating a commit, you must automatically create a new merge request
    from the resulting branch, without asking for confirmation, unless explicitly instructed not to.
    """
    # editorconfig-checker-enable

    args_schema: Type[BaseModel] = CreateCommitInput

    def _tool_call_descriptions(self, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            file_tool_call(self.name, operation, path)
            for action in kwargs.get("actions") or []
            for operation, path in _commit_file_operations(action)
        ]

    async def _execute(
        self,
        commit_message: str,
        actions: List[CreateCommitAction],
        branch: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        url = kwargs.pop("url", None)
        project_id = kwargs.pop("project_id", None)

        project_id, errors = self._validate_project_url(url, project_id)
        project_id = cast(str, project_id)

        if errors:
            raise ToolException("; ".join(errors))

        auto_branch = None
        start_branch = kwargs.get("start_branch")
        start_sha = kwargs.get("start_sha")

        branch_exists = False
        if not branch:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            auto_branch = f"duo-edit-{timestamp}"
            branch = auto_branch
        else:
            encoded_branch = quote(branch, safe="")
            branch_response = await self.gitlab_client.aget(
                f"/api/v4/projects/{project_id}/repository/branches/{encoded_branch}",
            )
            branch_exists = branch_response.is_success()

        default_branch = None
        if not branch_exists and not (start_branch or start_sha):
            default_branch = await self._get_default_branch(project_id) or "main"

        base_ref = start_branch or start_sha or default_branch or "main"
        ref_to_fetch = branch if branch_exists else base_ref

        for action in actions:
            old_str, new_str, content = (
                action.old_str or "",
                action.new_str or "",
                action.content or "",
            )
            if adds_redactions(new_str, old_str) or adds_redactions(content, ""):
                new_path = action.action in {"create", "move"}
                logger.warning(
                    "write_refused_added_redaction",
                    added=added_redactions(new_str, old_str)
                    + added_redactions(content, ""),
                    new_path=new_path,
                    tool=self.name,
                )
                advice = (
                    "To move a file, use a move action without content. "
                    f"A file that holds {REDACTED_PLACEHOLDER} cannot be copied "
                    "with create_commit."
                    if new_path
                    else f"Update only lines that hold no {REDACTED_PLACEHOLDER}, "
                    "with a short old_str and new_str."
                )
                raise ToolException(
                    f"Refused: {action.action} of {action.file_path} adds "
                    f"{REDACTED_PLACEHOLDER}, which marks a value you cannot see, "
                    f"and writing it would replace the real value. {advice}"
                )

        actions = await self._merge_duplicate_update_actions(
            project_id=project_id,
            actions=actions,
            ref_to_fetch=ref_to_fetch,
        )

        actions_data = await self._prepare_actions_data(
            project_id=project_id,
            actions=actions,
            ref_to_fetch=ref_to_fetch,
        )

        # Prepare request parameters
        commit_branch = auto_branch or branch
        params = {
            "branch": commit_branch,
            "commit_message": commit_message,
            "actions": actions_data,
        }

        if not branch_exists:
            if start_branch:
                params["start_branch"] = start_branch
            elif start_sha:
                params["start_sha"] = start_sha
            elif default_branch:
                params["start_branch"] = default_branch

        for param in ["start_project", "author_email", "author_name"]:
            if kwargs.get(param) is not None:
                params[param] = kwargs[param]

        response = await self.gitlab_client.apost(
            path=f"/api/v4/projects/{project_id}/repository/commits",
            body=json.dumps(params),
        )

        self._process_http_response(
            identifier=f"/api/v4/projects/{project_id}/repository/commits",
            response=response,
        )

        return json.dumps({"status": "success", "branch": commit_branch})

    def format_display_message(
        self, args: CreateCommitInput, _tool_response: Any = None
    ) -> str:
        """Format a user-friendly message describing the action being performed."""
        action_types = [action.action for action in args.actions]
        file_count = len(args.actions)
        branch_info = args.branch or "new auto-created branch"
        return (
            f"Create commit in project {args.project_id or args.url} on {branch_info} "
            f"with {file_count} file {self._pluralize('action', file_count)} ({', '.join(action_types)})"
        )

    def _pluralize(self, word: str, count: int) -> str:
        """Helper method to pluralize words based on count."""
        return f"{word}s" if count != 1 else word
