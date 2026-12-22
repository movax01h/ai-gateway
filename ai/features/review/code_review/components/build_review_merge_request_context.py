import base64
import html
import json
import re
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
)
from urllib.parse import quote, unquote

import structlog
from langchain_core.tools import InjectedToolArg, ToolException
from pydantic import BaseModel, Field

from ai.features.review.code_review.components.custom_instructions import (
    INSTRUCTIONS_FILE_PATH,
    filter_matching_instructions,
    format_instructions,
    parse_instructions,
)
from ai.features.review.code_review.components.diff_format import (
    format_file_diffs,
    format_renamed_files,
    walk_diff_lines,
)
from ai.features.review.code_review.components.local_review import (
    LocalReviewContextBuilder,
)
from ai.features.review.code_review.components.local_review.render import escape_text
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.policies.diff_exclusion_policy import DiffExclusionPolicy
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.gitlab_resource_input import ProjectResourceInput
from duo_workflow_service.tools.tool_output_manager import TruncationConfig
from duo_workflow_service.tools.version_compatibility import (
    supports_group_level_custom_instructions,
)

logger = structlog.stdlib.get_logger(__name__)

# States for the <review_scope> block. Only DELTA narrows the review's focus, so an
# empty set of marked lines is never read as "nothing to review".
SCOPE_DELTA = "delta"
SCOPE_NO_NEW_LINES = "no_new_lines"
SCOPE_TRUNCATED = "truncated"
SCOPE_FAILED = "failed"

# The guidance travels with the diff, in the user message, because the system prompt
# that explains these states is a long way from the lines they apply to.
SCOPE_DELTA_GUIDANCE = (
    'Lines added since the previous review carry since_last_review="true". '
    "Review those first and in depth."
)
# Without diffs in the context there is nothing to mark, so the new lines are listed instead.
SCOPE_DELTA_LISTED_GUIDANCE = (
    "Lines added since the previous review are listed in <lines_since_last_review>. "
    "Review those first and in depth."
)
# Every other state means the markers are unusable. The state attribute already names
# the reason, and none of them change what the model should do about it.
FULL_REVIEW_GUIDANCE = "No lines are marked. Review the whole diff at full priority."

# Several flows expose this tool in an agent toolset, so baseline_sha can arrive from a
# model rather than from Rails. Anything not shaped like a commit SHA is dropped before
# it can cost a request and render a <review_scope> block into a prompt that never
# describes one. SHA-256 repositories push the upper bound to 64.
SHA_PATTERN = re.compile(r"\A[0-9a-fA-F]{7,64}\Z")

# Original file content is context for the reviewer, not the change itself, so it gets
# whatever the output budget leaves after everything else. These bound the work done to
# fetch it, not only what truncation later keeps.
_MAX_ORIGINAL_FILE_LINES = 10_000
_MAX_ORIGINAL_FILE_BYTES = 256 * 1024
# Bytes bound nothing when files are empty or their requests fail, and every file is a
# round trip to Rails, one after another.
_MAX_ORIGINAL_FILE_REQUESTS = 300
# A file over a per-file limit, or one that is not text, is only found out once it is
# downloaded. Those bytes get an allowance of their own, sized for a few files at the
# transport limit, so that one large file early in the diff doesn't use up the budget of
# the files after it.
_MAX_DISCARDED_ORIGINAL_BYTES = 4 * 1024 * 1024
# Covers the fixed text of the <original_files> block: its tags and its two intros.
_ORIGINAL_FILES_HEADROOM_BYTES = 1024


class BuildReviewMergeRequestContextInput(ProjectResourceInput):
    """Input schema for building merge request review context."""

    # Nullable rather than defaulted: a flow input can only be required or resolve to None,
    # so a config wiring this in cannot express "absent means merge_request" on its own.
    surface: Annotated[
        Optional[Literal["merge_request", "checkout"]], InjectedToolArg
    ] = Field(
        default=None,
        description=(
            "Where the change under review lives. 'checkout' reads it from the local git "
            "checkout the executor is running in; 'merge_request', or no value at all, reads "
            "it from the API. Named for the context source rather than the client, so it "
            "stays valid when a review is delegated from a web session onto a remote executor."
        ),
    )
    # Injected like `surface`: with that field hidden no model can reach the checkout surface,
    # so these two would only widen the schema of the flows that expose this tool to a model.
    mode: Annotated[Optional[Literal["branch", "working_tree"]], InjectedToolArg] = (
        Field(
            default=None,
            description=(
                "Checkout surface only. 'working_tree' (the default) reviews everything the branch "
                "has changed, committed or not; 'branch' restricts it to committed changes, i.e. "
                "exactly what a merge request would contain."
            ),
        )
    )
    base_ref: Annotated[Optional[str], InjectedToolArg] = Field(
        default=None,
        description=(
            "Checkout surface only. Ref to diff against; defaults to the project's default "
            "branch, preferring the remote-tracking copy."
        ),
    )
    # Injected: a guess at the author's intent would reach the reviewer as their own words.
    intent: Annotated[Optional[str], InjectedToolArg] = Field(
        default=None,
        description=(
            "Checkout surface only. What the change is meant to accomplish, in the author's "
            "words, standing in for the merge request title and description."
        ),
    )
    merge_request_iid: Optional[int] = Field(
        default=None,
        description="The internal ID of the project merge request. Required if URL is not provided.",
    )
    only_diffs: bool = Field(
        default=False,
        description="If True, only include diffs without fetching original file contents. Useful for initial scanning.",
    )
    omit_diffs: Annotated[bool, InjectedToolArg] = Field(
        default=False,
        description="If True, leave the diffs out of the context: the reviewer fetches them per file.",
    )
    lightweight: bool = Field(
        default=False,
        description=(
            "If True, return only changed file paths and custom instructions "
            "(no diff content). Useful for context analysis."
        ),
    )
    include_diff_links: bool = Field(
        default=False,
        description=(
            "If True, include clickable diff link URLs for each changed file. "
            "Useful for producing review summaries with file references."
        ),
    )
    # Injected, so the field stays out of the schema the model is shown while the
    # flow config can still set it. security_review and fix_pipeline expose this tool
    # in an agent toolset, and a baseline means nothing to either: it would only give
    # the model a SHA to invent and a <review_scope> block to earn for a prompt that
    # never describes one. Those flows keep the schema they had before this field
    # existed. See _resolve_review_scope for the guard on the value itself.
    baseline_sha: Annotated[Optional[str], InjectedToolArg] = Field(
        default=None,
        description=(
            "Head commit SHA at the previous review. Lines added since that commit "
            'are marked since_last_review="true". Ignored in lightweight mode.'
        ),
    )
    include_instruction_format_hint: Annotated[bool, InjectedToolArg] = Field(
        default=True,
        description=(
            "If True, the custom-instructions section tells the model to prefix "
            "comments with an 'According to custom instructions...' attribution. "
            "Set False for flows that render the attribution themselves from "
            "structured findings, so the model is not instructed to write it too."
        ),
    )
    include_changed_files_list: Annotated[bool, InjectedToolArg] = Field(
        default=False,
        description=(
            "If True, add a <changed_files> list of every changed file path "
            "immediately before <git_diffs>, as an explicit coverage checklist "
            "the reviewer works through as it reads the diffs. No effect in "
            "lightweight mode, whose output is the list."
        ),
    )
    include_renamed_files: Annotated[bool, InjectedToolArg] = Field(
        default=False,
        description=(
            "Lightweight mode only. If True, <changed_files> also lists the files "
            "that are only renamed. Such a file has no diff, so the list omits it "
            "by default."
        ),
    )


class BuildReviewMergeRequestContext(DuoBaseTool):
    """Build comprehensive merge request context for code review."""

    name: str = "build_review_merge_request_context"
    description: str = (
        "Build comprehensive merge request context for code review.\n"
        "Fetches MR details, AI-reviewable diffs, and original files content.\n"
        "Set only_diffs=True to skip fetching original file contents for faster scanning.\n"
        "Set lightweight=True to return only changed file paths and custom instructions.\n"
        "Set baseline_sha to mark the lines added since a previous review.\n"
        "Identify merge request with either:\n"
        "- project_id and merge_request_iid\n"
        "- GitLab URL (https://gitlab.com/namespace/project/-/merge_requests/42)\n"
        "Examples:\n"
        "- build_review_merge_request_context(project_id=13, merge_request_iid=9)\n"
        "- build_review_merge_request_context(project_id=13, merge_request_iid=9, only_diffs=True)\n"
        "- build_review_merge_request_context(project_id=13, merge_request_iid=9, lightweight=True)\n"
        "- build_review_merge_request_context(url='https://gitlab.com/...')"
    )
    args_schema: Type[BaseModel] = BuildReviewMergeRequestContextInput
    truncation_config: TruncationConfig = Field(
        default_factory=lambda: TruncationConfig(
            max_bytes=1 * 1024 * 1024,  # 1 MiB (~262K tokens)
            truncated_size=800 * 1024,  # 800 KiB (~200K tokens)
        )
    )

    async def _execute(self, **kwargs: Any) -> str:
        """Execute the tool to build merge request context."""
        if kwargs.get("surface") == "checkout":
            return await self._build_checkout_context(**kwargs)

        validation_result = self._validate_merge_request_url(
            kwargs.get("url"), kwargs.get("project_id"), kwargs.get("merge_request_iid")
        )

        if validation_result.errors:
            raise ToolException("; ".join(validation_result.errors))

        only_diffs = kwargs.get("only_diffs", False)
        lightweight = kwargs.get("lightweight", False)
        include_diff_links = kwargs.get("include_diff_links", False)
        baseline_sha = kwargs.get("baseline_sha")
        include_instruction_format_hint = kwargs.get(
            "include_instruction_format_hint", True
        )
        include_changed_files_list = kwargs.get("include_changed_files_list", False)
        include_renamed_files = kwargs.get("include_renamed_files", False)
        omit_diffs = kwargs.get("omit_diffs", False)
        output_options = {
            "include_diff_links": include_diff_links,
            "include_instruction_format_hint": include_instruction_format_hint,
            "include_changed_files_list": include_changed_files_list,
        }
        context = await self._build_context(
            validation_result,
            only_diffs,
            lightweight,
            baseline_sha,
            output_options,
            omit_diffs,
        )

        if lightweight:
            return self._format_lightweight_output(
                context,
                include_instruction_format_hint=include_instruction_format_hint,
                include_renamed_files=include_renamed_files,
            )
        return self._format_output(context, **output_options)

    async def _build_checkout_context(self, **kwargs: Any) -> str:
        """Dispatch to the local checkout builder, which renders the same payload from git."""
        return await LocalReviewContextBuilder(self.metadata or {}, self.project).build(
            mode=kwargs.get("mode") or "working_tree",
            base_ref=kwargs.get("base_ref"),
            intent=kwargs.get("intent"),
            lightweight=kwargs.get("lightweight", False),
            include_changed_files_list=kwargs.get("include_changed_files_list", False),
            include_instruction_format_hint=kwargs.get(
                "include_instruction_format_hint", True
            ),
        )

    async def _build_context(
        self,
        validation_result,
        only_diffs: bool = False,
        lightweight: bool = False,
        baseline_sha: Optional[str] = None,
        output_options: Optional[Dict[str, bool]] = None,
        omit_diffs: bool = False,
    ) -> Dict[str, Any]:
        """Build complete merge request context by fetching all necessary data.

        `output_options` are the `_format_output` options the context will be rendered with. The original files
        budget is what that output leaves.
        """
        # Fetch MR metadata
        mr_data = await self._fetch_mr_data(validation_result)

        # Fetch and process diffs
        diffs_data = await self._fetch_mr_diffs(validation_result)
        diffs_and_paths, modified_files = self._process_filtered_diffs(diffs_data)

        # Get all diff file paths for instruction matching
        diff_file_paths = list(diffs_and_paths.keys())

        # Get target branch (used for fetching original file contents below)
        target_branch = mr_data.get("target_branch")
        if not target_branch:
            raise ValueError("Target branch not found in merge request data")

        # Get custom instructions filtered by matching files
        custom_instructions = await self._get_custom_instructions(
            validation_result.project_id,
            validation_result.merge_request_iid,
            diff_file_paths,
        )

        renamed_files = {}
        for diff in diffs_data:
            if diff.get("renamed_file", False):
                renamed_files[diff.get("new_path")] = diff.get("old_path")

        # Lightweight mode: return only file paths and custom instructions
        if lightweight:
            return {
                "file_paths": diff_file_paths,
                "renamed_files": renamed_files,
                "custom_instructions": custom_instructions,
            }

        review_scope, changed_lines = await self._resolve_review_scope(
            validation_result, mr_data, baseline_sha, diffs_and_paths
        )

        mr_context_data: Dict[str, Any] = {
            "mr_data": mr_data,
            "diffs_and_paths": diffs_and_paths,
            "custom_instructions": custom_instructions,
            "renamed_files": renamed_files,
            "review_scope": review_scope,
            "changed_lines": changed_lines,
        }
        # Rendered once here: the output is formatted twice when original files are
        # fetched, first without them to size their budget.
        mr_context_data["diff_section"] = (
            "" if omit_diffs else self._format_diff_section(mr_context_data)
        )
        mr_context_data["diffs_omitted"] = omit_diffs

        # If only_diffs is True, skip fetching original files
        if only_diffs:
            return mr_context_data

        # The diff shows a renamed file under its new path, and the original is fetched
        # from its old one.
        shown_paths = {
            old_path: new_path for new_path, old_path in renamed_files.items()
        }
        output_without_originals = self._format_output(
            mr_context_data, **(output_options or {})
        )
        files_content, omitted_files = await self._fetch_original_files(
            validation_result.project_id,
            target_branch,
            {path: shown_paths.get(path) or path for path in modified_files},
            self._original_files_budget(output_without_originals),
        )

        mr_context_data["files_content"] = files_content
        mr_context_data["omitted_files"] = omitted_files

        return mr_context_data

    def _original_files_budget(self, output_without_originals: str) -> int:
        """Return the bytes the `<original_files>` block may take, given the output rendered without it.

        The output is held to `truncated_size`, not to `max_bytes`. Redaction and security scanning run on the event
        loop for a time that grows with the output, so filling the gap between the two would cost more loop time, and
        more input tokens, than a result that truncation cuts.
        """
        used = len(output_without_originals.encode("utf-8"))
        used += _ORIGINAL_FILES_HEADROOM_BYTES

        return max(0, self.truncation_config.truncated_size - used)

    async def _fetch_mr_data(self, validation_result) -> Dict[str, Any]:
        """Fetch merge request metadata."""
        path = (
            f"/api/v4/projects/{validation_result.project_id}/"
            f"merge_requests/{validation_result.merge_request_iid}"
        )
        response = await self.gitlab_client.aget(path, parse_json=False)

        body = self._process_http_response(
            "fetch merge request metadata", response, logger
        )
        return json.loads(body)

    async def _fetch_mr_diffs(self, validation_result) -> List[Dict[str, Any]]:
        """Fetch merge request diffs."""
        path = (
            f"/api/v4/projects/{validation_result.project_id}/"
            f"merge_requests/{validation_result.merge_request_iid}/diffs"
        )
        return await self._paginate_get(path)

    async def _resolve_review_scope(
        self,
        validation_result,
        mr_data: Dict[str, Any],
        baseline_sha: Optional[str],
        diffs_and_paths: Dict[str, str],
    ) -> tuple[Optional[str], set]:
        """Work out which lines arrived since the previous review.

        Returns the scope state and the `(new_path, new_line)` pairs added since
        `baseline_sha`. Only `delta` carries pairs; every other state returns an
        empty set and means the whole diff still needs a full-priority review.

        Both diffs are taken against the current head, so `new_line` means the same
        thing in each. `old_line` does not, because the bases differ.
        """
        if not baseline_sha:
            return None, set()

        if not SHA_PATTERN.match(baseline_sha):
            logger.warning(
                "Ignoring a review baseline that is not a commit SHA",
                merge_request_iid=validation_result.merge_request_iid,
            )
            return None, set()

        diff_refs = mr_data.get("diff_refs") or {}
        head_sha = diff_refs.get("head_sha") or mr_data.get("sha")

        if not head_sha:
            logger.warning(
                "No head SHA on merge request, cannot compute the incremental diff",
                merge_request_iid=validation_result.merge_request_iid,
            )
            return SCOPE_FAILED, set()

        # Nothing was pushed since the last review, the common re-review-on-comment
        # case. There is no point asking for a comparison.
        if baseline_sha == head_sha:
            return SCOPE_NO_NEW_LINES, set()

        scope_from_versions = await self._scope_from_versions(
            validation_result, baseline_sha, head_sha
        )
        if scope_from_versions:
            return scope_from_versions, set()

        # For a fork, both commits live in the source project, so compare there.
        project_id = mr_data.get("source_project_id") or validation_result.project_id

        return await self._changed_lines_since(
            project_id, baseline_sha, head_sha, diffs_and_paths
        )

    async def _scope_from_versions(
        self, validation_result, baseline_sha: str, head_sha: str
    ) -> Optional[str]:
        """Settle the review scope from the merge request versions, when they allow it.

        Returns None when only a compare can tell which lines are new.
        """
        baseline_version, head_version = await self._review_versions(
            validation_result, baseline_sha, head_sha
        )
        if not baseline_version or not head_version:
            return None

        patch_id = head_version.get("patch_id_sha")
        if patch_id and patch_id == baseline_version.get("patch_id_sha"):
            logger.info(
                "Merge request diff is unchanged since the review baseline, skipping the compare",
                merge_request_iid=validation_result.merge_request_iid,
                baseline_sha=baseline_sha,
                head_sha=head_sha,
            )
            return SCOPE_NO_NEW_LINES

        # A new base means a rebase or a target merge, so the compare would span every
        # target branch commit since the baseline (up to hundreds of MB). A retarget
        # after the push also lands here, which only loses the markers.
        baseline_base = baseline_version.get("base_commit_sha")
        head_base = head_version.get("base_commit_sha")
        if baseline_base and head_base and baseline_base != head_base:
            logger.info(
                "Merge request base changed since the review baseline, skipping the compare",
                merge_request_iid=validation_result.merge_request_iid,
                baseline_sha=baseline_sha,
                head_sha=head_sha,
            )
            return SCOPE_TRUNCATED

        return None

    async def _review_versions(
        self, validation_result, baseline_sha: str, head_sha: str
    ) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Find the merge request versions whose heads are the baseline and the current head.

        Returns `(None, None)` when either is missing, for example when the baseline is older than the newest 100
        versions.
        """
        versions = await self._fetch_versions(validation_result)

        if not versions or versions[0].get("head_commit_sha") != head_sha:
            return None, None

        # Versions come newest first. Taking the newest baseline match means a retarget
        # before the push, which repeats the baseline head on the new base, is not read
        # as a base change.
        baseline_version = next(
            (v for v in versions if v.get("head_commit_sha") == baseline_sha), None
        )
        if not baseline_version:
            return None, None

        return baseline_version, versions[0]

    async def _fetch_versions(self, validation_result) -> List[Dict[str, Any]]:
        """Fetch the newest merge request versions, or an empty list when unavailable."""
        path = (
            f"/api/v4/projects/{validation_result.project_id}/"
            f"merge_requests/{validation_result.merge_request_iid}/versions?per_page=100"
        )

        versions = await self._get_optional_json(
            path,
            rejected_message="Merge request versions were rejected",
            failed_message="Fetching merge request versions failed",
            merge_request_iid=validation_result.merge_request_iid,
        )

        if not isinstance(versions, list) or not all(
            isinstance(v, dict) for v in versions
        ):
            return []

        return versions

    async def _changed_lines_since(
        self,
        project_id: int,
        baseline_sha: str,
        head_sha: str,
        diffs_and_paths: Dict[str, str],
    ) -> tuple[str, set]:
        """Compare two commits and collect the lines they added to this merge request."""
        compare = await self._fetch_compare(project_id, baseline_sha, head_sha)

        if compare is None:
            return SCOPE_FAILED, set()

        compare_diffs = compare.get("diffs") or []

        # The compare under-reports what changed. A partial set would leave new lines
        # unmarked while the state still claimed a complete delta.
        #
        # compare_timeout is a misnomer: Entities::Compare exposes it as
        # diffs.overflow?, which GitLab sets when it stops emitting files partway
        # through, so the missing ones never reach us. _has_collapsed_diff catches the
        # other shape, a file that arrives with its patch dropped for size.
        if compare.get("compare_timeout") or self._has_collapsed_diff(compare_diffs):
            logger.warning(
                "Compare against the review baseline was incomplete, falling back to a full review",
                baseline_sha=baseline_sha,
                head_sha=head_sha,
            )
            return SCOPE_TRUNCATED, set()

        # Intersect with this merge request's own diff. The compare also carries
        # commits a merge or rebase pulled in from the target branch, and files this
        # review filters out. Neither is reviewable here, so a compare made only of
        # them must not be reported as a delta.
        changed_lines = self._added_line_keys(
            (diff.get("new_path"), diff.get("diff")) for diff in compare_diffs
        ) & self._added_line_keys(diffs_and_paths.items())

        if not changed_lines:
            return SCOPE_NO_NEW_LINES, set()

        return SCOPE_DELTA, changed_lines

    @staticmethod
    def _has_collapsed_diff(diffs: List[Dict[str, Any]]) -> bool:
        """Report whether any file came back without its patch.

        GitLab returns an empty `diff` when a patch exceeds the size limit. A pure
        rename and a deletion are patchless by design and have no added line to lose.
        A new file is all added lines, so a patchless one is a dropped patch.

        A rename carrying large content changes still slips through: the compare API
        gives no flag that tells it apart from a pure rename.
        """
        return any(
            diff.get("new_path")
            and not diff.get("diff")
            and not diff.get("renamed_file")
            and not diff.get("deleted_file")
            for diff in diffs
        )

    async def _fetch_compare(
        self, project_id: int, from_sha: str, to_sha: str
    ) -> Optional[Dict[str, Any]]:
        """Fetch the diff between two commits, or None when it cannot be computed.

        Failure is ordinary here: a force push orphans the baseline and 404s, a
        private fork 403s.

        `straight=true` compares the two commits directly. The merge base default
        would, after a rebase, fall back to the original fork point and return the
        whole merge request, marking every line as new.
        """
        path = (
            f"/api/v4/projects/{project_id}/repository/compare"
            f"?from={quote(from_sha, safe='')}&to={quote(to_sha, safe='')}"
            "&straight=true"
        )

        return await self._get_optional_json(
            path,
            rejected_message="Compare against the review baseline was rejected",
            failed_message="Compare against the review baseline failed",
            project_id=project_id,
        )

    async def _get_optional_json(
        self,
        path: str,
        *,
        rejected_message: str,
        failed_message: str,
        **log_fields: Any,
    ) -> Any:
        """GET `path` and return its parsed JSON body, or None when GitLab rejects it or the request fails.

        For reads the review can do without. Their failures do not deserve an error-level log, so this avoids
        `_process_http_response`, which logs every non-2xx as an error.
        """
        try:
            response = await self.gitlab_client.aget(path, parse_json=False)

            if isinstance(response, GitLabHttpResponse):
                if not response.is_success():
                    logger.warning(
                        rejected_message,
                        status_code=response.status_code,
                        **log_fields,
                    )
                    return None
                response = response.body

            return json.loads(response)
        except Exception:
            # Keep the traceback. Without it a genuinely broken feature reads
            # exactly like an ordinary rejection.
            logger.warning(failed_message, exc_info=True, **log_fields)
            return None

    def _added_line_keys(self, pairs: Iterable[tuple]) -> set:
        """Collect `(path, new_line)` for every added line in `(path, raw_diff)` pairs."""
        return {
            (path, line_new)
            for path, raw_diff in pairs
            if path and raw_diff
            for kind, _, line_new, _ in walk_diff_lines(raw_diff)
            if kind == "added"
        }

    async def _fetch_original_files(
        self, project_id: int, branch: str, file_paths: Dict[str, str], budget: int
    ) -> tuple[Dict[str, str], List[str]]:
        """Fetch original file content for modified files, so that the `<original_files>` block fits in `budget` bytes.

        `file_paths` maps each path to fetch to the path the diff shows the file under, which differs after a rename.

        A file whose content is not kept is listed in the block, so the list entries of all files come out of the
        budget first. A kept file then costs its size and its `<full_file>` wrapper, less its entry.

        The download is bounded as well as the block. It stops at the first file within the per-file limits that does
        not fit, once the files that cannot be kept at any budget add up to `_MAX_DISCARDED_ORIGINAL_BYTES`, or after
        `_MAX_ORIGINAL_FILE_REQUESTS` requests. So at most the budget, that allowance and one more file are downloaded.
        That holds while files are fetched one at a time: with concurrent fetches, every request in flight can
        overshoot.

        Returns the kept content by path, and the paths of the other files as the diff shows them, so the reviewer can
        be told to review them from the diff alone.
        """
        diff_policy = DiffExclusionPolicy(self.project)
        paths = [path for path in file_paths if diff_policy.is_allowed(path)]

        files_content: Dict[str, str] = {}
        used_bytes = sum(
            self._line_bytes(self._omitted_entry(file_paths[path])) for path in paths
        )
        kept_bytes = 0
        discarded_bytes = 0
        fetched_bytes = 0
        request_count = 0
        failed_count = 0

        for path in paths:
            if (
                used_bytes >= budget
                or discarded_bytes >= _MAX_DISCARDED_ORIGINAL_BYTES
                or request_count >= _MAX_ORIGINAL_FILE_REQUESTS
            ):
                break

            request_count += 1
            size = 0
            content: Optional[str] = None
            try:
                file_data = await self._fetch_file_data(project_id, branch, path)
                size = self._file_size(file_data)
                content = self._original_text(file_data, size)
            except Exception:
                # Not fetched, or not UTF-8 text. The file is listed as omitted, and the
                # log line below carries the count.
                failed_count += 1

            fetched_bytes += size
            if content is None:
                discarded_bytes += size
                continue

            cost = size + self._line_bytes(self._full_file(path, ""))
            cost -= self._line_bytes(self._omitted_entry(file_paths[path]))
            if used_bytes + cost > budget:
                break

            files_content[path] = content
            used_bytes += cost
            kept_bytes += size

        omitted_files = [
            file_paths[path] for path in paths if path not in files_content
        ]
        if omitted_files:
            logger.info(
                "Omitted original files from review context",
                project_id=project_id,
                omitted_count=len(omitted_files),
                kept_count=len(files_content),
                failed_count=failed_count,
                request_count=request_count,
                budget_bytes=budget,
                fetched_bytes=fetched_bytes,
                kept_bytes=kept_bytes,
            )

        return files_content, omitted_files

    def _original_text(self, file_data: Dict[str, Any], size: int) -> Optional[str]:
        """Return the file's text, or None when the file is over a per-file limit.

        The size is checked first, so the content of an oversized file is never decoded. Raises when the content is not
        UTF-8 text.
        """
        if size > _MAX_ORIGINAL_FILE_BYTES:
            return None

        content = self._decode_file_content(file_data)
        if content.count("\n") + 1 > _MAX_ORIGINAL_FILE_LINES:
            return None

        return content

    async def _fetch_file_content(
        self, project_id: int, branch: str, file_path: str
    ) -> str:
        """Fetch a single file's content from the repository."""
        file_data = await self._fetch_file_data(project_id, branch, file_path)
        return self._decode_file_content(file_data)

    async def _fetch_file_data(
        self, project_id: int, branch: str, file_path: str
    ) -> Dict[str, Any]:
        """Fetch a single file's metadata and base64 content from the repository."""
        encoded_path = quote(file_path, safe="")
        path = f"/api/v4/projects/{project_id}/repository/files/{encoded_path}"

        response = await self.gitlab_client.aget(
            path, params={"ref": branch}, parse_json=False
        )

        body = self._process_http_response(
            f"fetch file content for {file_path}", response, logger
        )
        return json.loads(body)

    @staticmethod
    def _file_size(file_data: Dict[str, Any]) -> int:
        """Return the file's size in bytes, from the API's `size` when present, without decoding it."""
        size = file_data.get("size")
        if isinstance(size, int) and size >= 0:
            return size

        # Base64 carries 3 bytes in every 4 characters.
        return len(file_data.get("content") or "") * 3 // 4

    @staticmethod
    def _decode_file_content(file_data: Dict[str, Any]) -> str:
        return base64.b64decode(file_data["content"]).decode("utf-8")

    def _process_filtered_diffs(
        self, diffs_data: List[Dict[str, Any]]
    ) -> tuple[Dict[str, str], List[str]]:
        """Apply filters and extract diff paths with modified files."""
        diff_policy = DiffExclusionPolicy(self.project)
        filtered_diffs, _ = diff_policy.filter_allowed_diffs(diffs_data)

        ai_reviewable = self._get_reviewable_diffs(filtered_diffs)

        return self._extract_diffs_and_modified_files(ai_reviewable)

    def _get_reviewable_diffs(
        self, diffs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter diffs to only AI-reviewable ones."""
        return [
            diff
            for diff in diffs
            if not diff.get("generated_file", False) and diff.get("diff", "").strip()
        ]

    def _extract_diffs_and_modified_files(
        self, diffs: List[Dict[str, Any]]
    ) -> tuple[Dict[str, str], List[str]]:
        """Extract diff content and identify modified files."""
        diffs_and_paths: Dict[str, str] = {}
        modified_files: List[str] = []

        for diff in diffs:
            path = diff.get("new_path") or diff.get("old_path")
            if not path:
                continue

            diffs_and_paths[path] = diff.get("diff", "")

            # Track modified files (not new files)
            old_path = diff.get("old_path")
            if old_path and not diff.get("new_file", False):
                modified_files.append(old_path)

        return diffs_and_paths, modified_files

    async def _get_custom_instructions(
        self,
        project_id: int,
        merge_request_iid: int,
        diff_file_paths: List[str],
    ) -> List[Dict[str, Any]]:
        if supports_group_level_custom_instructions():
            try:
                return await self._fetch_all_custom_instructions(
                    project_id, merge_request_iid
                )
            except Exception:
                logger.warning(
                    "Failed to fetch custom instructions, continuing review without them",
                    project_id=project_id,
                    merge_request_iid=merge_request_iid,
                    exc_info=True,
                )
                return []

        default_branch = self.project.get("default_branch")
        if not default_branch:
            return []

        return await self._fetch_project_only_custom_instructions(
            project_id, default_branch, diff_file_paths
        )

    async def _fetch_project_only_custom_instructions(
        self,
        project_id: int,
        branch: str,
        diff_file_paths: List[str],
    ) -> List[Dict[str, Any]]:
        """Get custom instructions filtered by matching file paths."""
        instructions_content = await self._fetch_custom_instructions_file(
            project_id, branch
        )

        all_instructions = parse_instructions(instructions_content)
        return filter_matching_instructions(all_instructions, diff_file_paths)

    async def _fetch_all_custom_instructions(
        self, project_id: int, merge_request_iid: int
    ) -> List[Dict[str, Any]]:
        """Fetch custom instructions from the GitLab API, including group-level instructions."""
        response = await self.gitlab_client.aget(
            "/api/v4/ai/duo_workflows/code_review/custom_instructions",
            params={
                # project_id may be an already-URL-encoded path ("group%2Fproject")
                # when the tool was invoked via URL; decode it so the client's own
                # param encoding doesn't double-encode it into a 404. Safe on
                # never-encoded values: "%" is not a legal character in GitLab
                # namespace/project paths (Gitlab::PathRegex) and numeric ids have
                # none, so unquote() is a no-op for them.
                "project_id": unquote(str(project_id)),
                "merge_request_iid": merge_request_iid,
            },
            parse_json=False,
        )

        body = self._process_http_response(
            "fetch custom instructions", response, logger
        )

        data = json.loads(body)
        return data.get("instructions", [])

    async def _fetch_custom_instructions_file(
        self, project_id: int, branch: str
    ) -> Optional[str]:
        """Fetch custom instructions file from repository."""
        try:
            return await self._fetch_file_content(
                project_id, branch, INSTRUCTIONS_FILE_PATH
            )
        except Exception:
            return None

    def _format_lightweight_output(
        self,
        context: dict,
        include_instruction_format_hint: bool = True,
        include_renamed_files: bool = False,
    ) -> str:
        """Format lightweight output with only file paths and custom instructions."""
        paths = context["file_paths"]
        if include_renamed_files:
            # A pure rename has no diff, so file_paths misses it; dict.fromkeys keeps
            # the order and dedupes a rename that also changed content.
            paths = dict.fromkeys([*paths, *context["renamed_files"]])
        # A path can spell `</changed_files>`, so escape it like the full output does.
        file_paths = "\n".join(f"- {escape_text(path)}" for path in paths)
        custom_instructions_section = format_instructions(
            context.get("custom_instructions", []),
            include_format_hint=include_instruction_format_hint,
        )

        output = f"<changed_files>\n{file_paths}\n</changed_files>"

        if custom_instructions_section:
            output += f"\n\n{custom_instructions_section}"

        return output

    def _format_output(
        self,
        context: dict,
        include_diff_links: bool = False,
        include_instruction_format_hint: bool = True,
        include_changed_files_list: bool = False,
    ) -> str:
        """Format output with escaped user content."""

        # Escape user-controlled fields to prevent HTML/XML injection
        title = html.escape(context["mr_data"].get("title") or "")
        description = html.escape(context["mr_data"].get("description") or "")

        custom_instructions_section = format_instructions(
            context.get("custom_instructions", []),
            include_format_hint=include_instruction_format_hint,
        )

        diff_section = context["diff_section"]

        files_section = self._format_original_files(
            context.get("files_content", {}), context.get("omitted_files", [])
        )

        diff_links_section = (
            self._format_diff_links(context["mr_data"], context["diffs_and_paths"])
            if include_diff_links
            else ""
        )

        review_scope_section = self._format_review_scope(
            context.get("review_scope"),
            context.get("changed_lines") if context.get("diffs_omitted") else None,
        )
        git_diffs_section = (
            ""
            if context.get("diffs_omitted")
            else f"<git_diffs>\n{diff_section}\n</git_diffs>"
        )

        # Pure renames have no diff, so diffs_and_paths misses them; dict.fromkeys keeps
        # the order and dedupes a rename that also changed content.
        changed_paths = dict.fromkeys(
            [*context["diffs_and_paths"], *context["renamed_files"]]
        )
        changed_files_section = (
            "<changed_files>\n"
            # Escaped like the <file_diff> attributes: a path is a legal place to write a
            # closing tag, and a bare list item closes an element just as well.
            + "\n".join(f"- {escape_text(path)}" for path in changed_paths)
            + "\n</changed_files>"
            if include_changed_files_list
            else ""
        )

        return f"""Here are the merge request details for you to review:

<input>
<mr_title>
{title}
</mr_title>

<mr_description>
{description}
</mr_description>

{review_scope_section}

{diff_links_section}

{custom_instructions_section}

{changed_files_section}

{git_diffs_section}

{files_section}
</input>"""

    @staticmethod
    def _format_review_scope(
        review_scope: Optional[str],
        listed_lines: Optional[Set[Tuple[str, int]]] = None,
    ) -> str:
        """Render the block, or nothing without a baseline.

        Five other flows call this tool and none of their prompts describe it. `listed_lines` are the lines added
        since the baseline, given only when the diffs that would carry their markers are left out of the context.
        """
        if not review_scope:
            return ""

        if review_scope == SCOPE_DELTA and listed_lines:
            return (
                f'<review_scope state="{review_scope}">\n{SCOPE_DELTA_LISTED_GUIDANCE}\n</review_scope>\n\n'
                + BuildReviewMergeRequestContext._format_lines_since_last_review(
                    listed_lines
                )
            )

        guidance = (
            SCOPE_DELTA_GUIDANCE
            if review_scope == SCOPE_DELTA
            else FULL_REVIEW_GUIDANCE
        )

        return f'<review_scope state="{review_scope}">\n{guidance}\n</review_scope>'

    @staticmethod
    def _format_lines_since_last_review(lines: Set[Tuple[str, int]]) -> str:
        """List, per file, the new-file line numbers added since the baseline, as ranges like `12-18, 40`."""
        by_path: Dict[str, List[int]] = {}
        for path, line in sorted(lines):
            by_path.setdefault(path, []).append(line)

        entries = []
        for path, numbers in by_path.items():
            ranges: List[List[int]] = []
            for number in numbers:
                if ranges and number == ranges[-1][1] + 1:
                    ranges[-1][1] = number
                else:
                    ranges.append([number, number])
            listed = ", ".join(
                str(first) if first == last else f"{first}-{last}"
                for first, last in ranges
            )
            entries.append(f"- {escape_text(path)}: {listed}")

        return (
            "<lines_since_last_review>\n"
            + "\n".join(entries)
            + "\n</lines_since_last_review>"
        )

    @staticmethod
    def _format_diff_section(context: Dict[str, Any]) -> str:
        file_diffs_section = format_file_diffs(
            context["diffs_and_paths"], context.get("changed_lines")
        )
        renamed_files_section = format_renamed_files(context["renamed_files"])

        return "\n\n".join(filter(None, [file_diffs_section, renamed_files_section]))

    def _format_original_files(
        self, files_content: Dict[str, str], omitted_files: List[str]
    ) -> str:
        """Format original files section."""
        if not files_content and not omitted_files:
            return ""

        lines = ["<original_files>"]

        if files_content:
            lines.append(
                "Use this context to better understand the changes and identify genuine "
                "issues in the code. Original file content (before changes):"
            )

        lines.extend(
            self._full_file(file_path, content)
            for file_path, content in files_content.items()
        )

        if omitted_files:
            lines.append("<omitted_files>")
            lines.append(
                "The original content of these files is not included: it is too large "
                "for the review context, is not text, or could not be fetched. Review "
                "their changes from the diff alone:"
            )
            lines.extend(self._omitted_entry(path) for path in omitted_files)
            lines.append("</omitted_files>")

        lines.append("</original_files>")
        return "\n".join(lines)

    @staticmethod
    def _full_file(file_path: str, content: str) -> str:
        return f"<full_file filename='{file_path}'>\n{content}\n</full_file>\n"

    @staticmethod
    def _omitted_entry(file_path: str) -> str:
        # Escaped like the <changed_files> list: a path is a legal place to write a
        # closing tag.
        return f"- {escape_text(file_path)}"

    @staticmethod
    def _line_bytes(line: str) -> int:
        """Return the bytes `line` takes in the `<original_files>` block, with the newline that ends it."""
        return len(line.encode("utf-8")) + 1

    @staticmethod
    def _format_diff_links(
        mr_data: Dict[str, Any], diffs_and_paths: Dict[str, str]
    ) -> str:
        """Build a diff_links block mapping each changed file to a blob permalink.

        Links are pinned to the immutable commit that was reviewed
        (`diff_refs.head_sha`), so they keep pointing at the reviewed version
        even after new commits are pushed to the merge request:

            {project_web_url}/-/blob/{head_sha}/{file_path}

        Downstream prompts append `#L{line}` to anchor a specific line. Using a
        blob permalink built from data already returned by the API avoids
        replicating the monolith's internal diff-anchor hashing, which would
        couple this tool to monolith implementation details.
        """
        mr_web_url = mr_data.get("web_url", "")
        diff_refs = mr_data.get("diff_refs") or {}
        head_sha = diff_refs.get("head_sha") or mr_data.get("sha")
        if not mr_web_url or not head_sha or not diffs_and_paths:
            return ""

        project_web_url = mr_web_url.split("/-/merge_requests/")[0]

        entries = []
        for file_path in diffs_and_paths:
            encoded_path = quote(file_path, safe="/")
            url = f"{project_web_url}/-/blob/{head_sha}/{encoded_path}"
            entries.append(f'  <file path="{file_path}" url="{url}" />')

        return "<diff_links>\n" + "\n".join(entries) + "\n</diff_links>"

    def format_display_message(
        self, args: BuildReviewMergeRequestContextInput, tool_response: Any = None
    ) -> str:
        """Format a user-friendly display message."""
        if args.surface == "checkout":
            base_msg = self._describe_checkout(args)
        elif args.url:
            base_msg = f"Build review context for merge request {args.url}"
        else:
            base_msg = (
                f"Build review context for merge request !{args.merge_request_iid} "
                f"in project {args.project_id}"
            )

        if args.lightweight:
            base_msg += " (lightweight)"
        elif args.only_diffs:
            base_msg += " (diffs only)"

        if tool_response:
            base_msg += self._format_exclusion_message(tool_response)

        return base_msg

    @staticmethod
    def _describe_checkout(args: BuildReviewMergeRequestContextInput) -> str:
        change = "committed changes" if args.mode == "branch" else "working tree"
        against = f" against {args.base_ref}" if args.base_ref else ""

        return f"Build review context for the local checkout ({change}{against})"

    def _format_exclusion_message(self, tool_response: Any) -> str:
        """Format exclusion message from tool response."""
        try:
            excluded_files = json.loads(tool_response.content).get("excluded_files", [])
            if excluded_files:
                return DiffExclusionPolicy.format_user_exclusion_message(excluded_files)
        except (json.JSONDecodeError, AttributeError):
            pass

        return ""
