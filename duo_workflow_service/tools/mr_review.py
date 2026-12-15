"""Tool for submitting a complete MR review with inline comments, verdict, and summary."""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional, Type

import structlog
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, PrivateAttr
from pydantic.json_schema import SkipJsonSchema

from duo_workflow_service.gitlab.resource_resolver import resolve_identifier_to_path
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.queries.merge_requests import SET_REVIEWERS_MUTATION
from duo_workflow_service.tools.version_compatibility import (
    supports_set_reviewers_mutation,
)

logger = structlog.stdlib.get_logger(__name__)

LINE_MATCH_THRESHOLD = 3

# gitlab-org/gitlab#604316: cap the number of files fetched for inline anchoring
# (100 covers 99.8% of measured MRs; keeps the page loop bounded on mega-MRs).
MAX_REVIEW_FILES = 100

_BARE_CWE_REFERENCE = re.compile(r"\[CWE-(\d+)\](?!\()")


@dataclass
class DiffLine:
    """A parsed line from a unified diff."""

    old_line: Optional[int]
    new_line: Optional[int]
    text: str
    line_type: str  # "added", "deleted", "context"


def parse_diff_lines(raw_diff: str) -> list[DiffLine]:
    """Parse a unified diff into structured DiffLine objects.

    Line counters start unset and are only established by a parseable `@@` hunk header. Lines under a header we cannot
    parse are skipped (and logged) rather than emitted with guessed positions, so a malformed hunk never yields a
    finding pinned to a bogus line number.
    """
    lines = []
    old_line: Optional[int] = None
    new_line: Optional[int] = None

    for line in raw_diff.split("\n"):
        if not line:
            continue

        if line.startswith("@@"):
            match = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if match:
                old_line = int(match.group(1))
                new_line = int(match.group(2))
            else:
                # Unparsable hunk header — stop attributing lines until the next
                # valid header rather than defaulting to misleading positions.
                old_line = None
                new_line = None
                logger.warning("Skipping unparsable diff hunk header", header=line[:80])
            continue

        if (
            line.startswith("+++")
            or line.startswith("---")
            or line.startswith("diff --git")
        ):
            continue

        if line.startswith("\\"):
            continue

        # No valid hunk header seen yet (or the last one was malformed): skip
        # rather than emit a line with a guessed position.
        if old_line is None or new_line is None:
            continue

        if line.startswith("+"):
            lines.append(
                DiffLine(
                    old_line=None,
                    new_line=new_line,
                    text=line[1:],
                    line_type="added",
                )
            )
            new_line += 1
        elif line.startswith("-"):
            lines.append(
                DiffLine(
                    old_line=old_line,
                    new_line=None,
                    text=line[1:],
                    line_type="deleted",
                )
            )
            old_line += 1
        else:
            text = line[1:] if line.startswith(" ") else line
            lines.append(
                DiffLine(
                    old_line=old_line,
                    new_line=new_line,
                    text=text,
                    line_type="context",
                )
            )
            old_line += 1
            new_line += 1

    return lines


def find_line_by_numbers(
    comment_old_line: Optional[int],
    comment_new_line: Optional[int],
    diff_lines: list[DiffLine],
) -> Optional[DiffLine]:
    """Find a diff line by matching old_line and new_line numbers.

    Mirrors ProcessCommentsService#find_line_by_line_numbers: first tries exact match on both, then falls back to
    new_line only.
    """
    # Exact match on both old_line and new_line
    for dl in diff_lines:
        if dl.old_line == comment_old_line and dl.new_line == comment_new_line:
            return dl

    # Fall back to new_line only
    if comment_new_line is not None:
        for dl in diff_lines:
            if dl.new_line == comment_new_line:
                return dl

    return None


def find_line_by_content(
    suggestion_lines: list[str],
    diff_lines: list[DiffLine],
) -> Optional[DiffLine]:
    """Find a diff line by matching consecutive content lines.

    Mirrors ProcessCommentsService#find_line_by_content: searches for a consecutive sequence of lines matching the
    suggestion context, skipping deleted lines (since suggestions can only apply to non-deleted lines).
    """
    if len(suggestion_lines) < LINE_MATCH_THRESHOLD:
        return None

    # Filter out deleted lines — suggestions can't target them
    actual_lines = [dl for dl in diff_lines if dl.line_type != "deleted"]

    for start_idx, start_line in enumerate(actual_lines):
        if start_idx + len(suggestion_lines) > len(actual_lines):
            break

        if start_line.text != suggestion_lines[0]:
            continue

        # Try to match the entire sequence
        if all(
            actual_lines[start_idx + i].text == suggestion_lines[i]
            for i in range(len(suggestion_lines))
        ):
            return start_line

    return None


def find_line_by_anchor(
    target_code: str,
    claimed_new_line: Optional[int],
    diff_lines: list[DiffLine],
) -> Optional[DiffLine]:
    """Find a diff line by matching the verbatim text of the line being commented on.

    This is the most reliable anchor available: the reviewer copies `target_code`
    straight from the `<line>…</line>` tag it is flagging, and that tag's text is
    produced the same way as `DiffLine.text` (the diff line with its +/-/space
    prefix stripped). So an exact text match deterministically locates the line even
    when the model reported a line number from the original file instead of the diff.

    Deleted lines are excluded — an inline comment anchors to a line that still exists
    in the new version. Matching is exact first, then whitespace-stripped to tolerate
    indentation the model may have copied imperfectly. When several lines share the
    same text, the one whose `new_line` is closest to `claimed_new_line` is chosen
    (the model's number is a useful tie-breaker even when it is off); with no claimed
    line, the first match wins.
    """
    if not target_code:
        return None

    candidates = [dl for dl in diff_lines if dl.line_type != "deleted"]

    exact = [dl for dl in candidates if dl.text == target_code]
    matches = exact or [
        dl for dl in candidates if dl.text.strip() == target_code.strip()
    ]

    if not matches:
        return None

    if len(matches) == 1 or claimed_new_line is None:
        return matches[0]

    return min(
        matches,
        key=lambda dl: abs((dl.new_line or 0) - claimed_new_line),
    )


def match_comment_to_diff_line(
    comment: "MrReviewComment",
    diff_lines: list[DiffLine],
) -> Optional[DiffLine]:
    """Match a comment to the correct diff line.

    Resolution order, most reliable first. (1) `target_code`: the verbatim
    flagged line text (deterministic, see find_line_by_anchor) — this corrects a
    line number the model copied from the original file rather than the diff.
    (2) line numbers (old_line/new_line). (3) `suggestion` content: only fires
    when the suggestion echoes existing diff lines (rare for security fixes, which
    are new code), kept for parity with ProcessCommentsService.
    """
    line_match = find_line_by_numbers(comment.old_line, comment.new_line, diff_lines)

    # Only override the number match when the anchor disagrees with it, so a correct
    # number is never disturbed.
    if comment.target_code:
        if line_match and line_match.text == comment.target_code:
            return line_match
        anchor_match = find_line_by_anchor(
            comment.target_code, comment.new_line, diff_lines
        )
        if anchor_match:
            return anchor_match

    suggestion_lines = comment.suggestion.splitlines() if comment.suggestion else []

    if len(suggestion_lines) >= LINE_MATCH_THRESHOLD:
        # If line_match already points to the right content, use it
        if line_match and line_match.text == suggestion_lines[0]:
            return line_match

        # Try content-based matching, fall back to line number match
        return find_line_by_content(suggestion_lines, diff_lines) or line_match

    return line_match


class MrReviewComment(BaseModel):
    """A single inline diff comment."""

    file: str = Field(description="File path as shown in the diff (new_path)")
    new_line: Optional[int] = Field(
        default=None,
        description="Line number in the new version of the file",
    )
    old_line: Optional[int] = Field(
        default=None,
        description="Line number in the old version of the file",
    )
    body: str = Field(description="Comment body in markdown")
    target_code: Optional[str] = Field(
        default=None,
        description="Verbatim text of the diff line this comment targets (no diff "
        "marker, original indentation preserved). When set, it is used to anchor the "
        "comment to the correct line even if new_line/old_line are inaccurate.",
    )
    suggestion: Optional[str] = Field(
        default=None,
        description="Code suggestion to replace the commented line(s). "
        "Will be formatted as a GitLab suggestion block.",
    )

    _finding_number: Optional[int] = PrivateAttr(default=None)

    @property
    def finding_number(self) -> Optional[int]:
        return self._finding_number

    def set_finding_number(self, number: int) -> None:
        """Set the finding ID, shown as F<number> in the review."""
        self._finding_number = number


class SubmitMrReviewInput(BaseModel):
    """Submit a complete MR review with inline comments, verdict, and optional summary."""

    project_id: int = Field(description="The project ID")
    merge_request_iid: int = Field(description="The merge request IID")
    comments: list[MrReviewComment] = Field(
        default=[],
        description="Inline diff comments to post on specific lines",
    )
    verdict: Optional[Literal["requested_changes", "reviewed"]] = Field(
        default=None,
        description="Review verdict: 'requested_changes' or 'reviewed'",
    )
    summary: Optional[str] = Field(
        default=None,
        description="Summary note body (markdown) to post on the MR",
    )
    summary_internal: bool = Field(
        default=False,
        description="If true, the summary note is posted as an internal note",
    )
    fold_inline_into_summary_when_public: bool = Field(
        default=False,
        description=(
            "If true, when the project is public the inline comments are folded into the "
            "summary note (which is forced internal) instead of being posted as public "
            "inline diff comments. Use this when inline findings must not be disclosed "
            "publicly. When false (default), inline comments are posted as-is regardless "
            "of project visibility and no extra visibility lookup is performed."
        ),
    )
    inline_findings_title: Optional[str] = Field(
        default=None,
        description=(
            "Heading placed above the folded inline comments when "
            "fold_inline_into_summary_when_public folds them into the summary. "
            "Defaults to a neutral heading if not provided."
        ),
    )
    # Set via tool_options in the flow config. SkipJsonSchema keeps it out of the model-facing
    # tool definition; Toolset.resolve_tool_args applies pinned options before execution.
    note_when_clean: SkipJsonSchema[bool] = False


class SubmitMrReview(DuoBaseTool):
    """Submit a complete MR review: inline diff comments, verdict, and optional summary note.

    Uses the Draft Notes API to create comments, then bulk publishes them as a grouped
    review. Optionally sets the reviewer state and posts a summary note in one atomic call.

    Includes line matching fallback: when the LLM provides inaccurate line numbers,
    the tool attempts to find the correct line by matching the suggestion content
    against the actual diff (same algorithm as ProcessCommentsService).
    """

    name: str = "submit_mr_review"
    description: str = (
        "Submit a complete MR review with inline diff comments, a review verdict, "
        "and an optional summary note.\n"
        "Comments are posted as inline diff comments on specific lines.\n"
        "The verdict sets the reviewer state: 'requested_changes' or 'reviewed'.\n"
        "The summary note can be internal (visible only to project members with Reporter+ role) "
        "by setting summary_internal=true.\n"
        "Set fold_inline_into_summary_when_public=true to fold inline comments into an internal "
        "summary on public projects when they must not be disclosed publicly.\n"
        "Give each comment a target_code (the verbatim text of the line it refers to) so it "
        "anchors to the correct line even if new_line is slightly off.\n"
        "When the flow enables it, a call with a summary but no comments and no verdict "
        "sets `reviewed` without a review note, posts the summary as a standalone note, "
        "and asks GitLab to remove the flow's own bot as reviewer when possible.\n"
        "Example: submit_mr_review(project_id=123, merge_request_iid=45, "
        'comments=[{"file": "app.py", "new_line": 10, '
        '"target_code": "    user = User.find(params[:id])", "body": "Issue here"}], '
        'verdict="requested_changes", summary="Found 1 issue", summary_internal=true)'
    )
    args_schema: Type[BaseModel] = SubmitMrReviewInput

    async def _execute(
        self,
        project_id: int,
        merge_request_iid: int,
        comments: Optional[list[dict]] = None,
        verdict: Optional[str] = None,
        summary: Optional[str] = None,
        summary_internal: bool = False,
        fold_inline_into_summary_when_public: bool = False,
        inline_findings_title: Optional[str] = None,
        note_when_clean: bool = False,
        **kwargs: Any,
    ) -> str:
        logger.info(
            "submit_mr_review called",
            project_id=project_id,
            merge_request_iid=merge_request_iid,
            num_comments=len(comments) if comments else 0,
            verdict=verdict,
            has_summary=bool(summary),
        )

        parsed_comments = []
        for number, c in enumerate(comments or [], 1):
            try:
                comment = (
                    MrReviewComment(**c) if isinstance(c, dict) else c.model_copy()
                )
                comment.set_finding_number(number)
                parsed_comments.append(comment)
            except Exception as e:
                logger.warning(
                    "Failed to parse comment", comment=str(c)[:200], error=str(e)
                )
                raise

        # Toolset.resolve_tool_args merges flow-pinned options into the arguments before execution.
        # With nothing to act on, set `reviewed` without a review note (it clears any earlier
        # requested-changes block), post the summary as a plain note, and ask GitLab to remove
        # the flow's own bot as reviewer when possible, so the MR is no longer returned to its author.
        if (
            note_when_clean is True
            and summary
            and not parsed_comments
            and verdict is None
        ):
            return await self._post_clean_run_note(
                project_id, merge_request_iid, summary, summary_internal
            )

        # Optional R11-style guard: only when the caller opts in do we look up project
        # visibility and fold inline comments into an internal summary on public projects.
        # Generic callers leave this off and incur no extra API call.
        if fold_inline_into_summary_when_public and parsed_comments:
            is_public = await self._is_public_project(project_id)
            if is_public:
                logger.info(
                    "Public project — folding inline comments into internal summary",
                    num_comments=len(parsed_comments),
                )
                summary = self._build_public_project_summary(
                    parsed_comments, summary, inline_findings_title
                )
                summary_internal = True
                parsed_comments = []  # skip inline draft notes

        # Step 1 & 2: Create draft notes for inline comments (private projects only).
        # The loop is resilient: a comment that can't be resolved to a diff line or
        # whose draft note fails to post is logged and set aside — one bad inline
        # comment must not sink an otherwise-complete review. Comments that fail to
        # post inline are NOT dropped: they are folded into the internal summary below
        # so the developer always sees the finding and the published count stays honest.
        draft_note_ids: list[int] = []
        unanchored: list[MrReviewComment] = []
        if parsed_comments:
            mr_data = await self._fetch_mr_data(project_id, merge_request_iid)
            diff_refs = mr_data.get("diff_refs")
            if not diff_refs:
                raise ToolException("Could not fetch diff_refs from merge request")

            diffs_by_file = await self._fetch_diffs_by_file(
                project_id, merge_request_iid
            )

            for i, comment in enumerate(parsed_comments):
                resolved_comment = self._resolve_comment_position(
                    comment, diffs_by_file
                )
                if not resolved_comment:
                    unanchored.append(comment)
                    logger.warning(
                        "Could not resolve comment to a valid diff line — "
                        "folding into summary",
                        index=i,
                        file=comment.file,
                        new_line=comment.new_line,
                    )
                    continue

                logger.info(
                    "Creating draft note",
                    index=i,
                    file=resolved_comment.file,
                    new_line=resolved_comment.new_line,
                    old_line=resolved_comment.old_line,
                )
                try:
                    draft_note_ids.append(
                        await self._create_draft_note(
                            project_id, merge_request_iid, diff_refs, resolved_comment
                        )
                    )
                # Deliberately resilient: a comment that fails to post (e.g. a stale
                # diff line) is set aside rather than sinking the review, and folded
                # into the summary below so it's never silently lost.
                except Exception as e:  # pylint: disable=exception-swallowing-in-tool
                    unanchored.append(resolved_comment)
                    logger.warning(
                        "Failed to create draft note — folding into summary",
                        index=i,
                        file=resolved_comment.file,
                        new_line=resolved_comment.new_line,
                        error=str(e),
                    )

        # Last-resort safety net: any finding that could not be posted inline is folded
        # into the summary (forced internal, since it carries finding detail) so the
        # developer sees it and the summary never overstates what was posted inline.
        posted_count = len(draft_note_ids)
        failed_count = len(unanchored)
        if unanchored:
            summary = self._append_unanchored_findings(summary, unanchored)
            summary_internal = True

        # Step 3: Bulk publish + summary + verdict
        logger.info(
            "Calling bulk_publish",
            verdict=verdict,
            has_summary=bool(summary),
            num_comments=posted_count,
        )
        await self._bulk_publish(
            project_id,
            merge_request_iid,
            draft_note_ids,
            verdict,
            summary,
            summary_internal,
        )

        return self._build_response(
            merge_request_iid,
            posted_count,
            failed_count,
            verdict,
            summary,
            summary_internal,
        )

    async def _is_public_project(self, project_id: int) -> bool:
        """Check if the project is public.

        Fails secure: if visibility can't be determined (API error, timeout, etc.)
        we assume the project is public so findings stay in the internal-only note
        rather than being disclosed as public inline comments.
        """
        path = f"/api/v4/projects/{project_id}"
        try:
            response = await self.gitlab_client.aget(path, parse_json=False)
            body = self._process_http_response("fetch project", response, logger)
            project_data = json.loads(body)
            return project_data.get("visibility") == "public"
        except Exception as e:
            logger.error(
                "Could not determine project visibility — failing secure (assuming public)",
                project_id=project_id,
                error=str(e),
            )
            return True

    def _build_public_project_summary(
        self,
        comments: list[MrReviewComment],
        existing_summary: Optional[str],
        title: Optional[str] = None,
    ) -> str:
        """Build a combined summary with inline findings for public projects.

        Since DiffNote comments cannot be internal/confidential, on public projects all
        inline comments are folded into the internal summary note instead. `title` is
        the caller-supplied heading placed above the folded comments; it defaults to a
        neutral heading so the tool carries no domain-specific wording.
        """
        heading = title or (
            "**Inline findings** (folded into this internal note because the project is public)"
        )
        findings_section = f"{heading}\n\n"
        for i, c in enumerate(comments, 1):
            line_ref = ""
            if c.new_line:
                line_ref = f":`{c.new_line}`"
            label = self._finding_label(c, i)
            location = f"{self._inline_code(c.file)}{line_ref}"
            findings_section += (
                f"{label} {location}\n\n{self._comment_body(c)}\n\n---\n\n"
            )

        if existing_summary:
            return (
                self._fix_newlines(existing_summary) + "\n\n---\n\n" + findings_section
            )
        return findings_section

    def _append_unanchored_findings(
        self,
        existing_summary: Optional[str],
        comments: list[MrReviewComment],
    ) -> str:
        """Fold findings that could not be posted inline into the summary note.

        A finding whose line cannot be anchored in the diff (e.g. the model reported a line that isn't in the diff and
        no target_code matched) or whose draft note failed to post would otherwise be silently dropped while the summary
        still claimed it. Listing it here keeps the published review honest and gives the developer the file/line/body
        so they can still act on it.
        """
        heading = (
            "**⚠️ Findings that could not be anchored to a specific diff line**\n\n"
            "The following finding(s) could not be attached as inline comments "
            "(the referenced line was not found in the diff). They are listed here so "
            "they are not lost — please review them against the code directly:"
        )
        section = f"{heading}\n\n"
        for i, c in enumerate(comments, 1):
            location = c.file
            if c.new_line:
                location += f":{c.new_line}"
            code = ""
            if c.target_code:
                fence = "`" * max(3, self._longest_backtick_run(c.target_code) + 1)
                code = f"\n\n{fence}\n{c.target_code}\n{fence}"
            label = self._finding_label(c, i)
            heading_line = f"{label} {self._inline_code(location)}{code}"
            section += f"{heading_line}\n\n{self._comment_body(c)}\n\n---\n\n"

        if existing_summary:
            return self._fix_newlines(existing_summary) + "\n\n---\n\n" + section
        return section

    async def _fetch_mr_data(self, project_id: int, merge_request_iid: int) -> dict:
        """Fetch MR metadata including diff_refs."""
        path = f"/api/v4/projects/{project_id}/merge_requests/{merge_request_iid}"
        response = await self.gitlab_client.aget(path, parse_json=False)
        body = self._process_http_response("fetch merge request", response, logger)
        return json.loads(body)

    async def _fetch_diffs_by_file(
        self, project_id: int, merge_request_iid: int
    ) -> dict[str, list[DiffLine]]:
        """Fetch MR diffs and parse them into DiffLine objects keyed by file path."""
        path = f"/api/v4/projects/{project_id}/merge_requests/{merge_request_iid}/diffs"
        # gitlab-org/gitlab#604316: paginate so anchoring sees the SAME file set the
        # review did — a plain GET returns only GitLab's default_per_page (20) files,
        # so findings on files 21+ fail to anchor and fall back to the summary.
        # Mirrors code_review.py::_fetch_mr_diffs, which already paginates.
        per_page = 100
        diffs_data = await self._paginate_get(
            path, per_page=per_page, max_pages=(MAX_REVIEW_FILES // per_page) + 1
        )
        if len(diffs_data) > MAX_REVIEW_FILES:
            logger.warning(
                "MR exceeds MAX_REVIEW_FILES; anchoring only the first files",
                total_files=len(diffs_data),
                max_review_files=MAX_REVIEW_FILES,
            )
            diffs_data = diffs_data[:MAX_REVIEW_FILES]

        result: dict[str, list[DiffLine]] = {}
        for diff in diffs_data:
            file_path = diff.get("new_path") or diff.get("old_path")
            raw_diff = diff.get("diff", "")
            if file_path and raw_diff:
                result[file_path] = parse_diff_lines(raw_diff)

        return result

    def _resolve_comment_position(
        self,
        comment: MrReviewComment,
        diffs_by_file: dict[str, list[DiffLine]],
    ) -> Optional[MrReviewComment]:
        """Resolve a comment to the correct diff line, correcting line numbers if needed."""
        diff_lines = diffs_by_file.get(comment.file)
        if not diff_lines:
            logger.warning("File not found in diffs", file=comment.file)
            return None

        matched_line = match_comment_to_diff_line(comment, diff_lines)
        if not matched_line:
            return None

        if (
            matched_line.new_line == comment.new_line
            and matched_line.old_line == comment.old_line
        ):
            return comment

        logger.info(
            "Line matching corrected position",
            file=comment.file,
            original_new_line=comment.new_line,
            resolved_new_line=matched_line.new_line,
            original_old_line=comment.old_line,
            resolved_old_line=matched_line.old_line,
        )

        return comment.model_copy(
            update={
                "new_line": matched_line.new_line,
                "old_line": matched_line.old_line,
            }
        )

    async def _create_draft_note(
        self,
        project_id: int,
        merge_request_iid: int,
        diff_refs: dict,
        comment: MrReviewComment,
    ) -> int:
        """Create a single draft note for an inline comment and return its ID."""
        body = f"{self._finding_label(comment, 1)}\n\n{self._comment_body(comment)}"
        if comment.suggestion:
            body += f"\n\n```suggestion:-0+0\n{comment.suggestion}\n```"

        position: dict[str, Any] = {
            "position_type": "text",
            "base_sha": diff_refs["base_sha"],
            "start_sha": diff_refs["start_sha"],
            "head_sha": diff_refs["head_sha"],
            "new_path": comment.file,
            "old_path": comment.file,
        }
        if comment.new_line is not None:
            position["new_line"] = comment.new_line
        if comment.old_line is not None:
            position["old_line"] = comment.old_line

        payload: dict[str, Any] = {
            "note": body,
            "position": position,
        }

        path = f"/api/v4/projects/{project_id}/merge_requests/{merge_request_iid}/draft_notes"
        response = await self.gitlab_client.apost(path=path, body=json.dumps(payload))
        draft_note = self._process_http_response("create draft note", response, logger)
        return draft_note["id"]

    @staticmethod
    def _finding_label(comment: MrReviewComment, fallback_number: int) -> str:
        """The finding ID the summary table refers to, such as **F1**.

        F-prefixed so GitLab Markdown does not turn it into an issue reference, as with #1.
        """
        return f"**F{comment.finding_number or fallback_number}**"

    @classmethod
    def _comment_body(cls, comment: MrReviewComment) -> str:
        """The comment body with each bare [CWE-<n>] linked to its cwe.mitre.org page.

        The brackets are escaped inside the link text so the rendered link keeps them.
        """
        return _BARE_CWE_REFERENCE.sub(
            r"[\\[CWE-\1\\]](https://cwe.mitre.org/data/definitions/\1.html)",
            cls._fix_newlines(comment.body),
        )

    @staticmethod
    def _longest_backtick_run(text: str) -> int:
        return max((len(run) for run in re.findall(r"`+", text)), default=0)

    @classmethod
    def _inline_code(cls, text: str) -> str:
        """Render text as a single-line inline code span.

        Control and line-separator characters become spaces so the text stays on one line, a literal backslash-n gets a
        zero-width space so `_fix_newlines` keeps it as text, and the delimiter is longer than any backtick run inside
        the text.
        """
        text = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", text)
        text = text.replace("\\n", "\\\u200bn")
        if "`" not in text:
            return f"`{text}`"
        fence = "`" * (cls._longest_backtick_run(text) + 1)
        return f"{fence} {text} {fence}"

    @staticmethod
    def _fix_newlines(text: str) -> str:
        """Fix literal \\n sequences that LLMs sometimes produce instead of actual newlines."""
        return text.replace("\\n", "\n")

    async def _post_clean_run_note(
        self,
        project_id: int,
        merge_request_iid: int,
        summary: str,
        summary_internal: bool,
    ) -> str:
        """Post a plain note and ask GitLab to remove the flow's own bot as reviewer when possible.

        It first submits `reviewed` with no note, as a clean review always did: that clears
        any earlier requested-changes merge block, which removing the reviewer would not.
        The reviewer to remove is the flow's own service account, read from the flow inputs
        and never from the model or the note's author, which GitLab may set to the human who
        started the session.
        """
        await self._bulk_publish(
            project_id,
            merge_request_iid,
            draft_note_ids=[],
            verdict="reviewed",
            summary=None,
            summary_internal=summary_internal,
        )
        response = await self.gitlab_client.apost(
            path=f"/api/v4/projects/{project_id}/merge_requests/{merge_request_iid}/notes",
            body=json.dumps(
                {"body": self._fix_newlines(summary), "internal": summary_internal}
            ),
            parse_json=False,
        )
        self._process_http_response("post summary note", response, logger)

        outcome = "kept as reviewer with verdict: reviewed"
        if supports_set_reviewers_mutation():
            try:
                username = await self._own_reviewer_username(
                    project_id, merge_request_iid
                )
                if username and await self._remove_reviewer(
                    project_id, merge_request_iid, username
                ):
                    # "requested": the mutation can succeed without changing anything
                    # (e.g. missing permission), so no errors is not proof of removal.
                    outcome = f"requested removal of {username} from reviewers"
            except Exception as e:
                logger.warning(
                    "Reviewer removal failed",
                    project_id=project_id,
                    merge_request_iid=merge_request_iid,
                    error=str(e),
                )

        kind = "internal" if summary_internal else "public"
        return json.dumps(
            {
                "status": "success",
                "message": f"Clean review on MR !{merge_request_iid}: "
                f"{kind} summary note posted, {outcome}",
            }
        )

    def _flow_service_account_name(self) -> Optional[str]:
        """The flow's `service_account_name` input, or None when the flow did not receive one."""
        flow_inputs = (self.metadata or {}).get("flow_inputs") or {}
        name = (flow_inputs.get("agent_platform_standard_context") or {}).get(
            "service_account_name"
        )
        return name if isinstance(name, str) and name else None

    async def _own_reviewer_username(
        self, project_id: int, merge_request_iid: int
    ) -> Optional[str]:
        """Return the flow's service account when it is safe to remove it from the reviewers, otherwise None.

        Safe means the account is a current reviewer of the MR and the users API marks it as a bot, so this never
        removes a human whatever the flow input holds.
        """
        username = self._flow_service_account_name()
        if not username:
            return None

        mr_data = await self._fetch_mr_data(project_id, merge_request_iid)
        reviewer = next(
            (
                r
                for r in mr_data.get("reviewers") or []
                if (r.get("username") or "").casefold() == username.casefold()
                and r.get("id") is not None
            ),
            None,
        )
        if reviewer is None:
            return None

        # Only `GET /users/:id` returns `bot`; the list endpoint omits it for non-admin callers.
        response = await self.gitlab_client.aget(
            f"/api/v4/users/{reviewer['id']}", parse_json=False
        )
        user = json.loads(self._process_http_response("fetch user", response, logger))
        return username if user.get("bot") is True else None

    async def _remove_reviewer(
        self, project_id: int, merge_request_iid: int, username: str
    ) -> bool:
        project_path = await resolve_identifier_to_path(
            self.gitlab_client, str(project_id), "project"
        )
        result = await self.gitlab_client.graphql(
            SET_REVIEWERS_MUTATION,
            {
                "input": {
                    "projectPath": project_path,
                    "iid": str(merge_request_iid),
                    "reviewerUsernames": [username],
                    "operationMode": "REMOVE",
                }
            },
        )
        payload = (result or {}).get("mergeRequestSetReviewers")
        if payload is None or payload.get("errors"):
            logger.warning(
                "Reviewer removal failed",
                project_id=project_id,
                merge_request_iid=merge_request_iid,
                response=str(result)[:200],
            )
            return False
        return True

    async def _bulk_publish(
        self,
        project_id: int,
        merge_request_iid: int,
        draft_note_ids: list[int],
        verdict: Optional[str],
        summary: Optional[str],
        summary_internal: bool,
    ) -> None:
        """Publish the draft notes this review created, optionally setting verdict and posting summary.

        Under a composite identity the API user is the human who requested the review, so publishing without
        `ids` would also publish that human's own pending drafts. On GitLab with `ids` support, an empty list
        publishes none.

        The summary is posted as-is; the caller is responsible for any footer or
        disclaimer it wants to include in `summary`.
        """
        payload: dict[str, Any] = {"ids": draft_note_ids}
        if verdict:
            payload["reviewer_state"] = verdict
        if summary:
            payload["note"] = self._fix_newlines(summary)
            payload["internal"] = summary_internal

        path = f"/api/v4/projects/{project_id}/merge_requests/{merge_request_iid}/draft_notes/bulk_publish"
        response = await self.gitlab_client.apost(
            path=path,
            body=json.dumps(payload),
            parse_json=False,
        )
        self._process_http_response("bulk publish review", response, logger)

    def _build_response(
        self,
        merge_request_iid: int,
        comment_count: int,
        failed_count: int,
        verdict: Optional[str],
        summary: Optional[str],
        summary_internal: bool,
    ) -> str:
        parts = []
        if comment_count:
            parts.append(f"{comment_count} inline comment(s) posted")
        if failed_count:
            parts.append(f"{failed_count} inline comment(s) could not be posted")
        if verdict:
            parts.append(f"verdict: {verdict}")
        if summary:
            kind = "internal" if summary_internal else "public"
            parts.append(f"{kind} summary note posted")

        detail = ", ".join(parts) if parts else "no actions taken"
        return json.dumps(
            {
                "status": "success",
                "message": f"Review submitted on MR !{merge_request_iid}: {detail}",
            }
        )

    def format_display_message(
        self, args: SubmitMrReviewInput, _tool_response: Any = None
    ) -> str:
        return (
            f"Submit review to merge request !{args.merge_request_iid} "
            f"in project {args.project_id}"
        )
