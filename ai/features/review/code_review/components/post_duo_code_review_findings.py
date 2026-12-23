"""Deterministic publish step for the code review flows.

Takes the reviewer's structured findings straight from its schema-validated final answer, applies the confidence gate,
orders and counts, composes the summary, and posts the findings as JSON. No finding passes through a model after the
reviewer writes it, so a line number cannot be recomputed and a finding cannot be reworded on the way to the reader.
The confidence gate is the one deliberate drop: logged and counted, never silent.

A review of a local checkout has no merge request to post to. On that surface the step applies the same gate and
order and returns the finalized review to the client instead.
"""

import json
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional, Type

import structlog
from langchain_core.tools import InjectedToolArg, ToolException
from pydantic import BaseModel, Field

from ai.features.review.code_review.components.findings import (
    SEVERITY_ORDER,
    build_review_payload,
    build_summary,
    describe_finalized_review,
    finalize_findings,
    render_previous_findings,
    resolved_discussion_ids,
    select_findings,
    severity_counts,
)
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.tool_output_manager import TruncationConfig
from duo_workflow_service.workflows.type_definitions import MAX_MESSAGE_SIZE

logger = structlog.stdlib.get_logger(__name__)

__all__ = [
    "SEVERITY_ORDER",
    "PostDuoCodeReviewFindings",
    "PostDuoCodeReviewFindingsInput",
    "build_summary",
    "coverage_notice",
    "render_previous_findings",
    "select_findings",
    "truncation_notice",
]


class PostDuoCodeReviewFindingsInput(BaseModel):
    """Input schema for posting Duo Code Review from the reviewer's structured findings."""

    # A session with no linked project sets this to None, and a checkout review does not need one.
    project_id: Optional[int] = Field(
        default=None,
        description="The project ID. Required unless the surface is 'checkout'.",
    )
    # Nullable rather than defaulted: a flow input that is absent resolves to None.
    surface: Annotated[
        Optional[Literal["merge_request", "checkout"]], InjectedToolArg
    ] = Field(
        default=None,
        description=(
            "Where the change under review lives. 'checkout' returns the finalized review "
            "instead of posting it; 'merge_request', or no value at all, posts it to the "
            "merge request."
        ),
    )
    merge_request_iid: Optional[int] = Field(
        default=None,
        description="The merge request IID. Required unless the surface is 'checkout'.",
    )
    findings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "The reviewer's `findings` array. Each item has file, new_line, "
            "target_code, severity, category, message, confidence, and optional "
            "old_line, end_line, suggestion, and custom_instruction_ref."
        ),
    )
    summary: Optional[str] = Field(
        default=None,
        description=(
            "The reviewer's own narrative recap, carried into the published summary "
            "verbatim. Counts and the per-severity breakdown are computed from the "
            "findings regardless of what it claims."
        ),
    )
    previous_findings: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description=(
            "The reviewer's `previous_findings` array from a re-review. Each item "
            "has file, status (fixed, verified, partially_fixed, still_outstanding, disputed), "
            "note and optional discussion_id. Rendered as a list only when something still "
            "needs attention."
        ),
    )
    existing_discussions: Optional[Any] = Field(
        default=None,
        description=(
            "The `list_mr_discussions` output the reviewer reconciled against. Fixed and "
            "verified findings on threads it marks resolved are left out of the list; "
            "findings that still need attention stay listed."
        ),
    )
    min_confidence: int = Field(
        default=0,
        description=(
            "Publish only findings whose `confidence` is at least this value; 0 "
            "publishes everything. Reviewers score 0-10 and the value is not "
            "clamped, so a misconfigured threshold stays visible instead of being "
            "silently rewritten into a working one."
        ),
    )
    review_truncation: Optional[Any] = Field(
        default=None,
        description=(
            "The `detect_review_context_truncation` result. When the context was "
            "truncated, a fixed line at the top of the summary says so."
        ),
    )
    review_coverage: Optional[Any] = Field(
        default=None,
        description=(
            "The `get_review_file_diff` coverage report. When the reviewer did not read "
            "every changed file, the top of the summary names the files it left out."
        ),
    )


def truncation_notice(
    review_truncation: Optional[Any], subject: str = "merge request"
) -> Optional[str]:
    """The line that opens the summary when the reviewer saw only part of the change under review.

    Written here rather than by the reviewer, so it appears on every truncated review whatever the reviewer concluded.
    It carries no percentage on purpose: the share of the review context kept is not the share of the diff reviewed.
    """
    if not isinstance(review_truncation, dict) or not review_truncation.get(
        "truncated"
    ):
        return None

    return (
        f"**This {subject} is too large for a full review. "
        f"Ask another reviewer to review this {subject}.**"
    )


def coverage_notice(review_coverage: Optional[Any]) -> Optional[str]:
    """The lines that open the summary when the reviewer did not read every changed file.

    Written here from the diff tool's own count, so a partial review says so whatever the reviewer concluded.
    """
    if not isinstance(review_coverage, dict) or not review_coverage.get("partial"):
        return None

    unread = [str(path) for path in review_coverage.get("unread_files") or []]
    count = review_coverage.get("unread_count") or len(unread)
    listed = [f"- {_code_span(path)}" for path in unread]
    if count > len(unread):
        listed.append(f"- and {count - len(unread)} more")
    files = "\n".join(listed)
    return (
        f"**This review did not cover {count} of the {review_coverage.get('total_files')} changed files. "
        f"Ask another reviewer to review them:**\n\n{files}"
    )


def _code_span(text: str) -> str:
    # A path may hold a backtick, which would end a one-backtick span early.
    return f"`` {text} ``" if "`" in text else f"`{text}`"


class PostDuoCodeReviewFindings(DuoBaseTool):
    """Post a Duo Code Review from the reviewer's structured findings.

    Selects, orders, summarises and renders in code (no LLM) so that no finding can be dropped or reworded at publish
    time except by the counted confidence gate, then posts the review to the merge request. On the checkout surface it
    returns the finalized review instead.
    """

    trust_level: ToolTrustLevel = ToolTrustLevel.TRUSTED_INTERNAL
    # The default budget would collapse a large returned review into a string the client cannot parse.
    truncation_config: TruncationConfig = Field(
        default_factory=lambda: TruncationConfig(
            max_bytes=MAX_MESSAGE_SIZE, truncated_size=MAX_MESSAGE_SIZE // 2
        )
    )

    name: str = "post_duo_code_review_findings"
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset(
        {"code_review", "standard_code_review"}
    )
    description: str = (
        "Post a Duo Code Review to a merge request from structured findings. "
        "Applies the confidence gate, orders by severity, composes the summary and "
        "renders the review comments deterministically."
    )
    args_schema: Type[BaseModel] = PostDuoCodeReviewFindingsInput

    async def _execute(
        self,
        project_id: Optional[int] = None,
        merge_request_iid: Optional[int] = None,
        findings: Optional[List[Dict[str, Any]]] = None,
        summary: Optional[str] = None,
        previous_findings: Optional[List[Dict[str, Any]]] = None,
        existing_discussions: Optional[Any] = None,
        min_confidence: int = 0,
        review_truncation: Optional[Any] = None,
        surface: Optional[str] = None,
        review_coverage: Optional[Any] = None,
        **kwargs: Any,
    ) -> str | Dict[str, Any]:
        if surface == "checkout":
            return self._finalize_checkout_review(
                findings or [], summary, min_confidence, review_truncation
            )
        if merge_request_iid is None:
            raise ToolException(
                "merge_request_iid is required to post a review to a merge request"
            )
        if project_id is None:
            raise ToolException(
                "project_id is required to post a review to a merge request"
            )

        published, suppressed = select_findings(findings or [], min_confidence)
        notice = truncation_notice(review_truncation) or coverage_notice(
            review_coverage
        )
        summary_text = build_summary(published, summary, notice)
        previous = render_previous_findings(
            previous_findings or [], resolved_discussion_ids(existing_discussions)
        )
        # With no new comments, Rails displays the outstanding list instead of the summary.
        if previous and not published and notice:
            previous = f"{previous}\n\n{notice}"

        logger.info(
            "Publishing code review findings",
            published=len(published),
            suppressed_below_threshold=suppressed,
            min_confidence=min_confidence,
            **severity_counts(published),
        )

        payload = build_review_payload(published, summary_text, previous)
        response = await self._post_review(project_id, merge_request_iid, payload)
        return self._format_response(
            response, merge_request_iid, len(published), suppressed
        )

    def _finalize_checkout_review(
        self,
        findings: List[Dict[str, Any]],
        summary: Optional[str],
        min_confidence: int,
        review_truncation: Optional[Any],
    ) -> Dict[str, Any]:
        review = finalize_findings(
            findings,
            summary,
            min_confidence,
            truncation_notice(review_truncation, subject="change"),
        )
        logger.info(
            "Returning code review findings",
            published=review["published"],
            suppressed_below_threshold=review["suppressed_below_threshold"],
            min_confidence=min_confidence,
            **review["counts"],
        )
        return review

    async def _post_review(
        self, project_id: int, merge_request_iid: int, payload: Dict[str, Any]
    ) -> dict:
        """Post review to GitLab API.

        The endpoint's `review_output` carries either the legacy review XML or, for this flow, the findings document
        as a JSON string; it picks the parser from the payload.
        """
        request_body = {
            "project_id": project_id,
            "merge_request_iid": merge_request_iid,
            "review_output": json.dumps(payload),
            "workflow_id": self.workflow_id,
        }
        response = await self.gitlab_client.apost(
            path="/api/v4/ai/duo_workflows/code_review/add_comments",
            body=json.dumps(request_body),
            parse_json=False,
        )

        try:
            return json.loads(response.body)
        except (TypeError, ValueError) as error:
            raise ToolException(
                f"Failed to post review: unreadable response from the review endpoint "
                f"(status {response.status_code}): {response.body!r}"
            ) from error

    def _format_response(
        self, response: dict, merge_request_iid: int, published: int, suppressed: int
    ) -> str:
        """Format API response as JSON string."""
        if response.get("message") == "Comments added successfully":
            return json.dumps(
                {
                    "status": "success",
                    "message": f"Review posted to MR !{merge_request_iid}",
                    "published": published,
                    "suppressed_below_threshold": suppressed,
                }
            )
        raise ToolException(f"Failed to post review: {response}")

    def format_display_message(
        self, args: PostDuoCodeReviewFindingsInput, tool_response: Any = None
    ) -> str:
        """Format a user-friendly display message."""
        if args.surface == "checkout":
            return describe_finalized_review(tool_response, args.min_confidence)
        return (
            f"Post Duo Code Review to merge request !{args.merge_request_iid} "
            f"in project {args.project_id}"
        )
