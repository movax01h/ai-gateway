"""Deterministic terminal step for a code review that has nowhere to post.

Everything ``post_duo_code_review_findings`` does except the posting: the confidence gate, severity ordering,
per-severity counts, the summary and the custom-instruction attribution, all in code. The result is returned as a
mapping so that a flow's state carries it structured: a DeterministicStepComponent stores the return value under
``context:<step>.tool_responses``, which makes ``context:<step>.tool_responses.findings`` and ``.summary``
addressable to routers, later steps and, through the checkpoint, to the client. Until ``flow.outputs`` binds them to
stable names, a client reads that path directly.

The result stays a mapping up to the transport limit (``MAX_MESSAGE_SIZE``) and collapses to a truncated string past
it. The default tool budget protects LLM context, which this result never enters, and the ``ui_chat_log`` copy of a
mapping is never truncated anyway, so a smaller budget would only corrupt the state copy while the wire still carried
the whole payload.
"""

from typing import Any, ClassVar, Dict, List, Optional, Type

import structlog
from pydantic import BaseModel, Field

from ai.features.review.code_review.components.findings import (
    describe_finalized_review,
    finalize_findings,
)
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.tool_output_manager import TruncationConfig
from duo_workflow_service.workflows.type_definitions import MAX_MESSAGE_SIZE

logger = structlog.stdlib.get_logger(__name__)

__all__ = ["FinalizeCodeReviewFindings", "FinalizeCodeReviewFindingsInput"]


class FinalizeCodeReviewFindingsInput(BaseModel):
    """Input schema for finalizing the reviewer's structured findings without posting them."""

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
            "The reviewer's own narrative recap, carried into the summary verbatim. "
            "Counts and the per-severity breakdown are computed from the findings "
            "regardless of what it claims."
        ),
    )
    min_confidence: int = Field(
        default=0,
        description=(
            "Keep only findings whose `confidence` is at least this value; 0 keeps "
            "everything. Reviewers score 0-10 and the value is not clamped, so a "
            "misconfigured threshold stays visible instead of being silently "
            "rewritten into a working one."
        ),
    )


class FinalizeCodeReviewFindings(DuoBaseTool):
    """Gate, order, count and summarise the reviewer's findings, and return them as the flow's result.

    Nothing is posted and nothing is read: the tool touches neither the GitLab API nor the executor, so the only
    thing it changes is the flow state it returns into.
    """

    trust_level: ToolTrustLevel = ToolTrustLevel.TRUSTED_INTERNAL
    truncation_config: TruncationConfig = Field(
        default_factory=lambda: TruncationConfig(
            max_bytes=MAX_MESSAGE_SIZE, truncated_size=MAX_MESSAGE_SIZE // 2
        )
    )

    name: str = "finalize_code_review_findings"
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset(
        {"standard_code_review"}
    )
    description: str = (
        "Finalize a code review from structured findings without posting it. "
        "Applies the confidence gate, orders by severity, computes per-severity "
        "counts, composes the summary and renders custom-instruction attribution "
        "deterministically, returning the result as structured data."
    )
    args_schema: Type[BaseModel] = FinalizeCodeReviewFindingsInput

    async def _execute(
        self,
        findings: Optional[List[Dict[str, Any]]] = None,
        summary: Optional[str] = None,
        min_confidence: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        review = finalize_findings(findings or [], summary, min_confidence)
        logger.info(
            "Finalizing code review findings",
            published=review["published"],
            suppressed_below_threshold=review["suppressed_below_threshold"],
            min_confidence=min_confidence,
            **review["counts"],
        )
        return review

    def format_display_message(
        self, args: FinalizeCodeReviewFindingsInput, tool_response: Any = None
    ) -> str:
        return describe_finalized_review(tool_response, args.min_confidence)
