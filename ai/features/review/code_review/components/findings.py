"""What happens to the reviewer's findings after it writes them, shared by every terminal step.

The code review flows end in pure code: the confidence gate, severity ordering, per-severity counts, the
summary and the custom-instruction attribution are all decided here, never by a model. Posting to a merge request and
returning the result to a local session are two terminal steps over this one module, so the operating point set by
`min_confidence` is the same wherever the review runs.
"""

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

import structlog

logger = structlog.stdlib.get_logger(__name__)

__all__ = [
    "NEEDS_ATTENTION",
    "PREVIOUS_FINDING_LABELS",
    "PREVIOUS_FINDING_ORDER",
    "SEVERITY_ORDER",
    "anchor_fields",
    "attribute_message",
    "build_review_payload",
    "build_summary",
    "describe_finalized_review",
    "finalize_findings",
    "render_posted_finding",
    "render_previous_findings",
    "render_structured_finding",
    "resolved_discussion_ids",
    "select_findings",
    "severity_counts",
]

# Also the publish order: the most serious comment is posted first.
SEVERITY_ORDER: tuple[str, ...] = ("critical", "major", "minor")

_ANCHOR_KEYS = ("old_line", "suggestion", "end_line")

# The reviewer sometimes double-escapes newlines in its JSON summary, which posts a literal `\n` between bullets.
_ESCAPED_BULLET_BREAK = re.compile(r"(?:\\n)+(?=- )")


def _severity_rank(severity: Any) -> int:
    try:
        return SEVERITY_ORDER.index(severity)
    except ValueError:
        return len(SEVERITY_ORDER)


def select_findings(
    findings: List[Dict[str, Any]], min_confidence: int = 0
) -> tuple[List[Dict[str, Any]], int]:
    """Choose and order the findings that will be published.

    Drops a finding below `min_confidence` (only when it carries a score, so a schema slip degrades to publishing)
    and logs the drop. The survivors are ordered by severity, reviewer order within a severity, so the same input
    always publishes in the same order.

    Returns:
        The publishable findings and the number suppressed by the confidence gate.
    """
    kept: List[Dict[str, Any]] = []
    suppressed = 0
    for finding in findings:
        confidence = finding.get("confidence")
        if (
            min_confidence > 0
            and confidence is not None
            and confidence < min_confidence
        ):
            suppressed += 1
            logger.info(
                "Suppressing finding below confidence threshold",
                file=finding.get("file"),
                new_line=finding.get("new_line"),
                severity=finding.get("severity"),
                category=finding.get("category"),
                confidence=confidence,
                threshold=min_confidence,
            )
            continue
        kept.append(finding)

    return sorted(kept, key=lambda f: _severity_rank(f.get("severity"))), suppressed


def severity_counts(findings: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count findings per known severity; unknown severities are not counted here."""
    counts = Counter(f.get("severity") for f in findings)
    return {severity: counts[severity] for severity in SEVERITY_ORDER}


def _clean_narrative(narrative: Optional[str]) -> str:
    """Strip the reviewer's stray tool-call tags from the end, then repair escaped bullet breaks."""
    text = (narrative or "").strip()
    while text.endswith(("</summary>", "</invoke>")):
        text = text[: text.rindex("</")].rstrip()
    return _ESCAPED_BULLET_BREAK.sub(lambda m: m.group().replace("\\n", "\n"), text)


def build_summary(
    findings: List[Dict[str, Any]],
    narrative: Optional[str],
    notice: Optional[str] = None,
) -> str:
    """Compose the reader-facing overview: the reviewer's narrative.

    The narrative is the reviewer's own judgment, carried verbatim apart from stripping trailing tool-call markup and
    repairing escaped bullet breaks. The merge request page lists the findings from the posted comments, so the
    overview leaves them out; computed counts stand in only when the reviewer wrote no narrative. A `notice` opens the
    overview, ahead of whatever the reviewer wrote.
    """
    overview = _clean_narrative(narrative) or _count_overview(findings)
    return f"{notice}\n\n{overview}" if notice else overview


def _count_overview(findings: List[Dict[str, Any]]) -> str:
    if not findings:
        return "No issues were raised in this review."

    counts = Counter(f.get("severity") for f in findings)
    parts = [
        f"{counts[severity]} {severity}"
        for severity in SEVERITY_ORDER
        if counts[severity]
    ]
    total = len(findings)
    file_count = len({f.get("file") for f in findings})
    breakdown = f" ({', '.join(parts)})" if parts else ""
    return (
        f"{total} finding{'s' if total != 1 else ''}{breakdown} across "
        f"{file_count} file{'s' if file_count != 1 else ''}."
    )


# Also the render order: what the author fixed first, what still needs them last.
PREVIOUS_FINDING_ORDER: tuple[str, ...] = (
    "fixed",
    "verified",
    "partially_fixed",
    "still_outstanding",
)
PREVIOUS_FINDING_LABELS = {
    "fixed": "Fixed",
    "verified": "Verified",
    "partially_fixed": "Partially fixed",
    "still_outstanding": "Still outstanding",
}
NEEDS_ATTENTION = {"partially_fixed", "still_outstanding"}
HIDDEN = {"disputed"}


def _previous_finding_rank(status: Any) -> int:
    try:
        return PREVIOUS_FINDING_ORDER.index(status)
    except ValueError:
        return len(PREVIOUS_FINDING_ORDER)


def resolved_discussion_ids(existing_discussions: object) -> Set[str]:
    """The IDs of resolved threads in the `list_mr_discussions` output the reviewer was given.

    Accepts the tool's JSON string or an already-parsed list. Unreadable input yields no IDs, so every item stays listed
    rather than the step failing a finished review.
    """
    discussions = existing_discussions
    if isinstance(discussions, str):
        try:
            discussions = json.loads(discussions)
        except ValueError:
            logger.warning(
                "Could not parse existing discussions; listing every previous finding"
            )
            return set()

    if not isinstance(discussions, list):
        return set()

    return {
        str(d["discussion_id"])
        for d in discussions
        if isinstance(d, dict) and d.get("resolved") and d.get("discussion_id")
    }


def render_previous_findings(
    items: List[Dict[str, Any]], resolved_ids: Optional[Set[str]] = None
) -> Optional[str]:
    """Render the reviewer's reconciliation of earlier threads as a status-first bullet list.

    Returns `None` unless at least one thread still needs the author's attention: a list made only of fixed and
    verified items reads as if there were something left to do, so a re-review that closed everything is published as
    a clean review instead.

    Settled items on threads in `resolved_ids` are left out, as repeating them on every re-review buries what changed.
    A closing line counts them so the list is not read as complete. Items that still need attention stay listed even
    when their thread is resolved: resolving a thread is not a fix, and dropping them would publish a clean review.
    """
    resolved_ids = resolved_ids or set()
    visible = [item for item in items if item.get("status") not in HIDDEN]
    items = [
        item
        for item in visible
        if str(item.get("discussion_id")) not in resolved_ids
        or item.get("status") in NEEDS_ATTENTION
    ]
    if not any(item.get("status") in NEEDS_ATTENTION for item in items):
        return None

    ordered = sorted(items, key=lambda item: _previous_finding_rank(item.get("status")))
    lines = []
    for item in ordered:
        status = str(item.get("status"))
        label = PREVIOUS_FINDING_LABELS.get(status, status)
        lines.append(f"- **{label}:** `{item.get('file')}`: {item.get('note')}")

    omitted = len(visible) - len(items)
    if omitted == 1:
        lines.append("\n1 resolved thread is not listed.")
    elif omitted:
        lines.append(f"\n{omitted} resolved threads are not listed.")
    return "\n".join(lines)


def attribute_message(finding: Dict[str, Any]) -> str:
    """Prefix the message with its custom-instruction attribution, when the finding enforces one.

    The reviewer schema tells the model NOT to write the attribution itself because it renders here, so the reader knows
    upfront the comment enforces their own rule and the comment is never attributed twice.
    """
    message = str(finding.get("message", ""))
    if finding.get("custom_instruction_ref"):
        # Wording is matched verbatim by the monolith's CUSTOM_INSTRUCTIONS_REGEXP,
        # which counts attributed comments, and by the current flow's own output.
        message = (
            "According to custom instructions in "
            f"'{finding['custom_instruction_ref']}': {message}"
        )
    return message


def anchor_fields(finding: Dict[str, Any]) -> Dict[str, Any]:
    """The optional anchor fields worth carrying, under the rules the review endpoint anchors with."""
    anchors: Dict[str, Any] = {}
    if finding.get("old_line"):
        anchors["old_line"] = finding["old_line"]
    # An empty suggestion renders as a one-click patch that deletes the line, and the
    # reviewer is told to omit the field rather than empty it, so treat it as a slip.
    if finding.get("suggestion"):
        anchors["suggestion"] = finding["suggestion"]
        end_line = finding.get("end_line")
        new_line = finding.get("new_line")
        if (
            isinstance(end_line, int)
            and isinstance(new_line, int)
            and end_line > new_line
        ):
            anchors["end_line"] = end_line
    return anchors


def render_posted_finding(finding: Dict[str, Any]) -> Dict[str, Any]:
    """Shape one finding for the review endpoint: only what it anchors, renders or counts with.

    The message carries no severity header: the monolith stores severity and category and shows them on the comment.
    """
    return {
        "file": finding.get("file", ""),
        "new_line": finding.get("new_line"),
        "message": attribute_message(finding),
        "target_code": finding.get("target_code", ""),
        "severity": finding.get("severity"),
        "category": finding.get("category"),
        "confidence": finding.get("confidence"),
        **anchor_fields(finding),
    }


def render_structured_finding(finding: Dict[str, Any]) -> Dict[str, Any]:
    """Shape one finding for a client that renders it: every schema field, the message attributed.

    Severity and category stay structured fields, so a client groups and labels without parsing prose. The anchor
    rules are the posting path's, so the two payloads agree on where a finding points.
    """
    rendered = {k: v for k, v in finding.items() if k not in _ANCHOR_KEYS}
    rendered["message"] = attribute_message(finding)
    rendered.update(anchor_fields(finding))
    return rendered


def finalize_findings(
    findings: List[Dict[str, Any]],
    narrative: Optional[str],
    min_confidence: int = 0,
    notice: Optional[str] = None,
) -> Dict[str, Any]:
    """Gate, order, count and summarise the findings for a client that renders them itself.

    The mapping is a contract with that client, so every terminal step that returns a review instead of posting it
    builds it here.
    """
    published, suppressed = select_findings(findings, min_confidence)
    return {
        "findings": [render_structured_finding(f) for f in published],
        "summary": build_summary(published, narrative, notice),
        "counts": severity_counts(published),
        "published": len(published),
        "suppressed_below_threshold": suppressed,
        "min_confidence": min_confidence,
    }


def describe_finalized_review(review: Any, min_confidence: int) -> str:
    """One line for the session log saying what a finalized review holds, or that it is still to come."""
    if not isinstance(review, dict):
        return "Finalize the review findings"

    published = review.get("published", 0)
    counts = review.get("counts") or {}
    breakdown = ", ".join(
        f"{counts[severity]} {severity}"
        for severity in SEVERITY_ORDER
        if counts.get(severity)
    )
    message = f"Review finished: {published} finding{'s' if published != 1 else ''}"
    if breakdown:
        message += f" ({breakdown})"
    suppressed = review.get("suppressed_below_threshold", 0)
    if suppressed:
        message += (
            f", {suppressed} suppressed below confidence "
            f"{review.get('min_confidence', min_confidence)}"
        )
    return message


def build_review_payload(
    findings: List[Dict[str, Any]],
    summary: str,
    previous_findings: Optional[str] = None,
) -> Dict[str, Any]:
    """Shape the selected findings into the JSON document the review endpoint parses.

    Only the fields the endpoint anchors, renders or counts with are sent. Custom-instruction attribution is decided
    here, where the message is rendered, so it lives in one place; code travels verbatim. Severity and category travel
    as fields so the endpoint can use them without parsing the message.

    A rendered previous-findings list joins the summary when there are comments to post. With none, it travels on its
    own so the endpoint can introduce it as the outcome of a re-review rather than as a clean first review.
    """
    payload: Dict[str, Any] = {
        "findings": [render_posted_finding(f) for f in findings],
        "summary": summary,
    }
    if previous_findings and findings:
        payload["summary"] = f"{summary}\n\n**Previous findings**\n{previous_findings}"
    elif previous_findings:
        payload["previous_findings"] = previous_findings
    return payload
