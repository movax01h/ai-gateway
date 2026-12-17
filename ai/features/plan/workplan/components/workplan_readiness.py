"""Turn the review of a Workplan into its readiness score.

The workplan flow runs this tool as a deterministic step after the falsifier and the scorer. They judge the plan. This
tool judges nothing: it adds up the scorer's ratings, applies the cap for what blocks the plan, and writes the feedback
list, so the same review always gives the same score. The feedback ends with the plan's own assumptions, copied as the
planner wrote them, so the author finds everything to confirm in one place.

The tool also returns the comment that announces the plan: the planner's text, followed by the readiness level and what
the feedback has. It always returns a result. A plan with no review, or with a review it can't read, gets the planner's
comment unchanged and no score, so the steps after it still write and announce the plan. The one case it refuses is a
run with no plan at all, which has nothing to score, write or announce.

The result is a dict, so the steps after it can read its fields. Its `text` field is what the session shows for this
step: a dict without one is shown as `[dict omitted]`.

A flow that revises the plan once runs this tool twice, as one step. It routes on `next_step`: "revise" when the review
has a blocking point, and "publish" otherwise, also for a plan that is not scored. `revision_feedback` is what the
reviser gets:
every point of the review when one of them blocks, also the points the feedback has no room for, and nothing when
none blocks. It leaves out the plan's assumptions. On the second run
the flow also passes the reviser's answer and the review of its plan. The tool then scores the revised plan, and
`next_step` is "publish_revised" whatever the review says, so there is one revision. When the reviser returned no plan,
the first plan keeps its score and `next_step` is "publish".

A flow whose reviser can ask passes `reviser_can_ask`. When the reviser then answers `ask_question` with no plan, it
posted questions, and `next_step` is "ask": the flow pauses there, and nothing is written. The result is otherwise
the first plan's, so a flow without the input never gets "ask".

The result does not carry the plan or its tracks: a tool result is sanitised, and the plan must reach GitLab as it was
written. The flow has a write step for each plan, which reads it from the agent that wrote it, and `next_step` says
which one runs. The revised plan is the one when it has text, see `has_revised_plan`: the step that publishes the
tracks picks by the same rule. Every result has the same fields, and a field with nothing
to say is None. Flow state merges the result of a
second run into the first field by field, so a field that the second result left out would keep its first value.
"""

import re
from typing import (
    Any,
    ClassVar,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Type,
    Union,
)
from urllib.parse import urlsplit, urlunsplit

from langchain_core.tools import ToolException
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

__all__ = [
    "WorkplanReadinessVerdict",
    "WorkplanReadinessVerdictInput",
    "readiness_verdict",
]

# The anchors of the rubric. A rating between two of them has no definition, so it is not accepted.
Rating = Literal[0, 5, 10, 15, 20]
_READY_SCORE = 80
_INCOMPLETE_SCORE = 40
# A confirmed defect whose fix is known is one amendment away from a usable plan.
# One whose fix is not known is not a plan yet.
_CAP_RESOLUTION_KNOWN = 50
_CAP_RESOLUTION_UNKNOWN = 20
# Any other blocking item, and a defect the scorer could not settle but has evidence for: the plan is not ready
# until it is dealt with.
_CAP_BLOCKING = 75
# Each item that does not block takes this much off the highest score the plan can get, for up to three of them.
_NON_BLOCKING_ITEM_COST = 5
# With no blocking point the plan is ready, whatever the ratings add up to: points that do not block never take it
# below the ready band. Not when the scorer rates a dimension below this: the rubric calls it mostly failing or absent.
_FLOOR_NO_BLOCKING = _READY_SCORE
_FLOOR_MIN_RATING = 10
_MAX_SCORE = 100
# The feedback lists every blocking point. Points that do not block only fill the list up to this many in all.
_MAX_FEEDBACK_ITEMS = 3
_NO_DEFECT = "none"
# `## Assumptions`, also numbered (`## 6. Assumptions`), with a colon, in bold, or as a bold line with no `#`.
_ASSUMPTIONS_HEADING = re.compile(
    r"^(?:(#{1,6})[ \t]+)?(?:\d+[.)][ \t]+)?(\*\*)?Assumptions:?(?(2)\*\*):?[ \t]*$",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^(#{1,6})[ \t]")
_BOLD_LINE = re.compile(r"^\*\*[^*]+\*\*:?[ \t]*$")
# The marker of a code block, and what follows it on the line.
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_ASSUMPTIONS_LABEL = "**Assumptions**"
# `?show=readiness` on the URL of a work item opens its readiness details panel.
_WHERE_TO_READ = "To read them, open the readiness details panel."
_WHERE_TO_READ_LINKED = "To read them, open the [readiness details panel]({url})."
_SHOW_READINESS = "show=readiness"
_NO_REVIEW = "The plan was not reviewed."
_NO_PLAN = (
    "The planner returned no plan, so there is nothing to score, write or announce."
)

# The planner's schema does not require its comment. The author is not named: the tool does not know who it is.
_NO_ANNOUNCEMENT = "The Workplan is drafted."
_UNDESCRIBED_DEFECT = (
    "The review found a defect of class `{defect_class}` and did not describe it."
)

# The reviser reads a blocking point with no **Verify first** line as checked against the repository. This line
# stands in for the experiment the falsifier did not give, so that an unsettled point never reads as checked.
_NO_EXPERIMENT = (
    "The review named no experiment. Check whether the evidence shows the defect."
)

# What only a scored plan has. An unscored result returns them as None.
_SCORED_FIELDS = (
    "score",
    "uncapped_score",
    "capped",
    "verdict",
    "blocking_items",
    "revision_feedback",
    "feedback",
)

_VERDICT_READY = "plan is ready"
_VERDICT_NEEDS_REFINEMENT = "needs refinement"
_VERDICT_INCOMPLETE = "incomplete"
# The announcement names the readiness level of each verdict, not the score: the score stays in the widget.
_READINESS_LEVELS = {
    _VERDICT_READY: "High",
    _VERDICT_NEEDS_REFINEMENT: "Medium",
    _VERDICT_INCOMPLETE: "Low",
}
# Strings, because a router compares the text of the value with its route names.
_REVISE = "revise"
_PUBLISH = "publish"
_PUBLISH_REVISED = "publish_revised"
_ASK = "ask"
# The reviser's `decision` when it posted questions and stopped without a plan.
_ASK_QUESTION = "ask_question"
_ASKED = "The reviser asked about a point of the review. The run waits for the answers, and nothing is written yet."


class _ReviewModel(BaseModel):
    """What a reviewer returned.

    A field this tool doesn't read is ignored.
    """

    model_config = ConfigDict(extra="ignore")


class _Dimensions(_ReviewModel):
    coverage: Rating
    groundedness: Rating
    specificity: Rating
    feasibility: Rating
    completeness: Rating

    def total(self) -> int:
        return sum(self.model_dump().values())

    def lowest(self) -> int:
        return min(self.model_dump().values())


class _Claim(_ReviewModel):
    """The scorer's ruling on the falsifier's defect."""

    ruling: Literal["confirmed", "plausible", "refuted", "none"] = "none"
    evidence: str = ""
    resolution: str = ""


class _Item(_ReviewModel):
    text: str
    blocking: bool = False
    evidence: str = ""


class _Point(NamedTuple):
    """One entry of the feedback list: the problem, whether it blocks, and what to do about it and the evidence."""

    problem: str
    blocking: bool
    details: List[Tuple[str, str]]


class _Scorer(_ReviewModel):
    dimensions: _Dimensions
    claim: _Claim = Field(default_factory=_Claim)
    items: List[_Item] = Field(default_factory=list)


class _Falsifier(_ReviewModel):
    defect_class: str = _NO_DEFECT
    defect: str = ""
    falsification: str = ""


def _is_ruled(claim: _Claim, ruling: str) -> bool:
    """Say whether the scorer gave this ruling on the defect, with evidence.

    Without evidence a ruling of "confirmed" or "refuted" counts as plausible.
    """
    return claim.ruling == ruling and bool(claim.evidence.strip())


def _is_confirmed(claim: _Claim) -> bool:
    return _is_ruled(claim, "confirmed")


def _claim_point(falsifier: _Falsifier, claim: _Claim) -> Optional[_Point]:
    """Return the point for the falsifier's defect, when the scorer did not refute it.

    A confirmed defect blocks, and carries the scorer's fix, when it knows one, and its evidence. A defect the scorer
    could not settle carries the falsifier's experiment. Like an item, it blocks only with evidence: what the scorer
    read that points to the defect. A doubt with nothing behind it is listed for the author and does not hold the
    plan back. When it blocks and the falsifier gave no experiment, a fixed line stands in for the experiment: only a
    confirmed defect is a blocking point with no **Verify first** line.

    Only a ruling of "refuted" with evidence clears a defect. A scorer that answers "none" to a reported defect did not
    rule on it, and one that confirms or refutes it without evidence did not check it, so the defect counts as not
    settled.

    A defect with a class and no description keeps its point while there is something for the author to read: the
    scorer's evidence when it confirmed the defect, or the falsifier's experiment. The point then names the class. With
    neither, the class alone names nothing in the plan that the author could act on, and the defect is not a point.
    """
    if falsifier.defect_class == _NO_DEFECT or _is_ruled(claim, "refuted"):
        return None

    defect = falsifier.defect.strip()
    if not defect:
        if not _is_confirmed(claim) and not falsifier.falsification.strip():
            return None
        defect = _UNDESCRIBED_DEFECT.format(defect_class=falsifier.defect_class)

    if not _is_confirmed(claim):
        evidence = claim.evidence.strip()
        experiment = falsifier.falsification.strip()
        if evidence and not experiment:
            experiment = _NO_EXPERIMENT
        details = [("Verify first", experiment), ("Evidence", evidence)]
        return _Point(defect, bool(evidence), details)

    return _Point(
        defect, True, [("Fix", claim.resolution), ("Evidence", claim.evidence)]
    )


def _item_point(item: _Item) -> _Point:
    """Return the point for one of the scorer's items.

    An item marked blocking needs evidence, and is not blocking without it.
    """
    evidence = item.evidence.strip()
    blocking = item.blocking and bool(evidence)
    return _Point(item.text.strip(), blocking, [("Evidence", evidence)] * blocking)


def _ends_section(line: str, level: int) -> bool:
    """Say whether a line outside a code block starts the section after one opened at this heading level.

    Level 0 is a section opened by a bold line: any heading or bold line ends it.
    """
    heading = _HEADING.match(line)
    if heading:
        return level == 0 or len(heading.group(1)) <= level
    return level == 0 and bool(_BOLD_LINE.match(line))


def _closes(opening: str, fence: re.Match) -> bool:
    """Say whether a marker closes the code block that `opening` opened.

    As in Markdown: the same character, at least as long, and nothing after it. A shorter marker, or one with a
    language after it, is a line of a nested example.
    """
    marker = fence.group(1)
    same_kind = marker[0] == opening[0] and len(marker) >= len(opening)
    return same_kind and not fence.group(2).strip()


def _assumptions(plan: str) -> str:
    """Return the body of the plan's Assumptions section, or an empty string when the plan has none.

    The planner is asked for a `## Assumptions` heading. A numbered heading, a trailing colon and a bold line with no
    `#` are accepted too. The section runs to the next heading of the same level or above, and a `#` line inside a code
    block is not a heading. A code block closes on a marker like the one that opened it (see `_closes`).
    """
    level: Optional[int] = None
    body: List[str] = []
    fenced: Optional[str] = None
    for line in plan.splitlines():
        fence = _FENCE.match(line)
        if fence and (fenced is None or _closes(fenced, fence)):
            fenced = None if fenced else fence.group(1)
        elif not fenced and level is None:
            opening = _ASSUMPTIONS_HEADING.match(line)
            if opening and (opening.group(1) or opening.group(2)):
                level = len(opening.group(1) or "")
            continue
        elif not fenced and level is not None and _ends_section(line, level):
            break
        if level is not None:
            body.append(line)
    return "\n".join(body).strip()


def _one_line(text: str) -> str:
    """Return the text on one line: a blank line inside a point would end the Markdown list."""
    return " ".join(text.split())


def _feedback(shown: List[_Point], assumptions: str) -> str:
    """Return the points as an ordered Markdown list, then the plan's assumptions.

    What to do about a point and its evidence are labelled lines under it, indented four spaces so that they also nest
    under a point numbered 10 or above. Each text is put on one line.
    """
    lines = []
    for number, point in enumerate(shown, start=1):
        label = "**blocking**" if point.blocking else "**non-blocking**"
        lines.append(f"{number}. {label} {_one_line(point.problem)}")
        lines += [
            f"    - **{name}:** {_one_line(text)}"
            for name, text in point.details
            if text.strip()
        ]
    sections = ["\n".join(lines)]
    if assumptions:
        sections.append(f"{_ASSUMPTIONS_LABEL}\n\n{assumptions}")
    return "\n\n".join(section for section in sections if section)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _where_to_read(work_item_url: str) -> str:
    """Return the sentence that says where to read the review, with a link to the panel when the URL is known."""
    if not work_item_url.strip():
        return _WHERE_TO_READ

    parts = urlsplit(work_item_url.strip())
    query = f"{parts.query}&{_SHOW_READINESS}" if parts.query else _SHOW_READINESS
    return _WHERE_TO_READ_LINKED.format(url=urlunsplit(parts._replace(query=query)))


def _readiness_note(
    verdict: str,
    shown: List[_Point],
    assumptions: str,
    work_item_url: str,
) -> str:
    """Return the lines that end the announcement: the readiness level, what the review has, and where to read it."""
    note = f"**Readiness: {_READINESS_LEVELS[verdict]} ({verdict}).**"
    blocking = sum(item.blocking for item in shown)
    non_blocking = len(shown) - blocking
    counted = _count(non_blocking, "non-blocking point") if non_blocking else ""
    listed = "the plan's assumptions" if assumptions else ""
    if blocking:
        rest = " and ".join(part for part in (counted, listed) if part)
        found = _count(blocking, "blocking point")
        review = f"The review found {found} to resolve before an implementer starts"
        review += f", plus {rest}." if rest else "."
    elif non_blocking:
        review = f"The review has {counted}"
        review += f" and lists {listed}." if listed else "."
    elif listed:
        review = f"The review lists {listed}."
    else:
        return note

    return f"{note} {review} {_where_to_read(work_item_url)}"


def readiness_verdict(
    scorer: _Scorer,
    falsifier: _Falsifier,
    plan: str = "",
    announcement: str = "",
    work_item_url: str = "",
) -> Dict[str, Any]:
    """Return the readiness score, its verdict, the feedback and the announcement for one review of a plan.

    A blocking item caps the score just below the ready band, whoever raised it. A defect the scorer confirmed with
    evidence caps it lower. A defect it could not settle, and an item it marks blocking, need evidence, and are listed
    as not blocking without it.
    Items that do not block cap the score inside the ready band: 95 for one, 90 for two, 85 for three or more.
    When no point blocks and every dimension is rated 10 or more, the score is at least 80, the lowest score of the
    ready band, even if the ratings add up to less.
    The feedback lists every blocking point, and points that do not block only while the list has fewer than three.
    The plan's assumptions are listed after the items and do not change the score. The announcement is the planner's
    comment, followed by the readiness level (High, Medium or Low, not the score) and what the feedback has, with a
    link to the readiness details panel of the work item at `work_item_url`. `next_step` is "revise" when a blocking
    point is left, and `revision_feedback` lists every point of the review for the reviser, blocking points first,
    when one of them blocks.

    Args:
        scorer: The scorer's ratings, its ruling on the falsifier's defect and its items.
        falsifier: The defect the falsifier claims, if any.
        plan: The plan as Markdown. Its Assumptions section goes to the end of the feedback.
        announcement: The planner's comment that announces the plan.
        work_item_url: The URL of the work item, for the link to its readiness details panel.

    Returns:
        The tool's response: `text`, `score`, `uncapped_score`, `capped`, `verdict`, `blocking_items`, `next_step`,
        `unscored`, `revision_feedback`, `feedback` and `announcement`.
    """
    claim_point = _claim_point(falsifier, scorer.claim)
    items = [_item_point(item) for item in scorer.items if item.text.strip()]
    if claim_point is not None:
        items.insert(0, claim_point)

    blocking_items = sum(item.blocking for item in items)
    uncapped = scorer.dimensions.total()
    floor = 0
    if claim_point is not None and _is_confirmed(scorer.claim):
        known = bool(scorer.claim.resolution.strip())
        cap = _CAP_RESOLUTION_KNOWN if known else _CAP_RESOLUTION_UNKNOWN
        capped_by = "a confirmed defect"
    elif blocking_items:
        cap = _CAP_BLOCKING
        capped_by = _count(blocking_items, "blocking point")
    else:
        counted = min(len(items), _MAX_FEEDBACK_ITEMS)
        cap = _MAX_SCORE - counted * _NON_BLOCKING_ITEM_COST
        capped_by = _count(len(items), "non-blocking point")
        if scorer.dimensions.lowest() >= _FLOOR_MIN_RATING:
            floor = _FLOOR_NO_BLOCKING
    score = max(min(uncapped, cap), floor)

    if score >= _READY_SCORE:
        verdict = _VERDICT_READY
    elif score >= _INCOMPLETE_SCORE:
        verdict = _VERDICT_NEEDS_REFINEMENT
    else:
        verdict = _VERDICT_INCOMPLETE

    blocking = [item for item in items if item.blocking]
    non_blocking = [item for item in items if not item.blocking]
    room = max(_MAX_FEEDBACK_ITEMS - len(blocking), 0)
    shown = blocking + non_blocking[:room]
    assumptions = _assumptions(plan)
    note = _readiness_note(verdict, shown, assumptions, work_item_url)
    ratings = f"The ratings add up to {uncapped}"
    if score < uncapped:
        adjustment = f", capped by {capped_by}."
    elif score > uncapped:
        adjustment = f", raised to {score} because no point blocks."
    else:
        adjustment = "; no cap applied."

    return {
        "text": f"Readiness score: {score} of {_MAX_SCORE} ({verdict}). {ratings}{adjustment}",
        "score": score,
        "uncapped_score": uncapped,
        "capped": score < uncapped,
        "verdict": verdict,
        "blocking_items": blocking_items,
        "next_step": _REVISE if blocking else _PUBLISH,
        "unscored": None,
        "revision_feedback": _feedback(blocking + non_blocking, "") if blocking else "",
        "feedback": _feedback(shown, assumptions),
        "announcement": "\n\n".join(
            part for part in (announcement.strip(), note) if part
        ),
    }


def has_revised_plan(revised_plan: Any) -> bool:
    """Return whether the reviser's plan replaces the first plan: it does when it has text.

    The verdict scores by this rule, and the steps that publish the plan and its tracks pick by it, so the plan that is
    published is the plan that was scored.

    Args:
        revised_plan: The `plan` of the reviser's answer, or None when the reviser did not run.

    Returns:
        True when the revised plan is a string with text in it.
    """
    return isinstance(revised_plan, str) and bool(revised_plan.strip())


def _review(scorer: Any, falsifier: Any) -> Union[Tuple[_Scorer, _Falsifier], str]:
    """Return the reviewers' results, or the reason why the plan can't be scored."""
    if scorer is None:
        return _NO_REVIEW

    try:
        return _Scorer.model_validate(scorer), _Falsifier.model_validate(
            falsifier or {}
        )
    except ValidationError as error:
        # Without the reviewer's text: the message goes to the session log.
        fields = sorted({".".join(map(str, e["loc"])) for e in error.errors()})
        return f"The review can't be scored. Invalid fields: {', '.join(fields)}"


class WorkplanReadinessVerdictInput(BaseModel):
    """The review of a Workplan, and on the second run the revised plan with its own review."""

    scorer: Any = Field(
        default=None,
        description="The scorer's result: `dimensions` (five ratings, each 0, 5, 10, 15 or 20), `claim` (its ruling on the "
        "falsifier's defect) and `items` (what to change in the plan). Without it, the plan is not scored.",
    )
    falsifier: Any = Field(
        default=None,
        description="The falsifier's result: `defect_class`, `defect` and `falsification`. Without it, "
        "no defect is claimed.",
    )
    plan: Optional[str] = Field(
        default=None,
        description="The plan as Markdown. Its Assumptions section is copied to the end of the feedback. "
        "Without a plan the tool fails.",
    )
    announcement: Optional[str] = Field(
        default=None,
        description="The planner's comment that announces the plan. It is returned with the readiness level and what "
        "the feedback has after it, or unchanged when the plan is not scored. Without it, a fixed line takes its "
        "place.",
    )
    # Not `url`: target tool governance checks a GitLab write tool with a `url` argument before it runs, and this
    # tool writes nothing.
    work_item_url: Optional[str] = Field(
        default=None,
        description="The URL of the work item. The comment links to its readiness details panel. Without it, the "
        "comment names the panel without a link.",
    )
    revision: Any = Field(
        default=None,
        description="The reviser's answer, on the second run of a flow that revises the plan once: `plan`, "
        "`announcement` and `tracks`. With a plan in it, that plan is the one scored, with "
        "`revised_scorer` and `revised_falsifier` as its review. Without a plan in it, the first plan keeps its "
        'review. `next_step` is then "publish_revised" with a plan in it and "publish" without, never "revise". '
        'With `reviser_can_ask`, it is "ask" for an `ask_question` answer with no plan in it.',
    )
    revised_scorer: Any = Field(
        default=None,
        description="The scorer's result for the revised plan, as `scorer`.",
    )
    revised_falsifier: Any = Field(
        default=None,
        description="The falsifier's result for the revised plan, as `falsifier`.",
    )
    reviser_can_ask: bool = Field(
        default=False,
        description='True in a flow that can pause for the reviser\'s questions. `next_step` is then "ask" when the '
        "reviser's answer is `ask_question` with no plan. Without it, such an answer publishes the first plan.",
    )


class WorkplanReadinessVerdict(DuoBaseTool):
    """Score a Workplan from its review and say whether the flow revises or publishes it."""

    name: str = "workplan_readiness_verdict"
    description: str = (
        "Compute the readiness score of a Workplan from its review: the sum of "
        "the scorer's ratings, capped by the feedback items of the review: "
        "a little for items that do not block, below the ready band for a "
        "blocking item, and lower when the scorer confirmed the falsifier's "
        "defect with repository evidence. When no point blocks and every dimension is "
        "rated 10 or more, the score is at least 80, the lowest score of the ready band. A defect the scorer could not settle "
        "blocks only when the scorer gives evidence for it. It also returns the feedback list, "
        "followed by the assumptions of the plan, and the comment that "
        "announces the plan with its readiness level. A plan with no readable review "
        'gets the comment unchanged and no score. `next_step` is "revise" when a '
        "blocking point is left, and `revision_feedback` then lists every "
        "point of the review, for a flow that revises the plan. With the reviser's answer "
        'it scores the revised plan and `next_step` is "publish_revised". With `reviser_can_ask`, '
        '`next_step` is "ask" when the reviser asked a question and returned no plan. It does not return '
        "the plan. A fixed line stands in for "
        "a missing comment. Fails when there is no plan. "
        "Deterministic, no LLM call and no request to GitLab."
    )
    args_schema: Type[BaseModel] = WorkplanReadinessVerdictInput
    tool_version: ClassVar[Version] = Version("0.1.0")
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"workplan"})
    # The feedback quotes the reviewers, who quote the work item and the repository.
    trust_level: ToolTrustLevel = ToolTrustLevel.UNTRUSTED_USER_CONTENT

    def format_display_message(
        self, _args: Any, tool_response: Any = None
    ) -> Optional[str]:
        if not isinstance(tool_response, dict):
            return "Compute the readiness score of the Workplan"
        if tool_response.get("next_step") == _ASK:
            return "Wait for the answers to the questions about the Workplan"
        if tool_response.get("score") is None:
            return f"The Workplan is not scored. {tool_response.get('unscored')}"
        return (
            f"Readiness score of the Workplan: {tool_response.get('score')} "
            f"({tool_response.get('verdict')})"
        )

    async def _execute(
        self,
        scorer: Any = None,
        falsifier: Any = None,
        plan: Optional[str] = None,
        announcement: Optional[str] = None,
        work_item_url: Optional[str] = None,
        revision: Any = None,
        revised_scorer: Any = None,
        revised_falsifier: Any = None,
        reviser_can_ask: bool = False,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        answered = isinstance(revision, dict)
        revised = answered and has_revised_plan(revision.get("plan"))
        if revised:
            plan, announcement = revision["plan"], revision.get("announcement")
            scorer, falsifier = revised_scorer, revised_falsifier
        # Which write step runs. The first plan is also the one when the reviser returned none.
        publish = _PUBLISH_REVISED if revised else _PUBLISH
        # A plan wins over the decision: an answer that carries one is reviewed and published.
        asked = answered and not revised and revision.get("decision") == _ASK_QUESTION
        # No write step runs: the flow pauses, and the reviser answers again.
        paused = (
            {"next_step": _ASK, "text": _ASKED} if reviser_can_ask and asked else {}
        )

        # The planner's schema does not require a plan, so a `plan_ready` answer can arrive without one.
        if not plan or not plan.strip():
            raise ToolException(_NO_PLAN)

        # Nor does it require the comment. Without one, the next step would post an empty comment, or only the readiness
        # level.
        if not announcement or not announcement.strip():
            announcement = _NO_ANNOUNCEMENT

        review = _review(scorer, falsifier)
        if not isinstance(review, str):
            result = readiness_verdict(*review, plan, announcement, work_item_url or "")
            # One revision: a blocking point in the revised plan is published with it.
            return (
                result | ({} if revision is None else {"next_step": publish}) | paused
            )

        # A score and feedback of None: the write step then sends neither to GitLab.
        return {
            **dict.fromkeys(_SCORED_FIELDS),
            "text": f"The Workplan is not scored. {review}",
            "announcement": announcement,
            "unscored": review,
            # Nothing to revise against.
            "next_step": publish,
        } | paused
