"""Post-collect aggregation for a `for_each`-driven BL Security Analyzer stage.

Publishes two keys:

- `final_answer`: the list of the finding dicts of every readable unit
    answer, flattened in unit order.
- `coverage`: the per-stage counts
    (emitted/dispatched/completed/errored/refused/unread, where `refused` is a
    subset of `errored`) and the stage's `unit_noun` and `stage_label`.
    `bl_write_sast_report` turns them into the report's coverage sentences.
"""

import json
import re
from collections import Counter
from typing import Any, ClassVar, List, Optional, Type

import structlog
from packaging.version import Version
from pydantic import BaseModel, Field

from duo_workflow_service.bl_security.findings import audit_clause_of, verdict_of
from duo_workflow_service.errors.typing import ModelRefusalError
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.tool_output_manager import TruncationConfig

__all__ = ["BlCollectAndFlatten", "BlCollectAndFlattenInput"]

_log = structlog.stdlib.get_logger(__name__)

# Later flow steps parse the return value, and the triage step hands findings to
# an agent prompt. Generic display truncation would reshape the dict into a
# truncated string and break the `{final_answer, coverage}` contract.
_NO_TRUNCATION = TruncationConfig(
    max_bytes=64 * 1024 * 1024, truncated_size=64 * 1024 * 1024
)

# The fields a triage verdict adds to the finding it judges.
_VERDICT_FIELDS = ("verdict", "clause", "evidence", "triage_evidence", "fix_line")


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _unit_findings(answer: Any) -> Optional[list]:
    """The finding dicts of one unit answer: the dicts under its ``findings`` list.

    A unit answers through a response-schema tool call, stored as ``json.dumps`` of ``{"explanation": ...,
    "findings": [...]}``, so a string answer is decoded as strict JSON. ``None`` when the answer is not such an
    object, or when its ``findings`` list is non-empty but holds no finding dict. ``[]`` for an honest empty answer.
    """
    if isinstance(answer, str):
        try:
            answer = json.loads(answer)
        except ValueError:
            return None
    if not isinstance(answer, dict) or not isinstance(answer.get("findings"), list):
        return None
    items = answer["findings"]
    found = [it for it in items if isinstance(it, dict)]
    return found if found or not items else None


def _merge_verdict(answer: Any, item: Any) -> Any:
    """A triage verdict merged onto the finding it judged: ``{"explanation": ..., "findings": [finding + verdict]}``.

    ``item`` is the unit's own fan-out item, the finding as triage received it. Verdict fields left unset are not
    merged. An answer that is not a structured object, or has no ``verdict``, is returned unchanged.
    """
    verdict = _maybe_json(answer)
    if not isinstance(verdict, dict) or "verdict" not in verdict:
        return answer
    finding = _maybe_json(item)
    if not isinstance(finding, dict):
        _log.warning(
            "bl_collect_and_flatten triage item is not a finding; emitting the verdict alone"
        )
        finding = {}
    fields = {k: verdict[k] for k in _VERDICT_FIELDS if verdict.get(k) is not None}
    kept = {k: v for k, v in finding.items() if k != "fix_line"}
    return {
        "explanation": verdict.get("explanation", ""),
        "findings": [{**kept, **fields}],
    }


def _drop_sentence(findings: List[Any]) -> str:
    """``Triage dropped 8 of 11 judged findings (DROP-2: 5, DROP-5: 3)``: clause-code counts only."""
    judged = [f for f in findings if isinstance(f, dict) and verdict_of(f)]
    if not judged:
        return ""
    clauses = Counter(
        (c if re.fullmatch(r"DROP-\d{1,2}", c := audit_clause_of(f)) else "UNSPECIFIED")
        for f in judged
        if verdict_of(f) == "DROP"
    )
    by_clause = ", ".join(f"{c}: {n}" for c, n in sorted(clauses.items()))
    return (
        f"Triage dropped {sum(clauses.values())} of {len(judged)} judged findings"
        + (f" ({by_clause})" if by_clause else "")
    )


class BlCollectAndFlattenInput(BaseModel):
    results: List[Any] = Field(
        description="`for_each`'s ordered per-unit result entries. A unit that "
        "ran holds its agent's `final_answer` (a dict, or a JSON string); a unit "
        "that failed holds a `for_each_error` record instead."
    )
    succeeded: int = Field(
        description="`for_each`'s count of units that ran without raising."
    )
    failed: int = Field(description="`for_each`'s count of units that raised.")
    emitted_count: Optional[int] = Field(
        default=None,
        description="The pre-cap unit count from `bl_prioritize_and_cap`, for "
        "the coverage summary.",
    )
    verdict_items: Optional[List[Any]] = Field(
        default=None,
        description="For a triage stage: the fan-out's items (the findings "
        "judged), in order. Each completed unit's verdict is merged onto its "
        "own item.",
    )
    unit_noun: Optional[str] = Field(
        default=None,
        description="What this stage's units are (e.g. 'findings' for a stage "
        "that fans out over findings), for the report's coverage sentences.",
    )
    stage_label: Optional[str] = Field(
        default=None,
        description="What this stage is called (e.g. 'sibling comparison pass'), "
        "for the report's coverage sentences. Omitted: they say 'this stage'.",
    )


def _refused_count(results: List[Any]) -> int:
    """Failed units whose `for_each_error` record (see `item_error_record`) is a model refusal."""
    return sum(
        1
        for r in results
        if isinstance(r, dict)
        and (r.get("for_each_error") or {}).get("type") == ModelRefusalError.__name__
    )


class BlCollectAndFlatten(DuoBaseTool):
    name: str = "bl_collect_and_flatten"
    description: str = (
        "Read each unit's `final_answer` from the fan-out's collected per-unit "
        "results and assemble the aggregate `final_answer` plus per-stage "
        "coverage, from `for_each`'s own counts plus the units it could not "
        "read. Deterministic, no LLM call."
    )
    args_schema: Type[BaseModel] = BlCollectAndFlattenInput
    # Below 1.0.0: not a stable tool.
    tool_version: ClassVar[Version] = Version("0.1.0")
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"bl_security"})
    trust_level: ToolTrustLevel = ToolTrustLevel.TRUSTED_INTERNAL
    truncation_config: TruncationConfig = _NO_TRUNCATION

    def format_display_message(
        self, args: Any, _tool_response: Any = None
    ) -> Optional[str]:
        # DuoBaseTool's default dumps every arg's str() into the chat-log
        # `content` field with no size cap (unlike tool_info.tool_response,
        # which is capped at TOOL_RESPONSE_MAX_DISPLAY_MSG). `results` is the
        # full for_each results list, which can push a checkpoint delta over
        # the gRPC transport cap.
        results = getattr(args, "results", None)
        if not isinstance(results, list):
            return "Collecting and flattening ? unit results"
        message = f"Collecting and flattening {len(results)} unit results"
        if refused := _refused_count(results):
            message += f"; {refused} skipped: the model refused to review them"
        return message

    async def _execute(
        self,
        results: List[Any],
        succeeded: int,
        failed: int,
        emitted_count: Optional[int] = None,
        unit_noun: Optional[str] = None,
        stage_label: Optional[str] = None,
        verdict_items: Optional[List[Any]] = None,
    ) -> dict:
        # A failed unit's entry is only its `for_each_error` record, so it has no
        # answer to read.
        answered = [
            (i, r.get("final_answer"))
            for i, r in enumerate(results)
            if isinstance(r, dict) and r.get("final_answer") is not None
        ]
        if verdict_items is not None:
            answered = [
                (
                    i,
                    _merge_verdict(
                        a, verdict_items[i] if i < len(verdict_items) else None
                    ),
                )
                for i, a in answered
            ]
        # A unit answer must hold a `findings` list (a dict, or strict JSON); one that
        # does not is counted unread, not reviewed.
        read = [(i, _unit_findings(a)) for i, a in answered]
        garbled = [i for i, found in read if found is None]
        if garbled:
            _log.warning(
                "bl_collect_and_flatten read unit answers that hold no readable findings",
                unit_indexes=garbled,
            )
        flat = [f for _, found in read for f in found or []]
        drops = _drop_sentence(flat) if verdict_items is not None else ""
        return {
            "final_answer": flat,
            "coverage": {
                "emitted": emitted_count,
                "dispatched": len(results),
                "completed": succeeded,
                "errored": failed,
                # Failed units the model refused to review, a subset of `errored`.
                "refused": min(_refused_count(results), failed),
                "unread": succeeded - (len(read) - len(garbled)),
                "unit_noun": unit_noun,
                "stage_label": stage_label,
                # Result positions that were read, so a consumer can tell which
                # units actually got reviewed.
                "reviewed_indexes": [i for i, found in read if found is not None],
                **({"detail": drops} if drops else {}),
            },
        }
