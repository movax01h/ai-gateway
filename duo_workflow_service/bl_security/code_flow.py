"""A finding's code flow: verify its steps, merge findings that end at one sink, and render it for the report.

The model writes an optional ``flow`` per finding, entry first and sink last, where the sink is the operation the
missing check should protect. Two reports of one missing check usually differ only in where they start (a route, then
its handler) and end at the same sink, so a located sink is a sharper duplicate key than the anchor. Nothing here
trusts a step the source did not confirm: a finding whose sink is not located keeps today's dedup, and may
fold into a flow only through :func:`merge_by_sink`'s entry fold.

Located sinks alone over-merge: two different missing checks can feed one generic query. So two findings merge by
sink only when triage cited the same fix line for both and the source confirmed it (:func:`verify_fix_line`).

Steps are recorded on the finding dict under :data:`FLOW_STEPS_KEY` and :data:`FLOW_SINK_KEY`; a merge survivor
carries every distinct flow of its group under :data:`CODE_FLOWS_KEY`.
"""

import re
from typing import Any, Callable, Optional

import structlog

from duo_workflow_service.bl_security.findings import Finding, parse_flow
from duo_workflow_service.bl_security.model_text import TITLE_MAX, plain_line
from duo_workflow_service.bl_security.priority import assessed_severity_rank
from duo_workflow_service.security.secret_redaction import redact_secrets

__all__ = [
    "AUTHZ_CWES",
    "CODE_FLOWS_KEY",
    "FIX_LINE_KEY",
    "FIX_LINE_OFF_FLOW_KEY",
    "FIX_LINE_STATUS_KEY",
    "FLOW_SINK_KEY",
    "FLOW_STEPS_KEY",
    "MAX_CODE_FLOWS",
    "clear_flow_state",
    "code_flows_detail",
    "cwe_family",
    "flow_sink",
    "log_merge",
    "log_title",
    "merge_by_sink",
    "verify_fix_line",
    "verify_flow",
]

_log = structlog.stdlib.get_logger(__name__)

#: Each step's location outcome: ``[{"file", "line", "status"}]``, one per parsed step.
FLOW_STEPS_KEY = "flow_steps"

#: ``{"file", "line"}`` of the last step, set only when that step was located in the source.
FLOW_SINK_KEY = "flow_sink"

#: The distinct located flows of a merge group, the survivor's own first when it has one.
CODE_FLOWS_KEY = "code_flows"

#: The fix line triage cited, located at a flow step or the anchor; off both, it is under ``FIX_LINE_OFF_FLOW_KEY`` and
#: counts only where a sink-group peer has it (:func:`merge_by_sink`).
FIX_LINE_KEY = "fix_line_located"
FIX_LINE_OFF_FLOW_KEY = "fix_line_off_flow"
#: What became of that fix line: ``located``, ``not_found`` in the source, ``not_in_flow`` (found off the flow and anchor), or ``absent``.
FIX_LINE_STATUS_KEY = "fix_line_status"

#: The schema's cap on ``code_flows.items``.
MAX_CODE_FLOWS = 10

_VERIFIED, _CORRECTED, _UNVERIFIED = "verified", "corrected", "unverified"
_LOCATED = (_VERIFIED, _CORRECTED)

#: Access-control CWEs a model uses interchangeably for one missing check; they share one family.
AUTHZ_CWES = frozenset(
    {"284", "285", "639", "862", "863", "269", "266", "306", "287", "425", "732"}
)


def cwe_family(cwe: str) -> str:
    """``"authz"`` for an access-control CWE, else the CWE digits themselves (mass assignment, 915, stays its own)."""
    return "authz" if cwe in AUTHZ_CWES else cwe


_Locator = Callable[[str, str, int], int]

#: One bare word, perhaps wrapped in punctuation (``order``, ``end)``, ``save!``): it recurs all over a file.
_BARE_WORD = re.compile(r"\W*\w+\W*")
#: A line opening with ``word:`` is judged as a ``key: value`` config line only; ``::`` (``DB::table()``) is not one.
_KEY_PREFIX = re.compile(r"\w+\s*:(?!:)")
#: A setting (``policies: []``, ``auth: false``) has a key of 3+ identifier characters and a value that is neither a
#: lone bracket (``config: {``) nor a ``//`` URL tail (``http://x``).
_KEY_VALUE = re.compile(r"[^\W\d]\w{2,}\s*:\s*(?!//)(?![\[\]{}()]$)\S.*")


def _pins(ln: str) -> bool:
    if _KEY_PREFIX.match(ln):
        return bool(_KEY_VALUE.fullmatch(ln))
    return any(ch.isalnum() for ch in ln) and not _BARE_WORD.fullmatch(ln)


def _pinning_lines(excerpt: str) -> str:
    """The lines of ``excerpt`` that are more than punctuation or one bare word, so they can pin a step."""
    return "\n".join(ln for ln in excerpt.splitlines() if _pins(ln.strip()))


def clear_flow_state(finding: dict) -> None:
    """Drop flow outcomes the finding carries before verification: only the verify functions may set them."""
    for key in (
        FLOW_STEPS_KEY,
        FLOW_SINK_KEY,
        CODE_FLOWS_KEY,
        FIX_LINE_KEY,
        FIX_LINE_OFF_FLOW_KEY,
        FIX_LINE_STATUS_KEY,
    ):
        finding.pop(key, None)


def verify_flow(
    finding: dict, read: Callable[[str], Optional[str]], locate: _Locator
) -> None:
    """Locate each step of ``finding``'s ``flow`` in its file and record the outcome on the finding.

    ``read(path)`` returns the file's text, or ``None`` when it cannot or may not be read; ``locate(content, excerpt,
    hint)`` is the anchor check's own excerpt search. A step is ``verified`` at its claimed line, ``corrected`` when its
    quote sits elsewhere in the file, else ``unverified``; a step quoting only punctuation or one bare word is never
    located. The sink is recorded only when the last step is located.
    """
    clear_flow_state(finding)
    steps = parse_flow(finding.get("flow"))
    if not steps:
        return
    out = []
    for step in steps:
        file = step.file
        # The anchor's path repair applies to a step quoting the same mistyped path.
        if finding.get("claimed_file") and file == finding["claimed_file"]:
            file = finding.get("file") or file
        # A vague quote such as ``}`` or ``order`` matches almost anywhere, so it locates nothing, and a vague line
        # beside a pinning one (``try:``) is never a locating key.
        quote = _pinning_lines(step.excerpt)
        content = read(file) if quote else None
        line = locate(content, quote, step.line) if content else 0
        if not line:
            out.append({"file": file, "line": step.line, "status": _UNVERIFIED})
        else:
            status = _VERIFIED if line == step.line else _CORRECTED
            out.append({"file": file, "line": line, "status": status})
    finding[FLOW_STEPS_KEY] = out
    if out[-1]["status"] in _LOCATED:
        finding[FLOW_SINK_KEY] = {"file": out[-1]["file"], "line": out[-1]["line"]}


def verify_fix_line(
    finding: dict, read: Callable[[str], Optional[str]], locate: _Locator
) -> None:
    """Locate the line triage said one change fixes (``fix_line``) and record it under :data:`FIX_LINE_KEY`.

    Runs after :func:`verify_flow`, with the same ``read`` and ``locate``. The line is recorded only when its quote is
    found and is one of the finding's located flow steps or its located anchor; off both it goes under
    :data:`FIX_LINE_OFF_FLOW_KEY`.
    """
    finding.pop(FIX_LINE_KEY, None)
    finding.pop(FIX_LINE_OFF_FLOW_KEY, None)
    finding[FIX_LINE_STATUS_KEY] = "absent"
    for step in parse_flow([finding.get("fix_line")]):
        file = step.file
        if finding.get("claimed_file") and file == finding["claimed_file"]:
            file = finding.get("file") or file
        quote = _pinning_lines(step.excerpt)
        content = read(file) if quote else None
        at = (file, locate(content, quote, step.line) if content else 0)
        if not at[1]:
            finding[FIX_LINE_STATUS_KEY] = "not_found"
        elif at in _located_flow(finding) or at == _located_anchor(finding):
            finding[FIX_LINE_KEY] = {"file": at[0], "line": at[1]}
            finding[FIX_LINE_STATUS_KEY] = "located"
        else:
            finding[FIX_LINE_OFF_FLOW_KEY] = {"file": at[0], "line": at[1]}
            finding[FIX_LINE_STATUS_KEY] = "not_in_flow"


def flow_sink(finding: dict) -> Optional[tuple[str, int]]:
    """``(file, line)`` of the finding's located sink; ``None`` without one."""
    sink = finding.get(FLOW_SINK_KEY)
    if not isinstance(sink, dict) or not sink.get("file") or not sink.get("line"):
        return None
    return str(sink["file"]), int(sink["line"])


def _known_id(finding: dict) -> Any:
    """The known finding this one was matched to, if any."""
    return finding.get("known_finding_id")


def _tie_break(findings: list[dict], i: int) -> tuple[int, str, int, int]:
    """Lowest CWE number, then lowest ``file:line``: a survivor that does not depend on input order."""
    f = Finding.from_dict(findings[i])
    return int(f.cwe or 0), f.file, f.line, i


def _located_flow(finding: dict) -> tuple[tuple[str, int], ...]:
    """The finding's located steps, in order; unverified steps are left out."""
    if flow_sink(finding) is None:
        return ()
    return tuple(
        (s["file"], s["line"])
        for s in finding.get(FLOW_STEPS_KEY) or ()
        if s.get("status") in _LOCATED
    )


def _located_anchor(finding: dict) -> Optional[tuple[str, int]]:
    """``(file, line)`` of the finding's anchor when the source confirmed it; else ``None``."""
    if finding.get("anchor_status") not in _LOCATED:
        return None
    anchor = Finding.from_dict(finding)
    return anchor.file, anchor.line


def merge_by_sink(findings: list[dict]) -> list[dict]:
    """Merge findings with the same located sink and CWE family, then fold each flow-less finding into the flow that
    starts at its anchor; keeps input order.

    A sink group also shares one verified fix line (:data:`FIX_LINE_KEY`): triage named the same line as the one change
    that fixes each finding. A finding whose fix line was found off its own flow (:data:`FIX_LINE_OFF_FLOW_KEY`) joins
    only a group where another finding has that line on its flow or located anchor; two off-flow citations alone never
    merge. A finding with no located sink, CWE or fix line is never merged by sink.

    A finding with a known id (``known_finding_id``) always survives and never absorbs another known one. In each sink
    group the survivor is a known finding, else the highest severity (a missing or unknown severity ranks last). So a
    group's severity is never lowered, except when a known finding survives; ties go to the finding anchored at the
    sink, then the lowest CWE number, then the lowest ``file:line``. It keeps its own fields; it gains every distinct
    located flow of the group (its own first, at most :data:`MAX_CODE_FLOWS`).

    A finding without a located sink but with a located anchor then joins the flow whose entry (first located step) is
    in its file within :data:`_ENTRY_WINDOW` lines of that anchor and shares its CWE family; see
    :func:`_merge_by_entry`.
    """
    groups: dict[tuple[str, int, str, str, int], list[int]] = {}
    off_flow: dict[tuple[str, int, str, str, int], list[int]] = {}
    for i, f in enumerate(findings):
        _log_flow_finding(i, f)
        sink, cwe = flow_sink(f), Finding.from_dict(f).cwe
        fix = f.get(FIX_LINE_KEY) or f.get(FIX_LINE_OFF_FLOW_KEY)
        if sink and cwe and fix:
            key = (*sink, cwe_family(cwe), fix["file"], fix["line"])
            into = groups if f.get(FIX_LINE_KEY) else off_flow
            into.setdefault(key, []).append(i)
    accepted: set[int] = set()
    for key, idxs in off_flow.items():
        if key in groups:
            groups[key] = sorted(groups[key] + idxs)
            accepted.update(idxs)
    absorbed: set[int] = set()
    # Where each finding now lives: itself, or the survivor that absorbed it.
    owner = list(range(len(findings)))
    for (file, line, family, fix_file, fix_line), idxs in groups.items():
        if len(idxs) < 2:
            continue
        known = [i for i in idxs if _known_id(findings[i])]
        survivor = min(
            known or idxs,
            key=lambda i: (
                assessed_severity_rank(findings[i].get("severity")),
                _located_anchor(findings[i]) != (file, line),
                _tie_break(findings, i),
            ),
        )
        merged = [i for i in idxs if i != survivor and i not in known]
        if not merged:
            continue
        flows: list[tuple[tuple[str, int], ...]] = []
        for i in [survivor, *merged]:
            flow = _located_flow(findings[i])
            if flow and flow not in flows and len(flows) < MAX_CODE_FLOWS:
                flows.append(flow)
        findings[survivor][CODE_FLOWS_KEY] = [list(flow) for flow in flows]
        absorbed.update(merged)
        for i in merged:
            owner[i] = survivor
        _log.info(
            "bl_merge_by_sink group",
            reason="sink",
            sink=f"{file}:{line}",
            fix_line=f"{fix_file}:{fix_line}",
            cwe_family=family,
            survivor_index=survivor,
            survivor_title=log_title(findings[survivor]),
            merged_indexes=merged,
            merged_titles=[log_title(findings[i]) for i in merged],
            flows_kept=len(flows),
            accepted_via_group=[i for i in [survivor, *merged] if i in accepted],
        )
    # Counted before the entry fold, which copies a sink onto a flow-less survivor.
    with_flow = sum(1 for f in findings if f.get(FLOW_STEPS_KEY))
    sink_located = sum(1 for f in findings if flow_sink(f))
    _merge_by_entry(findings, owner, absorbed)
    kept = [f for i, f in enumerate(findings) if i not in absorbed]
    _log.info(
        "bl_merge_by_sink summary",
        findings_in=len(findings),
        with_flow=with_flow,
        sink_located=sink_located,
        merged=len(absorbed),
        findings_out=len(kept),
    )
    return kept


#: How far, in lines, a flow-less finding's anchor may sit from a flow's entry and still be that flow's report.
_ENTRY_WINDOW = 3


def _merge_by_entry(findings: list[dict], owner: list[int], absorbed: set[int]) -> None:
    """Fold each finding without a located sink into the flow that starts at its anchor.

    A model often reports a missing check twice: once with a flow from the route to the sink, once anchored at the
    route alone. The flow-less one joins the flow whose entry is in its file within :data:`_ENTRY_WINDOW` lines of its
    located anchor and whose CWE family matches. The nearest entry wins; a tie between two groups merges nothing. The
    survivor is the known one, else the higher-severity one (the flow's survivor on a tie); a flow-less survivor takes
    the group's flows. Of two known findings near one flow, the lower CWE number, then ``file:line``, takes it. Two
    known findings never merge. ``owner`` and ``absorbed`` are updated in place.
    """

    def root(i: int) -> int:
        while owner[i] != i:
            i = owner[i]
        return i

    entries = []
    for i, f in enumerate(findings):
        flow, cwe = _located_flow(f), Finding.from_dict(f).cwe
        if flow and cwe:
            entries.append((i, flow[0], cwe_family(cwe)))
    # In tie-break order, so which of two known findings takes a flow does not depend on input order.
    for a in sorted(range(len(findings)), key=lambda i: _tie_break(findings, i)):
        f = findings[a]
        cwe = Finding.from_dict(f).cwe
        if flow_sink(f) or not cwe or f.get("anchor_status") not in _LOCATED:
            continue
        file, line, family = (
            f.get("file") or f.get("path") or "",
            Finding.from_dict(f).line,
            cwe_family(cwe),
        )
        near = [
            (abs(line - entry[1]), i)
            for i, entry, fam in entries
            if fam == family
            and entry[0] == file
            and abs(line - entry[1]) <= _ENTRY_WINDOW
        ]
        if not near:
            continue
        best = min(d for d, _ in near)
        targets = {root(i) for d, i in near if d == best}
        if len(targets) != 1:
            continue
        (target,) = targets
        if _known_id(findings[target]) and _known_id(f):
            continue
        from_flow, entry_at = next(
            (i, entry)
            for i, entry, fam in entries
            if fam == family
            and entry[0] == file
            and root(i) == target
            and abs(line - entry[1]) == best
        )
        survivor, merged = target, a
        if (
            bool(_known_id(f))
            if _known_id(f) or _known_id(findings[target])
            else assessed_severity_rank(f.get("severity"))
            < assessed_severity_rank(findings[target].get("severity"))
        ):
            survivor, merged = a, target
            flows = findings[target].pop(CODE_FLOWS_KEY, None) or [
                list(_located_flow(findings[target]))
            ]
            f[CODE_FLOWS_KEY] = flows
            # Tracking stays at the sink, except a known finding, whose signature stays pinned at its anchor.
            if not _known_id(f):
                f[FLOW_SINK_KEY] = findings[target].get(FLOW_SINK_KEY)
        owner[merged] = survivor
        absorbed.add(merged)
        sink = flow_sink(findings[from_flow])
        _log.info(
            "bl_merge_by_sink group",
            reason="entry_anchor",
            sink=f"{sink[0]}:{sink[1]}" if sink else None,
            entry=f"{entry_at[0]}:{entry_at[1]}",
            cwe_family=family,
            survivor_index=survivor,
            survivor_title=log_title(findings[survivor]),
            merged_indexes=[merged],
            merged_titles=[log_title(findings[merged])],
            flows_kept=len(
                findings[survivor].get(CODE_FLOWS_KEY)
                or [_located_flow(findings[target])]
            ),
        )


def _log_safe(text: str, limit: int, step: str = "bl_merge_by_sink") -> str:
    """Model-written ``text`` as one plain line with secrets redacted for ``step``, then truncated for the log."""
    return str(redact_secrets(plain_line(text), step))[:limit]


def log_title(finding: dict, step: str = "bl_merge_by_sink") -> str:
    """The model's title as one redacted plain line, truncated for the log; ``""`` when it has none."""
    return _log_safe(str(finding.get("title") or ""), TITLE_MAX, step)


def log_merge(
    log: Any,
    event: str,
    reason: str,
    survivor: Finding,
    merged: list[Finding],
    **extra: Any,
) -> None:
    """One ``log`` line per merge: who survived, who it absorbed, and why.

    Titles, CWEs and ``file:line`` sites only; excerpts are source code and stay out of the log. The first word of
    ``event`` names the step in any redaction warning.
    """
    step = event.split(maxsplit=1)[0]

    def site(f: Finding) -> str:
        return f"{f.file}:{f.line}"

    log.info(
        event,
        reason=reason,
        survivor_title=log_title(survivor.raw, step),
        survivor_cwe=survivor.cwe,
        survivor_site=site(survivor),
        merged_titles=[log_title(f.raw, step) for f in merged],
        merged_cwes=[f.cwe for f in merged],
        merged_sites=[site(f) for f in merged],
        **extra,
    )


def _log_flow_finding(index: int, finding: dict) -> None:
    """One log line per finding entering the sink merge: its anchor, and where each flow step was located."""
    flow, steps = finding.get("flow"), finding.get(FLOW_STEPS_KEY) or []
    sink, fix = flow_sink(finding), parse_flow([finding.get("fix_line")])
    _log.info(
        "bl_merge_by_sink finding",
        index=index,
        known_finding_id=_known_id(finding),
        title=log_title(finding),
        cwe=Finding.from_dict(finding).cwe,
        anchor=f"{finding.get('file') or finding.get('path') or ''}:{Finding.from_dict(finding).line}",
        anchor_status=finding.get("anchor_status") or "unverified",
        flow_steps_written=len(flow) if isinstance(flow, list) else 0,
        flow_step_statuses=[s.get("status") for s in steps],
        sink=f"{sink[0]}:{sink[1]}" if sink else None,
        fix_line=f"{fix[0].file}:{fix[0].line}" if fix else None,
        fix_line_status=finding.get(FIX_LINE_STATUS_KEY, "absent"),
    )


def _node(file: str, line: int, node_type: str) -> dict:
    return {
        "type": "code-flow-node",
        "node_type": node_type,
        "file_location": {
            "type": "file-location",
            "file_name": file,
            "line_start": line,
        },
    }


def code_flows_detail(finding: dict) -> Optional[dict]:
    """The finding's flows as a ``code-flows`` vulnerability detail; ``None`` without a flow whose sink is located.

    The first node is the ``source`` and the last the ``sink``; a one-step flow is its sink alone.
    """
    flows = finding.get(CODE_FLOWS_KEY) or [_located_flow(finding)]
    items = []
    for flow in flows[:MAX_CODE_FLOWS]:
        steps = [(str(f), int(n)) for f, n in flow if f and int(n) >= 1]
        if not steps:
            continue
        items.append(
            [
                _node(
                    f,
                    n,
                    "sink"
                    if k == len(steps) - 1
                    else "source"
                    if k == 0
                    else "propagation",
                )
                for k, (f, n) in enumerate(steps)
            ]
        )
    if not items:
        return None
    return {"name": "Code flow", "type": "code-flows", "items": items}
