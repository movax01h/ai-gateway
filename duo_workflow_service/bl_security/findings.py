"""The BL ``Finding`` type and pure helpers, shared by the dedup and report-writer tools.

No I/O and no tool classes: they parse finding dicts and step outputs. Tools import from here, and
nothing here imports from ``duo_workflow_service.tools``.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import ToolException

from duo_workflow_service.security.secret_redaction import redact_secrets

# A model-written finding as JSON, before :meth:`Finding.from_dict` parses it.
FindingDict = dict[str, Any]


def _cwe_digits(finding: FindingDict) -> str:
    """The digits of the finding's CWE (``"CWE-639"`` -> ``"639"``); ``""`` when it has none."""
    raw = str(finding.get("cwe") or finding.get("CWE") or "")
    m = re.search(r"(\d+)", raw)
    return m.group(1) if m else ""


def _line_of(finding: FindingDict) -> int:
    """The finding's line, from the first line key holding an integer; ``0`` when none does."""
    for k in ("new_line", "line", "start_line", "lineNumber"):
        v = finding.get(k)
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.isdigit():
            return int(v)
    return 0


#: A run of whitespace. Collapsing it to one space is the normalization every
#: excerpt comparison uses, so a caller matching quotes against file lines uses it too.
WHITESPACE_RUN = re.compile(r"\s+")


def _excerpt_of(finding: FindingDict) -> str:
    """The finding's quoted code; ``""`` when it carries none."""
    return str(finding.get("code_excerpt") or finding.get("excerpt") or "")


def _verdict_of(finding: FindingDict) -> str:
    """The adjudicator's verdict, normalized.

    ``""`` when the finding carries none.
    """
    return str(finding.get("verdict") or "").strip().upper()


def _audit_clause_of(finding: FindingDict) -> str:
    """The criterion the adjudicator says it applied (a ``DROP-N`` or ``KEEP-*`` arm)."""
    return str(finding.get("clause") or "").strip()


#: The most steps one finding's ``flow`` keeps; the schema asks the model for at most this many.
FLOW_MAX_STEPS = 6


@dataclass(frozen=True)
class FlowStep:
    """One step of a finding's code flow, as the model wrote it: a quote it claims sits at ``file:line``."""

    file: str
    line: int
    excerpt: str


def parse_flow(raw: Any) -> tuple[FlowStep, ...]:
    """The finding's ``flow``, entry first and sink last; ``()`` when it is absent or any step is malformed.

    A flow is all or nothing: with one step dropped, the last remaining step could pass for the sink. Over
    :data:`FLOW_MAX_STEPS` steps, the middle is cut and the sink kept.
    """
    if not isinstance(raw, list) or not raw:
        return ()
    steps = []
    for step in raw:
        if not isinstance(step, dict):
            return ()
        file, excerpt = step.get("file"), _excerpt_of(step)
        if not isinstance(file, str) or not file.strip() or not excerpt.strip():
            return ()
        steps.append(FlowStep(file=file.strip(), line=_line_of(step), excerpt=excerpt))
    if len(steps) > FLOW_MAX_STEPS:
        steps = steps[: FLOW_MAX_STEPS - 1] + steps[-1:]
    return tuple(steps)


@dataclass(frozen=True)
class Finding:
    """One model-written finding, parsed once.

    The model writes loose JSON: ``cwe`` or ``CWE``, ``file`` or ``path``, four keys for the line. :meth:`from_dict`
    resolves them, so the tools read typed fields instead of guessing keys.

    ``raw`` is the dict as the model wrote it. :meth:`to_dict` returns it, so a tool that passes findings to the next
    flow step emits them unchanged, including keys this class does not read.
    """

    # Out of the hash (a dict is unhashable), still in ==: equal findings hash equal.
    raw: FindingDict = field(hash=False)
    cwe: str
    file: str
    line: int
    excerpt: str
    body: str
    description: str
    severity: str
    verdict: str
    clause: str
    evidence: str
    # Written by the report writer's anchor check (see ``with_changes``).
    anchor_status: str
    anchor_reason: str
    anchor_claimed_line: str
    claimed_file: str

    @classmethod
    def from_dict(cls, raw: FindingDict) -> "Finding":
        """Parse a model-written finding dict.

        A non-string ``file`` or ``body`` is read as its text: a list-valued ``file`` would make the dedup key
        unhashable.
        """
        return cls(
            raw=dict(raw),
            cwe=_cwe_digits(raw),
            file=str(raw.get("file") or raw.get("path") or ""),
            line=_line_of(raw),
            excerpt=_excerpt_of(raw),
            body=str(raw.get("body") or ""),
            description=str(raw.get("description") or ""),
            severity=str(raw.get("severity", "")),
            verdict=_verdict_of(raw),
            clause=_audit_clause_of(raw),
            evidence=str(
                raw.get("evidence") or raw.get("triage_evidence") or ""
            ).strip(),
            anchor_status=str(raw.get("anchor_status") or ""),
            anchor_reason=str(raw.get("anchor_reason") or ""),
            anchor_claimed_line=str(raw.get("anchor_claimed_line") or ""),
            claimed_file=str(raw.get("claimed_file") or ""),
        )

    def to_dict(self) -> FindingDict:
        """A copy of the dict this finding was parsed from."""
        return dict(self.raw)

    def with_changes(
        self,
        *,
        claimed_file: str | None = None,
        file: str | None = None,
        new_line: int | None = None,
        anchor_status: str | None = None,
        anchor_reason: str | None = None,
        anchor_claimed_line: int | None = None,
    ) -> "Finding":
        """A copy with the given keys written into ``raw`` and parsed again.

        A key left ``None`` is not written. The typed fields and :meth:`to_dict` therefore never disagree.
        """
        changes = {
            "claimed_file": claimed_file,
            "file": file,
            "new_line": new_line,
            "anchor_status": anchor_status,
            "anchor_reason": anchor_reason,
            "anchor_claimed_line": anchor_claimed_line,
        }
        return Finding.from_dict(
            {**self.raw, **{k: v for k, v in changes.items() if v is not None}}
        )

    @property
    def text(self) -> str:
        """The finding's prose: ``body``, else ``description``."""
        return self.body or self.description

    @property
    def norm_excerpt(self) -> str:
        """Whitespace/case-normalized code excerpt — the strongest same-defect key:

        two findings that cite the SAME source statement are the same defect no matter what CWE/line the LLM tagged
        (this is what facet-explosion looks like).
        """
        return WHITESPACE_RUN.sub(" ", self.excerpt.strip().lower())

    def dedup_key(self) -> tuple[str, str, int, str]:
        """The exact-dedup identity of a finding: ``(cwe, file, line bucket, normalized excerpt)``.

        The line bucket absorbs the LLM's +/-few-line anchor jitter on ONE site; the excerpt keeps two DIFFERENT
        statements that land in the same bucket apart. Adjacent sites on a short stride (N near-identical resolvers 2-3
        lines apart) share a bucket but quote different code, so without the excerpt in the key all but one would be
        silently merged.
        """
        return (self.cwe, self.file, self.line // 4, self.norm_excerpt)


def verdict_of(finding: FindingDict) -> str:
    """The adjudicator's verdict, normalized.

    ``""`` when the finding carries none.
    """
    return _verdict_of(finding)


def audit_clause_of(finding: FindingDict) -> str:
    """The criterion the adjudicator says it applied (a ``DROP-N`` or ``KEEP-*`` arm)."""
    return _audit_clause_of(finding)


def json_or_none(text: str) -> Any:
    """``text`` decoded as strict JSON; ``None`` when it is not JSON.

    Every input here was written by an earlier step of this flow with ``json.dumps``, so text that does not decode
    is a defect to report, not prose to salvage a JSON value from.
    """
    try:
        return json.loads(text)
    except ValueError:
        return None


def coerce_to_list(raw: Any) -> list[Any]:
    """``raw`` as a list: JSON text is decoded first, a truthy non-list is wrapped, and anything else is ``[]``."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parsed = json_or_none(raw)
        raw = parsed if parsed is not None else []
    return raw if isinstance(raw, list) else ([raw] if raw else [])


def findings_input(raw: Any, arg: str) -> list[Any]:
    """``raw`` parsed to a list; raises when it is anything else.

    A failed flow step publishes ``None`` (or an error string) and the next step still runs. Read as
    zero findings, that would become a "success" report with no vulnerabilities.
    """
    parsed = raw
    if isinstance(raw, str):
        # Deterministic step output, not model prose: anything that does not
        # open as a JSON array/object (e.g. "Error: failed on item [0]") is not
        # a findings input.
        text = raw.strip()
        parsed = json_or_none(text) if text[:1] in ("[", "{") else None
    if not isinstance(parsed, list):
        # Exceptions skip DuoBaseTool's output redaction, so redact the echoed input here.
        snippet = str(redact_secrets(str(raw)[:2000], "bl_security"))[:200]
        raise ToolException(
            f"`{arg}` is not a findings list ({snippet!r}); an earlier "
            "step most likely failed. Refusing to read it as zero findings."
        )
    return parsed


#: Length bound on the model-authored clause string, in the report and in the
#: ``bl_triage_verdict`` log record. The clause is LLM output and a large report
#: must not be able to grow without limit through it.
TRIAGE_CLAUSE_MAX = 160
