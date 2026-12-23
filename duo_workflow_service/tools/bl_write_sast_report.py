"""Deterministic (non-LLM) BL-analyzer tool: write the SAST report.

A pure-code step meant to run inside DeterministicStepComponent, whose node calls tool.ainvoke(args) and publishes the
return at context:<name>.tool_responses.
"""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from functools import cache
from textwrap import dedent
from typing import Any, ClassVar, List, Optional, Type

import structlog
from langchain_core.tools import ToolException
from packaging.version import Version
from pydantic import BaseModel, Field, PrivateAttr

from contract import contract_pb2
from duo_workflow_service.bl_security.code_flow import (
    clear_flow_state,
    code_flows_detail,
    flow_sink,
    log_merge,
    merge_by_sink,
    verify_fix_line,
    verify_flow,
)
from duo_workflow_service.bl_security.cwe_guidance import SOLUTIONS, owasp_identifiers
from duo_workflow_service.bl_security.executor_output import (
    EXIT_CODE_HEADER,
    executor_truncated,
)
from duo_workflow_service.bl_security.finding_text import (
    fallback_title,
    markdown_description,
)
from duo_workflow_service.bl_security.findings import (
    TRIAGE_CLAUSE_MAX,
    WHITESPACE_RUN,
    Finding,
    coerce_to_list,
    findings_input,
    json_or_none,
    parse_flow,
)
from duo_workflow_service.bl_security.model_text import model_impact, model_title
from duo_workflow_service.bl_security.target_files import resolve_target_files
from duo_workflow_service.bl_security.units import (
    SCAN_EFFORT_TIERS,
    discovery_fingerprint,
)
from duo_workflow_service.executor.action import _execute_action, _read_file_fully
from duo_workflow_service.policies.file_exclusion_policy import FileExclusionPolicy
from duo_workflow_service.security.secret_redaction import redact_secrets
from duo_workflow_service.security.tool_output_security import ToolTrustLevel
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.filesystem import validate_duo_context_exclusions
from lib.context import get_model_metadata

__all__ = ["BlWriteSastReport"]

_log = structlog.stdlib.get_logger(__name__)

_ANALYZER_ID = "gitlab_bl_security_analyzer"

_ANALYZER_NAME = "GitLab Business-Logic Security Analyzer"

_VENDOR = "GitLab"

_ANALYZER_VERSION = "0.1.0"

# The first schema version that defines `scan.partial_scan`.
_REPORT_SCHEMA_VERSION = "15.2.2"

#: The `details` row that names the model and effort a finding came from. It sits on the finding
#: because the customer compares runs across models; it is a fact about the finding's source, not
#: pipeline state, so it belongs in the report where the anchor and triage state do not.
_MODEL_DETAIL_NAME = "Model"

#: The scan-level message that names the same model, so a reader can find it without a finding.
_MODEL_MESSAGE_PREFIX = "Model: "

_SEVERITY_MAP = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
    "info": "Info",
    "informational": "Info",
    "unknown": "Unknown",
}


# Lines that identify no defect on their own: a block terminator or bare punctuation is
# byte-identical everywhere in a file. Anything else with no alphanumeric character counts too.
_STRUCTURAL_ONLY_LINES = frozenset({"end", "}", ")", "do", "else", "{", "];", "end)"})


def _is_structural_line(line: str) -> bool:
    """Return True when ``line`` carries no defect-identifying content by itself.

    Containment merging (:func:`_collapse_contained_excerpts`) treats one excerpt as a re-report of
    another when its LINES are a subset of the other's. A set made only of these tokens is a subset
    of almost every longer excerpt, so without this guard a finding whose excerpt is nothing but
    ``end`` would be silently swallowed by an unrelated finding in the same bucket.
    """
    stripped = line.strip().lower()
    if not stripped:
        return True
    if stripped in _STRUCTURAL_ONLY_LINES:
        return True
    return not any(ch.isalnum() for ch in stripped)


def _excerpt_line_set(finding: Finding) -> frozenset:
    """The finding's excerpt as a set of non-empty, stripped, lowercased lines."""
    return frozenset(
        ln.strip().lower() for ln in finding.excerpt.splitlines() if ln.strip()
    )


def _has_substantive_line(lines) -> bool:
    """True when at least one line in ``lines`` is more than structural noise."""
    return any(not _is_structural_line(ln) for ln in lines)


def _collapse_contained_excerpts(findings: List[Finding]) -> List[Finding]:
    """Collapse re-reports that quote a LONGER OR SHORTER SPAN of one site, keeping the fuller quote.

    The exact key in :meth:`Finding.dedup_key` demands a byte-identical normalized excerpt, so three
    re-reports of one defect that quote the statement, the statement plus its trailing ``end``, and
    just the inner line respectively keep three distinct keys and all survive.

    THE RULE IS LINE-SET SUBSET, NEVER RAW SUBSTRING. ``"activate(user)"`` IS a substring of
    ``"deactivate(user)"``, and those are two genuinely different handlers that re-anchor into the
    same bucket in the same file; a substring rule would merge them. As line SETS,
    ``{"activate(user)"}`` is not a subset of ``{"deactivate(user)"}``, so they stay apart.

    Scope is deliberately narrow: only findings already sharing ``(cwe, file, line bucket)`` are
    compared, and the smaller excerpt must contain at least one substantive (non-structural) line —
    see :func:`_is_structural_line` — so a bare ``end`` neither swallows nor is swallowed.
    """
    groups: dict = {}
    for idx, f in enumerate(findings):
        key = (f.cwe, f.file, f.line // 4)
        groups.setdefault(key, []).append(idx)

    dropped: set = set()
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        line_sets = {i: _excerpt_line_set(findings[i]) for i in idxs}
        # Fullest quote first; input order breaks ties, so of two equal line-sets the earlier wins.
        # A finding matched to a known one takes its container's place instead of being dropped; two never merge.
        kept: List[int] = []
        replaced: list = []  # (line set, survivor) of hosts a matched quote replaced; they still contain later quotes
        absorbed: dict = {}
        for i in sorted(idxs, key=lambda i: (-len(line_sets[i]), i)):
            gone = next(
                (s for r, s in replaced if line_sets[i] <= r),
                None,
            )
            if (
                gone is not None
                and not _is_known(findings[i])
                and _has_substantive_line(line_sets[i])
            ):
                dropped.add(i)
                absorbed.setdefault(gone, []).append(i)
                continue
            host = next((k for k in kept if line_sets[i] <= line_sets[k]), None)
            if host is None or not _has_substantive_line(line_sets[i]):
                kept.append(i)
            elif _is_known(findings[i]) and _is_known(findings[host]):
                kept.append(i)
            elif _is_known(findings[i]):
                kept[kept.index(host)] = i
                dropped.add(host)
                absorbed[i] = absorbed.pop(host, []) + [host]
                replaced.append((line_sets[host], i))
            else:
                dropped.add(i)
                absorbed.setdefault(host, []).append(i)
        for survivor, merged in absorbed.items():
            _log_collapse_group(
                "contained_excerpt",
                findings[survivor],
                [findings[i] for i in merged],
            )

    return [f for i, f in enumerate(findings) if i not in dropped]


def _merge_overlapping_spans(findings: List[Finding], contents: dict) -> List[Finding]:
    """Merge same-CWE findings in one file whose located quotes share a line unique in that file.

    Re-reports that quote different parts of one handler (its decorator, then its query) share no excerpt, so neither
    earlier pass sees them as one. A shared line counts only when :func:`_is_structural_line` is false for it. The kept
    finding is the verified one, then the one on the lowest line, then the first.
    """
    counts = {
        file: Counter(ln.strip() for ln in text.splitlines())
        for file, text in contents.items()
        if text
    }
    kept: List[Finding] = []
    members: List[List[Finding]] = []
    owner: dict = {}
    for f in findings:
        keys: set = set()
        if f.file in counts and f.anchor_status in (
            _ANCHOR_VERIFIED,
            _ANCHOR_CORRECTED,
        ):
            keys = {
                (f.cwe, f.file, ln.strip())
                for ln in f.excerpt.splitlines()
                if not _is_structural_line(ln) and counts[f.file][ln.strip()] == 1
            }
        hit = min((owner[k] for k in keys if k in owner), default=None)
        if hit is None:
            hit = len(kept)
            kept.append(f)
            members.append([f])
        elif _is_known(f) and _is_known(kept[hit]):
            hit = len(kept)
            kept.append(f)
            members.append([f])
        else:
            members[hit].append(f)
            if _merge_rank(f) < _merge_rank(kept[hit]):
                kept[hit] = f
        owner.update(dict.fromkeys(keys, hit))
    for survivor, group in zip(kept, members):
        if len(group) > 1:
            _log_collapse_group(
                "overlapping_span",
                survivor,
                [f for f in group if f is not survivor],
            )
    return kept


def _log_collapse_group(reason: str, survivor: Finding, merged: List[Finding]) -> None:
    """One log line per merge :func:`_collapse_after_reanchor` makes."""
    log_merge(_log, "bl_collapse_after_reanchor group", reason, survivor, merged)


def _merge_rank(finding: Finding) -> tuple:
    return (
        not _is_known(finding),
        finding.anchor_status != _ANCHOR_VERIFIED,
        finding.line,
    )


def _collapse_after_reanchor(
    findings: List[Finding], contents: Optional[dict] = None
) -> List[Finding]:
    """Re-apply the exact-dedup key AFTER anchor correction, keeping the first of each group in input order.

    WHY A SECOND PASS. Dedup (`BlDedupFindings`) never reads the source files, so the only line it can key on is the one
    the MODEL claimed - and the model claims a different line each time it re-reports the SAME defect, so the re-reports
    land in different line buckets and all survive dedup.
    `BlWriteSastReport._verify_anchors` runs a stage later, reads the file, and corrects them all to the one real line,
    where their keys become identical. Collapsing again here, once the lines are real, is the only place that can see
    them as one.

    WHY IT IS SAFE FOR REAL DUPLICATION. N genuinely copy-pasted sites quote identical code but sit at N different
    lines, and `_find_excerpt_line` resolves each finding to the occurrence NEAREST its own hint - so real sites keep N
    distinct lines and survive, while N re-reports of a single site all converge on that site's one line and collapse.
    Findings whose excerpt was never located stay `unverified` on their claimed lines and are likewise left alone.
    """
    kept: List[Finding] = []
    seen: dict = {}
    absorbed: dict = {}
    for f in findings:
        key = f.dedup_key()
        if key in seen:
            # A copy matched to a known finding replaces an unmatched one; two matched copies are kept apart.
            if _is_known(f) and _is_known(kept[seen[key]]):
                kept.append(f)
            elif _is_known(f):
                absorbed.setdefault(key, []).append(kept[seen[key]])
                kept[seen[key]] = f
            else:
                absorbed.setdefault(key, []).append(f)
            continue
        seen[key] = len(kept)
        kept.append(f)
    for key, merged in absorbed.items():
        _log_collapse_group("exact_key", kept[seen[key]], merged)
    # Second pass over the exact-key survivors: re-reports that quote a longer or shorter span of
    # the same site keep distinct exact keys, so only line-set containment can see them as one.
    # Running it after (never instead of) the exact pass makes the result strictly more collapsed.
    # Last, quotes of different parts of one handler; ``contents`` holds the file texts read by
    # `_verify_anchors`.
    kept = _merge_overlapping_spans(_collapse_contained_excerpts(kept), contents or {})
    return _merge_findings_by_sink(kept)


def _fingerprint_of(finding: Finding) -> str:
    """The location-independent identity of a finding: its normalized code excerpt, or a body prefix when the pass that
    produced it emits no excerpt."""
    return finding.norm_excerpt or finding.text[:200]


# A function or method declaration: Python/Ruby/Elixir, Go, JS/TS/PHP functions, JS/TS function or arrow assignments,
# Java/C#/Kotlin methods (a return type, modifier or `fun` before the name), and JS/TS class methods.
_DECL_RES = tuple(
    re.compile(p)
    for p in (
        r"^\s*(?:async\s+)?defp?\s+(?:self\.)?([A-Za-z_]\w*[?!]?)",
        r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)",
        r"^\s*(?:(?:export|default|public|private|protected|static|abstract|final|async)\s+)*function\s*\*?\s*([\w$]+)",
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([\w$]+)\s*(?::[^=]+)?=\s*(?:async\s+)?"
        r"(?:function\b|\([^)]*(?:$|\)\s*(?::[^=]+)?=>)|[\w$]+\s*=>)",
        r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|override|async|suspend|open|virtual"
        r"|synchronized)\s+)*(?:fun\s+|(?!(?:return|new|else|throw|await|yield|if|elif|while|for|assert|raise|not"
        r"|puts|print|echo|when|with|except|go|defer|case|lock|using)\b)"
        r"[\w<>\[\],.?]+\s+)([A-Za-z_]\w*)\s*\([^;]*$",
        r"^\s*(?:(?:async|static|get|set)\s+)*([\w$]+)\s*\([^)]*\)\s*\{\s*$",
    )
)

_NOT_A_NAME = frozenset(
    {"if", "for", "while", "switch", "catch", "function", "return", "foreach", "elseif"}
    | {"synchronized", "lock", "using", "with", "except"}
)

_DECORATOR_RE = re.compile(r"^\s*(?:@|\[\w[^\]]*\]\s*$)")

_MODULE_SCOPE = "<module>"


def _declared_name(line: str) -> str:
    for rx in _DECL_RES:
        m = rx.match(line)
        if m and m.group(1) not in _NOT_A_NAME:
            return m.group(1)
    return ""


def _enclosing_function(text: str, line: int) -> str:
    """The function declared at or around ``line``: below a decorator, else the nearest less-indented one above."""
    lines = text.splitlines()
    if not 1 <= line <= len(lines):
        return _MODULE_SCOPE
    at = lines[line - 1]
    if _DECORATOR_RE.match(at):
        return next(
            filter(None, map(_declared_name, lines[line : line + 10])), _MODULE_SCOPE
        )
    depth = len(at) - len(at.lstrip())
    for n in range(line - 1, -1, -1):
        name = _declared_name(lines[n])
        if name and (n == line - 1 or len(lines[n]) - len(lines[n].lstrip()) < depth):
            return name
    return _MODULE_SCOPE


def _is_known(finding: Finding) -> bool:
    """True when the writer matched ``finding`` to a known finding (see `_match_known`)."""
    return "_known" in finding.raw


# Counters tried when matching a known entry by the hash of its signature; GitLab stores only the hash, not the k.
_MAX_HASHED_K = 16

_SHA1_HEX = re.compile(r"[0-9a-f]{40}")


def _signature_of(file: str, fn: str, k: int, cwe: str) -> str:
    """The one place a ``scope_offset`` signature is built from its location."""
    return f"{file}|{fn}[{k}]:{cwe}"


def _counter_of(signature: Any) -> Optional[int]:
    """The ``[k]`` of a signature string, or ``None``."""
    m = re.search(r"\[(\d+)\]:\w*$", str(signature or ""))
    return int(m.group(1)) if m else None


def _signature_counters(file: str, fn: str, cwe: str) -> dict[str, int]:
    """Index the possible signature hashes for the finding's own file, function and CWE."""
    return {
        hashlib.sha1(
            _signature_of(file, fn, k, cwe).encode(), usedforsecurity=False
        ).hexdigest(): k
        for k in range(_MAX_HASHED_K + 1)
    }


def _tracked_location(finding: Finding) -> Optional[tuple[str, int]]:
    """Where the finding is tracked: its located flow sink, else its located anchor; ``None`` if neither is located."""
    sink = flow_sink(finding.raw)
    if sink:
        return sink
    if _anchor_status_of(finding) in (_ANCHOR_VERIFIED, _ANCHOR_CORRECTED):
        return finding.file, finding.line
    return None


def _merge_findings_by_sink(findings: List[Finding]) -> List[Finding]:
    """``merge_by_sink`` over the findings' dicts, which it annotates in place; the survivors come back as findings."""
    by_raw = {id(f.raw): f for f in findings}
    return [by_raw[id(raw)] for raw in merge_by_sink([f.raw for f in findings])]


def _match_one(
    f: Finding,
    file: str,
    fn: str,
    signature: Optional[str],
    known: List[dict],
    used: set,
    tier: int,
    signature_counters: Callable[[str, str, str], dict[str, int]],
) -> Finding:
    """Link ``f`` to the first unused known finding its tier matches, by code and never by the model's wording.

    Tier 0 is the same normalized excerpt in the same file and enclosing function with the same ``scope_offset``
    signature, tier 1 the excerpt alone, tier 2 the signature alone and tier 3 the signature's hash at any counter
    (tier 2 takes a hash only at the finding's own counter, so the hash search never steals a sibling's entry). Each
    names one site, so a similar finding elsewhere never matches. An entry without a function never matches by
    excerpt. An excerpt or plain-signature match needs the entry's file to equal the tracked file. A hash names its
    own file, so it matches across files. Returns ``f`` itself when nothing matches, else a copy carrying
    ``known_finding_id`` and the private ``_known`` entry.
    """
    excerpt = f.norm_excerpt
    cwe = f.cwe
    own_k = _counter_of(signature)

    def same_code(k: dict) -> bool:
        return bool(
            excerpt
            and k.get("file") == file
            and k.get("function") == fn
            and Finding.from_dict(k).norm_excerpt == excerpt
        )

    def hashed_counter(k: dict) -> Optional[int]:
        sha = k.get("signature_sha")
        if not isinstance(sha, str) or not sha:
            return None
        counter = signature_counters(file, fn, cwe).get(sha)
        # Reservations change as entries are assigned, so check them outside the cache.
        if counter is None or (file, fn, cwe, counter) in used:
            return None
        return counter

    def same_site(k: dict, own_counter: bool = False) -> bool:
        if signature and k.get("file") == file and k.get("signature") == signature:
            return True
        counter = hashed_counter(k)
        return counter is not None and (not own_counter or counter == own_k)

    rule = (
        lambda k: same_code(k) and same_site(k),
        same_code,
        lambda k: same_site(k, own_counter=True),
        same_site,
    )[tier]
    hits = [k for k in known if id(k) not in used and k.get("id") and rule(k)]
    if not hits:
        return f
    # Prefer an entry in the tracked file, then the one whose counter is the finding's own, so entries listed in
    # another order cannot swap.
    hit = min(
        hits,
        key=lambda k: (
            k.get("file") != file,
            k.get("signature") != signature,
            hashed_counter(k) != own_k,
        ),
    )
    used.add(id(hit))
    counter = hashed_counter(hit)
    pinned = hit
    if counter is not None:
        # The pinned counter comes from the matched hash, so the old one is reused; the CWE stays the finding's own,
        # or the emitted signature would stop hashing to the stored one.
        used.add((file, fn, cwe, counter))
        pinned = {
            **hit,
            "signature": _signature_of(file, fn, counter, cwe),
            "cwe": "",
        }
    return Finding.from_dict({**f.raw, "known_finding_id": hit["id"], "_known": pinned})


def _match_known(
    findings: List[Finding], sources: dict, known: List[dict]
) -> List[Finding]:
    """The findings with ``known_finding_id`` set on each located one that matches a ``known`` one.

    Runs right after anchor verification and before any merge, so a merge can see which findings are known. Each tier
    runs over every located finding before the next, so neither a finding inserted above a known one nor the order of
    the model's output decides who takes an entry.
    """
    located = _located(findings, sources)
    # Only the first of each exact group is numbered and matched, so a re-report never claims a second entry.
    first: list = []
    seen: set = set()
    for t in located:
        key = findings[t[3]].dedup_key()
        if key not in seen:
            seen.add(key)
            first.append(t)
    provisional = _number_signatures(findings, first)
    used: set = set()
    out = list(findings)
    # Visited by site, never by the model's output order, so a hash that fits several findings has one winner.
    by_site = sorted(
        first,
        key=lambda t: (t[0], t[1], t[2], _fingerprint_of(findings[t[3]]), t[3]),
    )
    signature_counters = cache(_signature_counters)
    for tier in (0, 1, 2, 3):
        for file, fn, _, i in by_site:
            if not _is_known(out[i]):
                out[i] = _match_one(
                    out[i],
                    file,
                    fn,
                    provisional[i],
                    known,
                    used,
                    tier,
                    signature_counters,
                )
    unmatched = sum(1 for k in known if k.get("signature_sha") and id(k) not in used)
    if unmatched:
        _log.info("bl_write_sast_report known_findings unmatched", count=unmatched)
    return out


def _apply_pins(findings: List[Finding]) -> List[Finding]:
    """Each matched finding with its title, severity, CWE and ``[k]`` pinned to its known finding; the CWE changes only
    when the finding states ``cwe_change_reason``."""
    out: List[Finding] = []
    for f in findings:
        hit = f.raw.get("_known")
        if not hit:
            out.append(f)
            continue
        pins: dict = {}
        k = _counter_of(hit.get("signature"))
        if k is not None:
            pins["_pinned_k"] = k
        for field in ("title", "severity"):
            if hit.get(field):
                pins[field] = hit[field]
        cwe = Finding.from_dict(hit).cwe
        if cwe and not f.raw.get("cwe_change_reason"):
            pins["cwe"] = f"CWE-{cwe}"
        out.append(Finding.from_dict({**f.raw, **pins}))
    return out


def _usable_known(raw: Any) -> List[dict]:
    """The known findings with a file, an id or a hex ``signature_sha`` (the id defaults to the hash) and a
    ``signature``, ``signature_sha`` or ``function`` to match on, one per id in order of first appearance (the last
    entry of an id wins its slot); the rest are counted in the log, not raised."""
    items = coerce_to_list(raw)
    usable: dict = {}
    for k in items:
        sha = k.get("signature_sha") if isinstance(k, dict) else None
        kid = k.get("id") or sha if isinstance(k, dict) else None
        if (
            kid
            and isinstance(kid, (str, int))
            and not isinstance(kid, bool)
            and k.get("file")
            and (k.get("signature") or sha or k.get("function"))
            and (sha is None or _SHA1_HEX.fullmatch(str(sha)))
        ):
            usable[str(kid)] = {**k, "id": str(kid)}
    empty = isinstance(raw, str) and json_or_none(raw) in ([], {})
    dropped = len(items) - len(usable) or (bool(raw) and not items and not empty)
    if dropped:
        _log.info("bl_write_sast_report known_findings dropped", count=int(dropped))
    return list(usable.values())


def _number_signatures(findings: List[Finding], located: list) -> List[Optional[str]]:
    """The signatures of the ``located`` (file, function, (line, anchor file, anchor line), index) findings; a pinned
    ``[k]`` overrides the count."""
    out: List[Optional[str]] = [None] * len(findings)
    keys = {i: (file, fn, findings[i].cwe) for file, fn, _, i in located}
    taken = {
        (keys[i], findings[i].raw["_pinned_k"])
        for *_, i in located
        if findings[i].raw.get("_pinned_k") is not None
    }
    seen: Counter = Counter()
    for _, _, _, i in sorted(
        located, key=lambda t: (keys[t[3]], t[2], _fingerprint_of(findings[t[3]]), t[3])
    ):
        key = keys[i]
        k = findings[i].raw.get("_pinned_k")
        if k is None:
            while (key, seen[key]) in taken:
                seen[key] += 1
            k = seen[key]
            seen[key] += 1
        out[i] = _signature_of(key[0], key[1], k, key[2])
    return out


def _located(findings: List[Finding], sources: dict) -> list:
    """(file, function, (line, anchor file, anchor line), index) of each finding's tracked location in a read file."""
    located = []
    for i, f in enumerate(findings):
        loc = _tracked_location(f)
        if loc and (text := sources.get(loc[0])):
            file, line = loc
            fn = _enclosing_function(text, line)
            located.append((file, fn, (line, f.file, f.line), i))
    return located


def _tracking_signatures(findings: List[Finding], sources: dict) -> List[Optional[str]]:
    """Each finding's ``scope_offset`` value, ``<file>|<function>[<k>]:<cwe>``; ``None`` if its tracked file was unread.

    ``k`` numbers the same-CWE findings in one function by tracked line, never by model output order. Findings
    matched earlier by `_match_known` carry a pinned ``k`` (see `_apply_pins`) that the numbering keeps.
    """
    return _number_signatures(findings, _located(findings, sources))


def _shared_fingerprints(findings: List[Finding]) -> set:
    """The (file, fingerprint) pairs carried by MORE THAN ONE finding.

    N separate sites that miss the same control quote near-identical (often byte-identical) code, so they collide on
    this pair. The caller disambiguates exactly those with the line number, leaving every other finding's ID line-free.

    THE CWE IS DELIBERATELY ABSENT FROM THIS KEY, AND MUST STAY ABSENT. This key has to be the SAME key the ID is
    built from in :meth:`BlWriteSastReport._build_report`, which excludes the CWE (the reason is documented there).
    Keying the collision detector on the CWE while the ID ignores it is a silent-collision bug: two findings differing
    ONLY by CWE would hash to the SAME id, yet count as two separate keys here, so neither would get a disambiguating
    line - two vulnerabilities arriving as one.
    """
    counts: dict = {}
    for f in findings:
        key = (f.file, _fingerprint_of(f))
        counts[key] = counts.get(key, 0) + 1
    return {k for k, n in counts.items() if n > 1}


def _find_excerpt_line(content: str, excerpt: str, hint: int = 0) -> int:
    """1-based line where `excerpt` first appears in `content`, matched on whitespace-collapsed text (LLM excerpts
    rarely preserve exact indentation).

    LLM-emitted line numbers are often wrong, but the COPIED code is reliable —
    so we locate the code and trust that line. When the excerpt matches several
    lines, pick the one closest to the LLM's `hint` line (its region guess is
    usually roughly right even when the exact number isn't). Returns 0 if not
    found (caller then keeps the LLM line).

    KEY CHOICE IS THE WHOLE GAME. A multi-line excerpt almost never matches ONE
    source line once collapsed, so the fallback key decides the anchor. A quote
    very often opens on a bare decorator, annotation or attribute (of the
    `@post_only` / `[MustBeSignedIn]` shape) that recurs at many unrelated sites
    in the same file, so keying on the first line and resolving by the unreliable
    hint lands the finding on an arbitrary same-annotation neighbour — possibly
    the correctly guarded sibling. Once two findings are re-anchored onto one
    line, :func:`_collapse_after_reanchor` merges them and one is deleted.

    So try EVERY substantive line of the excerpt as a key, not just the first, and
    prefer a key that pins exactly ONE location — a signature or call line
    identifies a site, a bare annotation does not. Only if no key is unique do we
    fall back to the fewest-match key and the hint.
    """
    if not excerpt or not excerpt.strip() or not content:
        return 0
    norm_lines = [
        WHITESPACE_RUN.sub(" ", ln.strip().lower()) for ln in content.splitlines()
    ]
    # Match keys in priority order: the whole normalized excerpt first (an exact
    # single-line quote should always win), then each substantive excerpt line.
    keys = [WHITESPACE_RUN.sub(" ", excerpt.strip().lower())]
    for raw in excerpt.splitlines():
        stripped = raw.strip()
        if stripped and not _is_structural_line(stripped):
            keys.append(WHITESPACE_RUN.sub(" ", stripped.lower()))
    fewest: List[int] = []
    for key in keys:
        matches = [i + 1 for i, nl in enumerate(norm_lines) if key in nl]
        if not matches:
            continue
        if len(matches) == 1:
            return matches[0]
        if not fewest or len(matches) < len(fewest):
            fewest = matches
    if fewest:
        if hint:
            return min(fewest, key=lambda m: abs(m - hint))
        return fewest[0]
    return 0


def _scanned_excerpt(text: str, excerpt: str, line: int) -> str:
    """The scanned file's own lines at ``line``, as many as ``excerpt`` has, aligned on the quote line found there."""
    quote, lines = excerpt.strip().splitlines(), text.splitlines()
    if not quote or not 1 <= line <= len(lines):
        return ""
    at = WHITESPACE_RUN.sub(" ", lines[line - 1].strip().lower())
    keys = [WHITESPACE_RUN.sub(" ", q.strip().lower()) for q in quote]
    hits = [i for i, q in enumerate(keys) if q in at and not _is_structural_line(q)]
    start = max(line - 1 - (hits[0] if hits else 0), 0)
    return "\n".join(lines[start : start + len(quote)])


# --------------------------------------------------------------------------- #
# ANCHOR VERIFICATION
#
# A finding's LINE is the coordinate everything downstream binds on: a scorer
# matches a finding to a known vulnerability by file + class + line window, and
# a reviewer reads the line to find the code. It is also the field the
# reviewing model is worst at, and a mislocated finding counts as a miss and a
# false positive at once.
#
# Checking the finding's quoted code against the file yields one of three
# materially different outcomes:
#
#   1. the quote was found AT the claimed line          -> the anchor is located
#   2. the quote was found ELSEWHERE in the same file   -> the anchor was WRONG
#                                                          and has been corrected
#   3. there is no usable quote, or the quote is not in the file at all
#                                                       -> the anchor is a CLAIM
#                                                          and nothing checked it
#
# Case 3 is structural, not accidental: a detection pass whose output contract
# carries no excerpt produces anchors that cannot be checked. Collapsing case 3
# into case 1 hides a real defect behind a bad coordinate; dropping case 3
# would discard a correct security finding. So the state is recorded per
# finding: logged per finding, counted in the report's scan.messages, and,
# for case 3, stated in that finding's description.
#
# WHAT THIS IS NOT. This makes mislocation DETECTABLE and, where the quote
# locates it, correctable. It says nothing about whether a finding is right,
# and a corrected line is not an accuracy figure. A line that matches the
# quote may still differ from the anchoring convention a scorer uses (defect
# statement versus enclosing declaration); that is a binding-side question and
# is not addressed here.
# --------------------------------------------------------------------------- #

_ANCHOR_VERIFIED = "verified"

_ANCHOR_CORRECTED = "corrected"

_ANCHOR_UNVERIFIED = "unverified"

#: Keys of the per-finding audit log record (see :func:`_audit_record`). The
#: anchor state is internal: it is logged, never put in the report.
_ANCHOR_DETAIL_KEY = "bl_anchor_status"

_ANCHOR_REASON_DETAIL_KEY = "bl_anchor_unverified_reason"

_ANCHOR_CLAIMED_DETAIL_KEY = "bl_anchor_claimed_line"

_ANCHOR_CLAIMED_FILE_DETAIL_KEY = "bl_anchor_claimed_file"

#: Every anchor disclosure in ``scan.messages`` starts with this, so a reader
#: (and the coverage tests) can tell it apart from the coverage sentences.
_ANCHOR_MESSAGE_PREFIX = "Location check:"

_ANCHOR_NO_FILE = "the finding carries no file path, so nothing could be checked"

_ANCHOR_NO_EXCERPT = (
    "the pass that produced this finding emitted no code excerpt, so its line "
    "could not be checked against the file"
)

_ANCHOR_UNREADABLE = "the file could not be read back, so the line was not checked"

_ANCHOR_EXCLUDED = "Duo is not allowed to read this file, so the line was not checked"

_ANCHOR_NOT_PRESENT = (
    "the quoted code does not appear anywhere in this file, so the reported line "
    "is the model's claim and nothing confirms it"
)

_ANCHOR_RAISED = "anchor verification raised while checking this finding"

_ANCHOR_NO_CLAIM = (
    "the finding carried no line number; the anchor was located from its quote"
)

_ANCHOR_NOT_RUN = "anchor verification did not run for this report"


def _mark_anchor(
    finding: Finding,
    status: str,
    reason: str = "",
    claimed_line: Optional[int] = None,
) -> Finding:
    """The finding with its anchor outcome recorded ON it."""
    # The claimed line only when the model actually stated one. `Finding.line`
    # is 0 for a finding that carried none, and writing `anchor_claimed_line: 0`
    # would assert a claim of line 0 that was never made.
    return finding.with_changes(
        anchor_status=status,
        anchor_reason=reason or None,
        anchor_claimed_line=claimed_line or None,
    )


def _anchor_status_of(finding: Finding) -> str:
    """The recorded outcome, defaulting to UNVERIFIED.

    An unannotated finding is one verification never saw - ``_verify_anchors``
    is best-effort and ``_execute`` swallows its failure - and "not checked"
    must not read as "checked and fine".
    """
    status = finding.anchor_status.strip().lower()
    return status if status in _ANCHOR_STATES else _ANCHOR_UNVERIFIED


_ANCHOR_STATES = (_ANCHOR_VERIFIED, _ANCHOR_CORRECTED, _ANCHOR_UNVERIFIED)

#: Appended to the description of a finding whose line the location check could not verify. The anchor state itself
#: stays out of the report; this is what it means for the reader of that one finding.
UNVERIFIED_LINE_NOTE = "This line could not be matched to the quoted code; the issue may be elsewhere in the file."


def _add_line_note(finding: Finding, vuln: dict) -> None:
    """Add :data:`UNVERIFIED_LINE_NOTE` as the last paragraph of ``vuln``'s description when its line is unverified."""
    if _anchor_status_of(finding) != _ANCHOR_UNVERIFIED:
        return
    body = vuln["description"]
    vuln["description"] = (
        f"{body}\n\n{UNVERIFIED_LINE_NOTE}" if body else UNVERIFIED_LINE_NOTE
    )


def _anchor_audit(finding: Finding) -> dict:
    """The anchor state, for the per-finding audit log.

    Recorded for EVERY finding, including verified ones. Recording only the bad cases would make absence mean "fine".
    """
    status = _anchor_status_of(finding)
    audit = {_ANCHOR_DETAIL_KEY: status}
    if status == _ANCHOR_UNVERIFIED:
        audit[_ANCHOR_REASON_DETAIL_KEY] = finding.anchor_reason or _ANCHOR_NOT_RUN
    if status == _ANCHOR_CORRECTED and finding.anchor_claimed_line:
        audit[_ANCHOR_CLAIMED_DETAIL_KEY] = finding.anchor_claimed_line
    if finding.claimed_file:
        audit[_ANCHOR_CLAIMED_FILE_DETAIL_KEY] = finding.claimed_file
    return audit


def _anchor_message(findings: List[Finding]) -> dict:
    """The scan-level ``scan.messages`` entry for the run's anchor outcomes.

    Per-vulnerability detail answers "is THIS line trustworthy"; this answers "how much of this report is located and
    how much is claimed", so a wholly mis-anchored run cannot read as a clean one.
    """
    counts = dict.fromkeys(_ANCHOR_STATES, 0)
    for f in findings:
        counts[_anchor_status_of(f)] += 1
    total = len(findings)
    body = (
        f"{_ANCHOR_MESSAGE_PREFIX} of {total} findings, "
        f"{counts[_ANCHOR_VERIFIED]} were found at the reported line, "
        f"{counts[_ANCHOR_CORRECTED]} were moved to the line where the quoted code "
        f"is, and {counts[_ANCHOR_UNVERIFIED]} could not be checked."
    )
    if counts[_ANCHOR_UNVERIFIED] or counts[_ANCHOR_CORRECTED]:
        return {
            "level": "warn",
            "value": (
                f"{body} A finding whose line could not be checked may still be "
                f"real, but its line may be wrong."
            ),
        }
    return {"level": "info", "value": body}


#: Keys of the triage decision in the per-finding audit log record.
_TRIAGE_CLAUSE_DETAIL_KEY = "bl_triage_clause"

_TRIAGE_VERDICT_DETAIL_KEY = "bl_triage_verdict"

#: Emitted when a reported finding carries no triage annotation at all. Absence
#: of the key would read as "adjudicated and fine".
_TRIAGE_NOT_RECORDED = (
    "no triage annotation on this finding: either it never passed through the "
    "triage stage, or the adjudicator returned it without a verdict"
)

#: Emitted when the adjudicator gave a verdict but named no clause. The verdict
#: is real and the reason is missing -- a different fact from either of the
#: cases above, and it must not borrow their wording.
_TRIAGE_CLAUSE_UNSPECIFIED = (
    "the adjudicator returned a verdict but named no clause, so which criterion "
    "it applied is unrecorded"
)


def _triage_audit(finding: Finding) -> dict:
    """The triage decision, for the per-finding audit log.

    Recorded for EVERY finding, annotated or not, for the same reason as :func:`_anchor_audit`: a key that appears only
    in the interesting cases makes its absence mean "fine".

    Every finding that reaches here is a survivor -- ``_record_triage_verdicts`` has already removed the DROPs -- so the
    verdict is KEEP or nothing. It is still recorded, because "adjudicated KEEP under KEEP-incorrect-guard" and "never
    adjudicated" are different claims about the same reported line.
    """
    verdict = finding.verdict
    # Model-written text bound for the service log: redacted before truncation, like the sibling triage logger.
    clause = str(redact_secrets(finding.clause, "bl_write_sast_report"))[
        :TRIAGE_CLAUSE_MAX
    ]
    if not verdict and not clause:
        return {_TRIAGE_CLAUSE_DETAIL_KEY: _TRIAGE_NOT_RECORDED}
    audit = {_TRIAGE_CLAUSE_DETAIL_KEY: clause or _TRIAGE_CLAUSE_UNSPECIFIED}
    if verdict:
        audit[_TRIAGE_VERDICT_DETAIL_KEY] = verdict
    return audit


def _audit_record(finding: Finding) -> dict:
    """The finding's anchor and triage state: pipeline internals, logged once per finding and kept out of the report.

    The report is read by the customer, so these are not put in ``vulnerability.details``. The log line carries the
    same information, keyed by the vulnerability id.
    """
    return {**_anchor_audit(finding), **_triage_audit(finding)}


# --------------------------------------------------------------------------- #
# SCAN COVERAGE DISCLOSURE
#
# Caps truncate a scan: discovery may dispatch only some of the review units,
# and triage only some of the candidate findings. Those figures must travel
# with `gl-sast-report.json`, the artifact a reader is actually handed, or a
# capped scan reads as a complete one.
#
# WHERE IT GOES. The GitLab SAST report schema this tool emits (pinned in
# `_REPORT_SCHEMA_VERSION`) provides a purpose-built channel for exactly
# this: `scan.messages`, an array of `{level, value}` objects where `level` is
# one of `info` / `warn` / `fatal` and `value` is a non-empty string. The
# schema describes the property as "Communication intended for the initiator of
# a scan." It is the least invasive VALID location — it needs no new top-level
# property, no field the schema does not define, and no version bump beyond the
# 15.2.2 that `partial_scan` already requires.
#
# WHAT IT SAYS. The numbers are not re-derived here: each fan-out stage
# publishes its counts to `context:<stage>.coverage`, which is passed to this
# tool. This layer words them and decides the level: what a stage covered is
# `info`, a cap that actually bound is `warn`. When no stage reported at all,
# the report says THAT rather than stay silent and read as complete.
#
# WHAT WAS LOOKED AT. Every scan whose reviewed set is known lists it in
# `scan.reviewed_files`, an extra array the 15.2.x schema permits (`[]` when
# nothing was reviewed; omitted when unknown). Only `target_files` scans also set
# `partial_scan`. GitLab honors the list for the BLSA scanner only.
# --------------------------------------------------------------------------- #

_COVERAGE_UNAVAILABLE = (
    "Scan coverage was not reported for this run: how many files were reviewed, "
    "and how many were discovered but never opened, is unknown. This report must "
    "not be read as covering the whole repository."
)


def _model_name() -> str:
    """The model this run's prompts used, or "" when the run carried no model metadata.

    The flow sets no per-step model, so every review prompt resolves the request's default, and this
    reads that same default (`get_model_metadata`, after routing). A step that started naming its own
    model would need this to follow it. ``None`` means no metadata reached the service and the prompt
    registry used a default of its own: the writer cannot name that model, so it says nothing.
    """
    metadata = get_model_metadata()
    if metadata is None:
        return ""
    # A blank friendly name falls back to the name models.yml gives the model.
    friendly_name = (metadata.friendly_name or "").strip()
    return friendly_name or metadata.llm_definition.name.strip()


def _model_detail(model: str, scan_effort: Optional[str]) -> str:
    """The `Model` value: ``Claude Sonnet 5.5 (low scan effort)``, or the bare name when no effort is known.

    The effort is the scan setting that capped the review, checked against `SCAN_EFFORT_TIERS`, the
    table the flow's caps come from, so an unrecognised value is left out rather than echoed back to
    a customer.
    """
    if not model:
        return ""
    effort = scan_effort.strip().lower() if isinstance(scan_effort, str) else ""
    if effort in SCAN_EFFORT_TIERS:
        return f"{model} ({effort} scan effort)"
    return model


def _add_model_row(vuln: dict, model: str) -> None:
    """Add the `Model` row to ``vuln``.

    Never from the finding's own `details`: that dict is model output, and a value that is not a typed row
    makes the whole report schema-invalid. `_build_report` creates `vuln` without `details`, so this sets
    it; a stage that adds another row later must merge into this one.
    """
    vuln["details"] = {
        _MODEL_DETAIL_NAME: {"type": "text", "name": _MODEL_DETAIL_NAME, "value": model}
    }


def _coverage_record(raw: Any) -> Optional[dict]:
    """One stage's coverage record, tolerant of a JSON-string context value."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


def _stage_name(label: Optional[str], *, capitalize: bool = False) -> str:
    """How a coverage sentence refers to the stage: its label when set, else "this stage"."""
    if label:
        return f"The {label}" if capitalize else f"the {label}"
    return "This stage" if capitalize else "this stage"


#: The two passes that fan out over discovered file groups. They cap the same units, so a bound cap
#: on either is one scan-limit fact.
_FILE_GROUP_NOUN = "file groups"

#: What raising the level looks like from each level. The top one already reviews the most.
_EFFORT_ADVICE = {
    "low": "Set BL_SCAN_EFFORT to standard or high to review more.",
    "standard": "Set BL_SCAN_EFFORT to high to review more.",
}

#: Where a reader sees what each effort level reviews.
_SCAN_EFFORT_DOCS = "https://docs.gitlab.com/user/application_security/business_logic_scanning/#configure-a-scan"


def _truncation_sentence(
    noun: str, emitted: int, dispatched: int, scan_effort: Optional[str] = None
) -> str:
    """The warning for a cap that bound.

    A file-group cap names `BL_SCAN_EFFORT` and where its levels are described, so the reader can act on
    it, and points at the next level up unless the scan already ran at the highest. Any other stage keeps
    the plain sentence: a cap over findings is not wired to an effort level, and quoting one would
    describe the wrong units.
    """
    sentence = (
        f"The scan limit was reached: {dispatched} of {emitted} {noun} were "
        f"sent for review; {emitted - dispatched} were never reviewed."
    )
    if noun != _FILE_GROUP_NOUN:
        return sentence
    effort = scan_effort.strip().lower() if isinstance(scan_effort, str) else ""
    if effort in SCAN_EFFORT_TIERS:
        ran, advice = (
            f" This scan ran at the {effort} effort level.",
            _EFFORT_ADVICE.get(effort, ""),
        )
    elif effort:
        ran, advice = (
            f' BL_SCAN_EFFORT was set to "{effort}", which is not a level, so this scan used the default cap.',
            "",
        )
    else:
        ran, advice = "", "Set BL_SCAN_EFFORT higher to review more."
    tail = " ".join(part for part in (ran.strip(), advice) if part)
    return (
        f"{sentence} BL_SCAN_EFFORT (low, standard, high) sets how many file groups "
        f"a scan reviews. {tail} Coverage per effort level is described in the docs: "
        f"{_SCAN_EFFORT_DOCS}"
    )


def _file_group_cap_bound(
    coverage: Optional[List[Any]], scan_effort: Optional[str]
) -> bool:
    """Whether a file-group cap bound at a declared effort, so its warning names the level.

    Read from the same facts `_truncation_sentence` uses, never from its wording: a cap that bound
    on a file-group stage, at an effort level the table declares.
    """
    effort = scan_effort.strip().lower() if isinstance(scan_effort, str) else ""
    if effort not in SCAN_EFFORT_TIERS:
        return False
    for raw in coverage or []:
        record = _coverage_record(raw)
        if not record or record.get("unit_noun") != _FILE_GROUP_NOUN:
            continue
        emitted, dispatched = record.get("emitted"), record.get("dispatched")
        # A stage turned off dispatched nothing and its warning says so, without the level.
        if (
            isinstance(emitted, int)
            and isinstance(dispatched, int)
            and dispatched > 0
            and emitted > dispatched
        ):
            return True
    return False


def _model_line(
    model: str, scan_effort: Optional[str], *, states_the_level: bool
) -> str:
    """The `scan.messages` value: the model alone when another line names the level, else model and level."""
    return model if states_the_level else _model_detail(model, scan_effort)


def _coverage_sentences(
    *,
    noun: str,
    emitted: Optional[int],
    dispatched: int,
    completed: int,
    errored: int,
    unread: int = 0,
    stage_label: Optional[str] = None,
    scan_effort: Optional[str] = None,
    refused: int = 0,
) -> dict:
    """Human-readable coverage sentences for the stage: `summary`, and `truncation`/`loss` when they apply.

    `truncation` fires when fewer units were dispatched than the pre-cap
    `emitted`. A cap that BOUND is a choice worth disclosing. A cap of 0
    (`dispatched == 0`) is a tier turning the stage off, and gets its own
    sentence. `loss` fires when units were discarded unread, which is a defect,
    and is kept separate so the two never read alike. A `stage_label` names the stage in the `summary` and
    stage-off sentences; without one they say "this stage".
    """
    out: dict = {
        "summary": (
            f"Reviewed {completed - unread} of {dispatched} {noun}."
            if dispatched
            else f"No {noun} were dispatched for {_stage_name(stage_label)}."
        )
    }
    if emitted and dispatched == 0:
        # A cap of 0 is how a tier turns a stage off, not a budget that bound.
        out["truncation"] = (
            f"{_stage_name(stage_label, capitalize=True)} does not run at this scan "
            f"effort level: none of the {emitted} {noun} were sent for review."
        )
    elif emitted is not None and emitted > dispatched:
        out["truncation"] = _truncation_sentence(noun, emitted, dispatched, scan_effort)
    lost = errored + unread
    if lost:
        parts = []
        if unread:
            parts.append(f"{unread} returned an answer that could not be read")
        if refused:
            parts.append(f"{refused} skipped: the model refused to review them")
        if errored > refused:
            parts.append(f"{errored - refused} failed")
        out["loss"] = (
            f"{lost} of {dispatched} {noun} are missing from the results "
            f"({'; '.join(parts)})."
        )
    return out


def _coverage_messages(
    stages: List[Any], scan_effort: Optional[str] = None
) -> List[dict]:
    """``scan.messages`` entries disclosing what each stage actually covered.

    One ``info`` entry per stage saying how much of what it was given it
    reviewed, a ``warn`` entry whenever that stage's cap bound or turned the
    stage off, and a ``warn`` entry whenever that stage's results are missing
    units whose findings it could not read. A scan-limit sentence identical to one
    already written is dropped: the two file-group passes cap the same units, and
    that is one fact.
    """
    messages: List[dict] = []
    seen_warnings: set[str] = set()
    for raw in stages:
        record = _coverage_record(raw)
        if record is None or not isinstance(record.get("dispatched"), int):
            continue
        emitted = record.get("emitted")
        if emitted is not None and not isinstance(emitted, int):
            continue
        if not all(
            isinstance(record.get(key) or 0, int)
            for key in ("completed", "errored", "unread", "refused")
        ):
            continue
        sentences = _coverage_sentences(
            noun=record.get("unit_noun") or "units",
            emitted=emitted,
            dispatched=record["dispatched"],
            completed=record.get("completed") or 0,
            errored=record.get("errored") or 0,
            unread=record.get("unread") or 0,
            stage_label=record.get("stage_label") or None,
            scan_effort=scan_effort,
            refused=record.get("refused") or 0,
        )
        messages.append({"level": "info", "value": sentences["summary"]})
        # A cap that bound is a CHOICE; findings the pipeline produced and then
        # threw away because it could not read them is a DEFECT, and a report
        # must not let the two read alike by omitting the second.
        # The review pass and the sibling pass cap the same file groups, so their
        # identical warnings are one fact, reported once. The noun is in the sentence.
        truncation = sentences.get("truncation")
        if truncation and truncation not in seen_warnings:
            messages.append({"level": "warn", "value": truncation})
            seen_warnings.add(truncation)
        if "loss" in sentences:
            messages.append({"level": "warn", "value": sentences["loss"]})
        # Optional info sentence after the summary: free text for humans, not a parse target.
        detail = str(record.get("detail") or "").strip()
        if detail:
            messages.append({"level": "info", "value": detail})
    return messages or [{"level": "warn", "value": _COVERAGE_UNAVAILABLE}]


class BlWriteSastReportInput(BaseModel):
    findings: Any = Field(
        description="Deduped findings (context:<dedup>.tool_responses): a flat JSON "
        "array (or JSON string) of finding dicts."
    )
    target_files: Optional[Any] = Field(
        default=None,
        description="The scoped-scan file list the flow gave discovery (on MR pipelines, "
        "the MR's changed files). When it names any file, only those files were "
        "reviewed and the report sets `scan.partial_scan` (mode `differential`), "
        "like diff-based GitLab Advanced SAST; GitLab uses that only when "
        "comparing MR results. Only this sets `partial_scan`; every scan with a "
        "known reviewed set also lists it in `scan.reviewed_files`.",
    )
    reviewed_units: Optional[Any] = Field(
        default=None,
        description="The review units the fan-out was given "
        "(context:<prep>.tool_responses.units). Their `files` become "
        "`scan.reviewed_files`: repo-relative paths with '/' separators; an empty "
        "list means nothing was reviewed. Omitted when unknown.",
    )
    review_coverage: Optional[Any] = Field(
        default=None,
        description="Coverage record of the primary review fan-out "
        "(context:<map>.coverage), disclosed in the report's scan.messages.",
    )
    sibling_coverage: Optional[Any] = Field(
        default=None,
        description="Coverage record of the sibling-asymmetry fan-out "
        "(context:<map>.coverage), disclosed in the report's scan.messages.",
    )
    triage_coverage: Optional[Any] = Field(
        default=None,
        description="Coverage record of the triage fan-out over findings "
        "(context:<map>.coverage), disclosed in the report's scan.messages.",
    )
    discovery_units: Optional[Any] = Field(
        default=None,
        description="The discovery stage's file groups (context:<discover>.tool_responses), "
        "fingerprinted in the report's scan.messages.",
    )
    scan_effort: Optional[str] = Field(
        default=None,
        description="The scan effort tier (low|standard|high) "
        "(context:inputs.agent_platform_bl_security_context.scan_effort). Names "
        "the effort on the `Model` row of every finding and in scan.messages, and "
        "feeds the discovery fingerprint.",
    )
    tuner_answer: Optional[Any] = Field(
        default=None,
        description="The tuner's answer (context:tuner.final_answer), for the discovery fingerprint.",
    )
    known_findings: Optional[Any] = Field(
        default=None,
        description="Optional findings already known for this project (a JSON array or string), each with `file`, "
        "`id` or `signature_sha`, `function`, `cwe`, `title`, `severity`, `code_excerpt` and `signature` (`status` is "
        "accepted but unused); an entry needs one of `signature`, `signature_sha` or `function`. "
        "`signature_sha` is the SHA-1 hex (40 lowercase) of `file|function[k]:CWE` from the finding's own file, "
        "function and CWE; it is the id when none is given, a match keeps the finding's CWE, and counters above 16 "
        "never match. "
        "A finding the model re-reports at the same code keeps the known id, title, severity, CWE and "
        "signature counter. Findings with no located sink or anchor, or whose file was not read, are never pinned.",
    )


# Path-repair lookups per report; each is one findFiles call.
_MAX_PATH_LOOKUPS = 20


class _AnchorVerifier:
    """One anchor-verification pass: the files read, the paths listed, and the outcome counts.

    The caller holds the verifier, so the files read so far outlive a pass that raises.
    """

    def __init__(self, tool: "BlWriteSastReport") -> None:
        self.tool = tool
        self.cache: dict = {}
        self.counts = dict.fromkeys(_ANCHOR_STATES, 0)
        self.listed: dict = {}
        self.policy = FileExclusionPolicy(tool.project)

    def record(
        self,
        finding: Finding,
        status: str,
        reason: str = "",
        claimed: Optional[int] = None,
    ) -> Finding:
        marked = _mark_anchor(finding, status, reason, claimed)
        self.counts[status] += 1
        return marked

    def allowed(self, path: str) -> bool:
        # The file comes from model output: apply the project's rules AND the
        # always-on denylist and traversal guard, as ReadFile does.
        try:
            validate_duo_context_exclusions(path)
        except ToolException:
            return False
        return self.policy.is_allowed(path)

    async def read(self, path: str) -> Optional[str]:
        if path not in self.cache:
            try:
                # MUST follow read pagination: against a prefix, every
                # quote below the cut is either a false "not present" or
                # is matched to a lookalike inside the prefix and MOVED.
                resp = await _read_file_fully(
                    self.tool.metadata or {}, path, execute=_execute_action
                )
                self.cache[path] = resp if isinstance(resp, str) else None
            except Exception as exc_err:
                _log.info("bl_anchor read failed", file=path, err=str(exc_err))
                self.cache[path] = None
        return self.cache.get(path)

    def reject_reason(self, f: Finding) -> str:
        """Why the finding's anchor cannot be checked at all, or ``""`` when it can."""
        if not f.file:
            return _ANCHOR_NO_FILE
        if not f.excerpt.strip():
            # No quote was ever emitted, so this anchor is uncheckable
            # by construction, not merely unchecked.
            return _ANCHOR_NO_EXCERPT
        if not self.allowed(f.file):
            return _ANCHOR_EXCLUDED
        return ""

    async def check(self, f: Finding) -> Finding:
        """The finding annotated with its anchor outcome, relocated or repaired where the check could."""
        try:
            if reason := self.reject_reason(f):
                return self.record(f, _ANCHOR_UNVERIFIED, reason)
            file = f.file
            content = await self.read(file)
            repaired = (
                "" if content else await self.tool._repair_path(file, self.listed)
            )
            if repaired and self.allowed(repaired) and await self.read(repaired):
                f = f.with_changes(claimed_file=file, file=repaired)
                content = self.cache[repaired]
            if not content:
                return self.record(f, _ANCHOR_UNVERIFIED, _ANCHOR_UNREADABLE)
            claimed = f.line
            ln = _find_excerpt_line(content, f.excerpt, hint=claimed)
            if not ln:
                return self.record(f, _ANCHOR_UNVERIFIED, _ANCHOR_NOT_PRESENT)
            if ln == claimed:
                return self.record(f, _ANCHOR_VERIFIED)
            return self.record(
                f.with_changes(new_line=ln),
                _ANCHOR_CORRECTED,
                "" if claimed else _ANCHOR_NO_CLAIM,
                claimed,
            )
        except Exception as loop_err:
            _log.info("bl_anchor finding skipped", err=str(loop_err))
            return self.record(f, _ANCHOR_UNVERIFIED, _ANCHOR_RAISED)

    def cached_if_allowed(self, path: str) -> Optional[str]:
        return self.cache.get(path) if self.allowed(path) else None

    async def verify_flows(self, findings: List[Finding]) -> None:
        """Locate each step of every finding's ``flow``, through the same excerpt search as the anchor."""
        for f in findings:
            try:
                if not f.verdict:
                    # A finding that skipped triage carries only the scan model's fix line.
                    f.raw.pop("fix_line", None)
                for step in parse_flow(f.raw.get("flow")) + parse_flow(
                    [f.raw.get("fix_line")]
                ):
                    if self.allowed(step.file):
                        await self.read(step.file)
                verify_flow(f.raw, self.cached_if_allowed, _find_excerpt_line)
                verify_fix_line(f.raw, self.cached_if_allowed, _find_excerpt_line)
            except Exception as flow_err:
                _log.info("bl_flow finding skipped", err=str(flow_err))
                clear_flow_state(f.raw)


class BlWriteSastReport(DuoBaseTool):
    name: str = "bl_write_sast_report"
    description: str = dedent(
        """Deterministically build a schema-valid GitLab SAST report from deduped
        findings and write it to gl-sast-report.json in the workspace. No LLM."""
    )
    args_schema: Type[BaseModel] = BlWriteSastReportInput
    # Below 1.0.0: not a stable tool.
    tool_version: ClassVar[Version] = Version("0.1.0")
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"bl_security"})
    trust_level: ToolTrustLevel = ToolTrustLevel.TRUSTED_INTERNAL

    _PINNED = "gl-sast-report.json"
    # Integer-only counts for the tool-success event; set at the end of a successful write.
    _success_event_extra: dict[str, int] = PrivateAttr(default_factory=dict)

    @property
    def success_event_extra(self) -> dict[str, int]:
        """Integer counts that describe the last successful write.

        The deterministic step nodes read this property by name and forward it as ``extra`` on the
        ``duo_workflow_tool_success`` event, so keep the name and keep every value an ``int``.

        Returns:
            A copy of the counts, so a caller cannot change the tool's state. It is empty until a write succeeds, and
            again after a call that fails.
        """
        return dict(self._success_event_extra)

    def format_display_message(
        self, args: Any, _tool_response: Any = None
    ) -> Optional[str]:
        # See BlDedupFindings.format_display_message: the default dumps
        # `findings` (the full deduped array, potentially large) into the
        # chat-log `content` field uncapped.
        findings = getattr(args, "findings", None)
        count = len(findings) if isinstance(findings, list) else "?"
        return f"Writing SAST report for {count} findings"

    async def _verify_anchors(
        self, findings: List[Finding], verifier: Optional[_AnchorVerifier] = None
    ) -> dict:
        """Check every finding's line against the file, and RECORD WHICH of the three outcomes it was.

        The finding's ``code_excerpt`` is expected to be a verbatim quote of the vulnerable statement. This locates that
        quote in the file and compares it with the line the finding claims:

        * quote at the claimed line -> ``verified``, emitted as-is.
        * quote elsewhere in the same file -> ``corrected``: the line is MOVED to where the quote really is, and the
            line originally claimed is kept alongside it, because a correction that erases what it corrected cannot
            be audited.
        * anything else (no quote, unreadable file, quote absent from the file) -> ``unverified``. The finding is
            KEPT with its claimed line - a sound security claim must survive a bad coordinate - but its description
            says the line could not be matched, and its quote is left out of the report.

        Reads each unique file ONCE and IN FULL, via ``_read_file_fully`` -- a bare ``runReadFile`` would hand this
        check the first page only and it would relocate quotes onto lookalikes in that prefix. Best-effort: it MUST
        NEVER fail report generation, so every step is defensively guarded - but a guard that fires yields
        ``unverified`` rather than silence. Replaces each finding in the list with its annotated copy; returns the
        per-outcome counts. The file contents it read are left in ``verifier.cache``; ``_execute`` passes its own
        verifier, so they survive a raise and it still hands them to ``_collapse_after_reanchor``.
        """
        verifier = verifier or _AnchorVerifier(self)
        for i, f in enumerate(findings):
            findings[i] = await verifier.check(f)
        await verifier.verify_flows(findings)
        return verifier.counts

    async def _repair_path(self, file: str, listed: dict) -> str:
        """The one repository path ending in ``/<file>``, or ``""``: a model sometimes drops a leading directory.

        Lists the basename once per report, for at most ``_MAX_PATH_LOOKUPS`` basenames, through ``findFiles``. No
        match, several matches, ``file`` itself listed or a truncated listing leaves the path alone.
        """
        base = file.rsplit("/", 1)[-1]
        if base not in listed and len(listed) < _MAX_PATH_LOOKUPS:
            try:
                resp = await _execute_action(
                    self.metadata or {},
                    contract_pb2.Action(
                        findFiles=contract_pb2.FindFiles(name_pattern=base)
                    ),
                )
            except Exception as err:
                _log.info("bl_anchor path lookup failed", file=file, err=str(err))
                resp = ""
            text = EXIT_CODE_HEADER.sub("", resp if isinstance(resp, str) else "", 1)
            # A byte cut can leave a fragment that still ends in "/<file>".
            lines = [] if executor_truncated(text) else text.splitlines()
            listed[base] = FileExclusionPolicy(self.project).filter_allowed(lines)[0]
        matches = [
            c for c in listed.get(base, ()) if c == file or c.endswith("/" + file)
        ]
        return matches[0] if len(matches) == 1 and matches[0] != file else ""

    def _build_report(
        self,
        findings: List[Finding],
        coverage: Optional[List[Any]] = None,
        partial: bool = False,
        sources: Optional[dict] = None,
        reviewed_files: Optional[List[str]] = None,
        discovery: str = "",
        scan_effort: Optional[str] = None,
        model: str = "",
    ) -> dict:
        """Build the report; `partial` sets `scan.partial_scan` to `{"mode": "differential"}`.

        Only a `target_files` scan is partial, as with diff-based GitLab Advanced SAST. Any scan with a known
        reviewed set lists it in `scan.reviewed_files` (GitLab honors it for BLSA only); `[]` means nothing was
        reviewed and the field is omitted when the set is unknown. `model` is the `Model` value written on
        every finding, with the effort from `scan_effort`. The `scan.messages` line names the model alone when
        the discovery line or a bound file-group warning already states the level: the same fact is reported
        once.
        """
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        model_row = _model_detail(model, scan_effort)
        model_line = _model_line(
            model,
            scan_effort,
            states_the_level=bool(discovery)
            or _file_group_cap_bound(coverage, scan_effort),
        )
        identity = {
            "id": _ANALYZER_ID,
            "name": _ANALYZER_NAME,
            "vendor": {"name": _VENDOR},
            "version": _ANALYZER_VERSION,
        }
        # Findings that share (file, fingerprint) are N separate sites quoting
        # the same code — their IDs must differ or the ingesting side sees one vuln.
        # This key must stay identical to the id key below; see _shared_fingerprints.
        shared_fp = _shared_fingerprints(findings)
        findings = _apply_pins(findings)
        signatures = _tracking_signatures(findings, sources or {})
        vulns = []
        for f, signature in zip(findings, signatures):
            cwe, file, line, body = f.cwe, f.file, f.line, f.text
            sev = _SEVERITY_MAP.get(f.severity.lower(), "Unknown")
            # ID keyed on the code excerpt rather than the LLM-emitted line number,
            # which is often wrong. It still changes when the quote does, so GitLab
            # tracks the vulnerability by the scope_offset signature below.
            #
            # The CWE is left out of the id. GitLab tracks a vulnerability by its
            # location and first identifier (the CWE), not by this id, so a
            # finding re-labelled under a different CWE still reads there as a
            # new vulnerability. The CWE is reported in `identifiers` below.
            fingerprint = _fingerprint_of(f)
            vid_source = f"{file}|{fingerprint}"
            # ...but when several findings DO share a fingerprint they are distinct
            # sites, so fold the (already re-anchored) line in to tell them apart.
            # Singletons — the overwhelming majority — keep their line-free, churn-
            # free ID.
            if (file, fingerprint) in shared_fp:
                vid_source = f"{vid_source}|{line}"
            vid = (
                f.raw.get("known_finding_id")
                or hashlib.sha256(vid_source.encode("utf-8")).hexdigest()
            )
            identifiers = []
            if cwe:
                identifiers.append(
                    {
                        "type": "cwe",
                        "name": f"CWE-{cwe}",
                        "value": cwe,
                        "url": f"https://cwe.mitre.org/data/definitions/{cwe}.html",
                    }
                )
                # Never before the CWE: identifiers[0] is the primary identifier,
                # and GitLab's vulnerability identity and tracking depend on it.
                identifiers.extend(owasp_identifiers(cwe))
            # Only code from the scanned files goes in the report: the file's own
            # lines at the located anchor, never the model's quote, which may mix
            # in code it read elsewhere. The ID and tracking above keep the quote.
            src = (sources or {}).get(file) or ""
            unverified = _anchor_status_of(f) == _ANCHOR_UNVERIFIED
            excerpt = "" if unverified else _scanned_excerpt(src, f.excerpt, line)
            vuln = {
                "id": vid,
                "name": fallback_title(cwe, file),
                "description": markdown_description(
                    cwe=cwe,
                    file=file,
                    line=line,
                    excerpt=excerpt,
                    body=body,
                    impact=model_impact(f.raw.get("impact")),
                ),
                "severity": sev,
                "location": {"file": file, "start_line": line},
                "identifiers": identifiers
                or [{"type": "bl_finding", "name": "BL finding", "value": vid[:16]}],
            }
            solution = SOLUTIONS.get(cwe)
            if solution:
                vuln["solution"] = solution
            # The schema's home for "an unsanitized excerpt of the affected source
            # code": the scanned file's own lines at the located anchor. Omitted
            # when the finding is unverified or no lines are found there.
            if excerpt:
                vuln["raw_source_code_extract"] = excerpt
            # The model's own title, when it gave a usable one: it is written
            # for the customer. Otherwise the fixed title above stays.
            title = model_title(f.raw.get("title"))
            if title:
                vuln["name"] = title
            if model:
                _add_model_row(vuln, model_row)
            # Only a scope_offset signature: GitLab matches on the highest-priority
            # algorithm present, and that ranks above hash and location.
            if signature:
                sig = {"algorithm": "scope_offset", "value": signature}
                tracked_file, tracked_line = _tracked_location(f) or (file, line)
                item = {
                    "file": tracked_file,
                    "start_line": tracked_line,
                    "end_line": tracked_line,
                }
                item["signatures"] = [sig]
                vuln["tracking"] = {"type": "source", "items": [item]}
            # Every distinct located path to this finding's sink.
            flows = code_flows_detail(f.raw)
            if flows:
                # Beside the Model row, never instead of it: `details` is a map of rows.
                details = vuln.get("details")
                vuln["details"] = {
                    **(details if isinstance(details, dict) else {}),
                    "code_flows": flows,
                }
            _add_line_note(f, vuln)
            # Whether `location.start_line` was LOCATED or merely CLAIMED, and
            # WHICH triage clause let this finding survive, go to the log, not
            # the report: they describe the pipeline, not the vulnerability.
            _log.info(
                "bl_write_sast_report finding",
                vulnerability_id=vid,
                file=file,
                line=line,
                cwe=cwe,
                **_audit_record(f),
            )
            vulns.append(vuln)
        scan = {
            "start_time": now,
            "end_time": now,
            "status": "success",
            "type": "sast",
            "analyzer": identity,
            "scanner": identity,
            # How much of the repository this run actually looked at, and
            # whether a cap discarded findings (see SCAN COVERAGE DISCLOSURE),
            # then how much of what it DID report is anchored at a located line
            # rather than a claimed one (see ANCHOR VERIFICATION).
            "messages": _coverage_messages(coverage or [], scan_effort)
            + ([{"level": "info", "value": discovery}] if discovery else [])
            + (
                [{"level": "info", "value": f"{_MODEL_MESSAGE_PREFIX}{model_line}"}]
                if model_line
                else []
            )
            + [_anchor_message(findings)],
        }
        if partial:
            scan["partial_scan"] = {"mode": "differential"}
        if reviewed_files is not None:
            scan["reviewed_files"] = reviewed_files
        return {
            "version": _REPORT_SCHEMA_VERSION,
            "scan": scan,
            "vulnerabilities": vulns,
        }

    async def _execute(
        self,
        findings: Any,
        review_coverage: Optional[Any] = None,
        sibling_coverage: Optional[Any] = None,
        triage_coverage: Optional[Any] = None,
        target_files: Optional[Any] = None,
        reviewed_units: Optional[Any] = None,
        known_findings: Optional[Any] = None,
        discovery_units: Optional[Any] = None,
        scan_effort: Optional[str] = None,
        tuner_answer: Optional[Any] = None,
    ) -> str:
        # A reused tool instance must never carry a previous call's counts.
        self._success_event_extra = {}
        known = _usable_known(known_findings)
        # Only the writer's own pinning may set these; the model's copies are not trusted.
        untrusted = ("known_finding_id", "_pinned_k", "_known", "cwe_change_reason")
        parsed = [
            Finding.from_dict({k: v for k, v in f.items() if k not in untrusted})
            for f in coerce_to_list(findings_input(findings, "findings"))
            if isinstance(f, dict)
        ]
        sources: dict = {}
        for f in parsed:
            clear_flow_state(f.raw)
        try:
            # Built inside the guard: its policy compiles the project's rules.
            verifier = _AnchorVerifier(self)
            sources = verifier.cache
            anchors = await self._verify_anchors(parsed, verifier)
        except Exception as e:  # pylint: disable=exception-swallowing-in-tool
            # The pass must never fail report generation - but a report built
            # from findings it never annotated is not a clean one, and
            # `_anchor_status_of` defaults them all to `unverified` rather than
            # letting the failure read as a pass.
            _log.info("bl_anchor pass failed; every anchor stays a claim", err=str(e))
            anchors = dict.fromkeys(_ANCHOR_STATES, 0)
        _log.info(
            "bl_write_sast_report input",
            findings_type=type(findings).__name__,
            parsed=len(parsed),
            anchors_verified=anchors[_ANCHOR_VERIFIED],
            anchors_corrected=anchors[_ANCHOR_CORRECTED],
            anchors_unverified=anchors[_ANCHOR_UNVERIFIED],
        )
        # Dedup keyed on the lines the MODEL claimed; `_verify_anchors` has just
        # replaced them with the real ones. Re-reports of a single site only look
        # identical now, so this is the first (and last) point they can collapse.
        if known:
            parsed = _match_known(parsed, sources, known)
        before_collapse = len(parsed)
        parsed = _collapse_after_reanchor(parsed, sources)
        _log.info(
            "bl_write_sast_report post_reanchor_collapse",
            before=before_collapse,
            after=len(parsed),
            collapsed=before_collapse - len(parsed),
        )
        # Pipeline order: primary review, sibling pass, then triage. Each
        # stage's coverage record is disclosed in scan.messages. Only a
        # target_files scan is partial; any known reviewed set is listed. Units that
        # failed or were unreadable are left out; an unknown set stays None.
        coverage = [review_coverage, sibling_coverage, triage_coverage]
        partial = bool(resolve_target_files(target_files))
        units = None if reviewed_units is None else coerce_to_list(reviewed_units)
        read = (_coverage_record(review_coverage) or {}).get("reviewed_indexes")
        read_idx = set(read) if isinstance(read, list) else set()
        reviewed = None
        # An empty list is a known scan of nothing, listed as []; None is unknown.
        if units is not None and (not units or isinstance(read, list)):
            reviewed = sorted(
                {
                    str(f).removeprefix("./").lstrip("/")
                    for i, u in enumerate(units)
                    if i in read_idx and isinstance(u, dict)
                    for f in u.get("files") or []
                }
            )
        discovery = (
            # A scoped scan skips discovery's tuner additions.
            discovery_fingerprint(
                discovery_units, scan_effort, None if partial else tuner_answer
            )
            if discovery_units is not None
            else ""
        )
        if not discovery:
            # No line is written; without this a missing or unreadable input looks like nothing to report.
            _log.warning(
                "bl_write_sast_report discovery line skipped",
                reason="missing" if discovery_units is None else "unreadable",
            )
        report = self._build_report(
            parsed,
            coverage,
            partial=partial,
            sources=sources,
            reviewed_files=reviewed,
            discovery=discovery,
            scan_effort=scan_effort,
            model=_model_name(),
        )
        contents = json.dumps(report, ensure_ascii=False, indent=2)

        # One file action, the same runWriteFile `create_file_with_contents`
        # issues: no command execution. It creates or truncates, so it is NOT
        # atomic; the contract has no rename action to make it so. An executor
        # error raises ToolException from _execute_action; an older executor
        # that reports it only in the response text is caught here.
        result = await _execute_action(
            self.metadata,  # type: ignore
            contract_pb2.Action(
                runWriteFile=contract_pb2.WriteFile(
                    filepath=self._PINNED, contents=contents
                )
            ),
        )
        if str(result).lstrip().lower().startswith("error"):
            raise ToolException(f"Writing {self._PINNED} failed: {result}")
        # Counted over the written findings, as the report's `Location check:` message
        # is, so a failed anchor pass reads as unverified rather than as zero.
        statuses = Counter(_anchor_status_of(f) for f in parsed)
        self._success_event_extra = {
            "findings_written": len(report["vulnerabilities"]),
            "findings_before_collapse": before_collapse,
            "anchors_verified": statuses[_ANCHOR_VERIFIED],
            "anchors_corrected": statuses[_ANCHOR_CORRECTED],
            "anchors_unverified": statuses[_ANCHOR_UNVERIFIED],
        }
        return (
            f"Wrote {len(report['vulnerabilities'])} vulnerabilities to "
            f"{self._PINNED} (analyzer={_ANALYZER_ID})."
        )
