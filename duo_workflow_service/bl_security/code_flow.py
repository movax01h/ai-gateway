"""A finding's code flow: verify its steps against the source and render it for the report.

The model writes an optional ``flow`` per finding, entry first and sink last, where the sink is the operation the
missing check should protect. Nothing here trusts a step the source did not confirm.

Steps are recorded on the finding dict under :data:`FLOW_STEPS_KEY` and :data:`FLOW_SINK_KEY`; a finding may carry
several located flows under :data:`CODE_FLOWS_KEY`.
"""

import re
from typing import Callable, Optional

from duo_workflow_service.bl_security.findings import parse_flow

__all__ = [
    "CODE_FLOWS_KEY",
    "FLOW_SINK_KEY",
    "FLOW_STEPS_KEY",
    "MAX_CODE_FLOWS",
    "clear_flow_state",
    "code_flows_detail",
    "flow_sink",
    "verify_flow",
]

#: Each step's location outcome: ``[{"file", "line", "status"}]``, one per parsed step.
FLOW_STEPS_KEY = "flow_steps"

#: ``{"file", "line"}`` of the last step, set only when that step was located in the source.
FLOW_SINK_KEY = "flow_sink"

#: The distinct located flows of a merge group, survivor's own first.
CODE_FLOWS_KEY = "code_flows"

#: The schema's cap on ``code_flows.items``.
MAX_CODE_FLOWS = 10

_VERIFIED, _CORRECTED, _UNVERIFIED = "verified", "corrected", "unverified"
_LOCATED = (_VERIFIED, _CORRECTED)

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
    """Drop flow outcomes the finding carries before verification: only :func:`verify_flow` may set them."""
    for key in (FLOW_STEPS_KEY, FLOW_SINK_KEY, CODE_FLOWS_KEY):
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


def flow_sink(finding: dict) -> Optional[tuple[str, int]]:
    """``(file, line)`` of the finding's located sink; ``None`` without one."""
    sink = finding.get(FLOW_SINK_KEY)
    if not isinstance(sink, dict) or not sink.get("file") or not sink.get("line"):
        return None
    return str(sink["file"]), int(sink["line"])


def _located_flow(finding: dict) -> tuple[tuple[str, int], ...]:
    """The finding's located steps, in order; unverified steps are left out."""
    if flow_sink(finding) is None:
        return ()
    return tuple(
        (s["file"], s["line"])
        for s in finding.get(FLOW_STEPS_KEY) or ()
        if s.get("status") in _LOCATED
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
    """The finding's flows as a ``code-flows`` vulnerability detail; ``None`` without a located sink.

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
