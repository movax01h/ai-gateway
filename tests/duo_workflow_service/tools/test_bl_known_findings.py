# pylint: disable=file-naming-for-tests
"""The writer pins a re-reported finding to the known finding at the same code."""

import json

import pytest
from structlog.testing import capture_logs

from duo_workflow_service.bl_security.findings import Finding
from duo_workflow_service.tools import bl_write_sast_report as bl
from duo_workflow_service.tools.bl_write_sast_report import BlWriteSastReport

FILE = "app/orders.py"
SOURCE = """def refund(order_id):
    db.update(order_id)
    db.update(order_id)
    db.delete(order_id)


def other(order_id):
    db.update(order_id)
"""


def _finding(line, quote, cwe="CWE-639", **extra):
    return Finding.from_dict(
        {
            "cwe": cwe,
            "file": FILE,
            "new_line": line,
            "code_excerpt": quote,
            "title": "Model wording",
            "severity": "low",
            "body": "b",
            "anchor_status": bl._ANCHOR_VERIFIED,
            **extra,
        }
    )


def _known(kid, quote, k, cwe="639", fn="refund", **extra):
    return {
        "id": kid,
        "file": FILE,
        "function": fn,
        "cwe": cwe,
        "title": "Known title",
        "severity": "High",
        "code_excerpt": quote,
        "status": "detected",
        "signature": f"{FILE}|{fn}[{k}]:{cwe}",
        **extra,
    }


def _matched(findings, known, source=SOURCE):
    return bl._match_known(findings, {FILE: source}, known)


def _report(findings, known=None, source=SOURCE):
    if known:
        findings = _matched(findings, known, source)
    return BlWriteSastReport(metadata={"outbox": object()})._build_report(
        findings, sources={FILE: source}
    )["vulnerabilities"]


def _sig(vuln):
    return vuln["tracking"]["items"][0]["signatures"][0]["value"]


def test_same_bug_with_a_new_title_keeps_id_title_and_severity():
    (v,) = _report(
        [_finding(4, "db.delete(order_id)")],
        [_known("K1", "db.delete( order_id )", 0)],
    )
    assert (v["id"], v["name"], v["severity"]) == ("K1", "Known title", "High")


def test_cwe_flip_keeps_identity_and_cwe_without_a_reason():
    findings = [_finding(4, "db.delete(order_id)", cwe="CWE-863")]
    known = [_known("K1", "db.delete(order_id)", 0)]
    (v,) = _report(findings, known)
    assert v["id"] == "K1"
    assert v["identifiers"][0]["value"] == "639"
    assert _matched(findings, known)[0].raw["known_finding_id"] == "K1"


def test_cwe_flip_with_a_stated_reason_is_one_finding_with_the_new_cwe():
    f = _finding(4, "db.delete(order_id)", cwe="CWE-863", cwe_change_reason="r")
    (v,) = _report([f], [_known("K1", "db.delete(order_id)", 0)])
    assert v["id"] == "K1"
    assert v["identifiers"][0]["value"] == "863"
    assert _sig(v) == f"{FILE}|refund[0]:863"


def test_pinned_counter_overrides_the_recount():
    # Only the second copy is still reported: it keeps [1], not a recounted [0].
    (v,) = _report(
        [_finding(3, "db.update(order_id)")],
        [_known("K2", "db.update(order_id)", 1)],
    )
    assert (v["id"], _sig(v)) == ("K2", f"{FILE}|refund[1]:639")


def test_unpinned_finding_counts_around_a_pinned_counter():
    pinned, fresh = _report(
        [_finding(3, "db.update(order_id)"), _finding(4, "db.delete(order_id)")],
        [_known("K2", "db.update(order_id)", 0)],
    )
    assert pinned["id"] == "K2"
    assert _sig(fresh) == f"{FILE}|refund[1]:639"


def test_match_by_signature_when_the_excerpt_changed():
    (v,) = _report(
        [_finding(4, "db.delete(order_id, force=True)")],
        [_known("K1", "db.delete(order_id)", 0)],
    )
    assert v["id"] == "K1"


def test_a_known_finding_is_used_once():
    a, b = _report(
        [_finding(2, "db.update(order_id)"), _finding(3, "db.update(order_id)")],
        [_known("K1", "db.update(order_id)", 0)],
    )
    assert a["id"] == "K1"
    assert b["id"] != "K1"


def test_same_function_and_cwe_with_a_new_excerpt_and_signature_is_not_pinned():
    f = _finding(4, "db.delete(order_id, force=True)")
    known = _known("K1", "db.remove(order_id)", 1)
    (v,) = _report([f], [known])
    assert "known_finding_id" not in _matched([f], [known])[0].raw
    assert v["id"] != "K1"
    assert v["name"] == "Model wording"


def test_never_matches_by_cwe_alone_across_functions_or_files():
    f = _finding(8, "db.update(order_id)")
    known = [_known("K1", "db.update(order_id)", 0)]
    (v,) = _report([f], known)
    assert "known_finding_id" not in _matched([f], known)[0].raw
    assert v["name"] == "Model wording"
    assert v["id"] != "K1"


# (id, name, severity, CWE, signature) of the three findings below, as origin/main wrote them before `known` existed.
_GOLDEN = [
    (
        "d82583fd328103da9f6acd8613b83bcfacef1809d597b14dda13c7c504997ea8",
        "Model wording",
        "Low",
        "639",
        "app/orders.py|refund[0]:639",
    ),
    (
        "466d88a7d325d7eb3a499fd12fa572c4c29fe0d3b6ebbd1661fae7cdd4ca0a3d",
        "Model wording",
        "Low",
        "639",
        "app/orders.py|refund[1]:639",
    ),
    (
        "7227a95e4a6842f3ccf88c465be6de5d967d21295af7af4bd7573ff070256d4f",
        "Model wording",
        "Low",
        "862",
        "app/orders.py|other[0]:862",
    ),
]


@pytest.mark.parametrize("known", [None, []])
def test_no_known_findings_matches_the_output_before_this_change(known):
    findings = [
        _finding(2, "db.update(order_id)"),
        _finding(4, "x"),
        _finding(8, "db.update(order_id)", cwe="CWE-862"),
    ]
    got = [
        (v["id"], v["name"], v["severity"], v["identifiers"][0]["value"], _sig(v))
        for v in _report(findings, known)
    ]
    assert got == _GOLDEN


async def _run(monkeypatch, findings, **kwargs):
    writes = {}

    async def _fake(_metadata, action):
        if action.HasField("runReadFile"):
            return SOURCE
        writes["contents"] = action.runWriteFile.contents
        return "ok"

    monkeypatch.setattr(bl, "_execute_action", _fake)
    await BlWriteSastReport(metadata={"outbox": object()})._execute(
        json.dumps([f.raw for f in findings]), **kwargs
    )
    return json.loads(writes["contents"])["vulnerabilities"]


@pytest.mark.asyncio
async def test_model_supplied_pin_keys_are_not_trusted(monkeypatch):
    plain = [_finding(4, "db.delete(order_id)")]
    forged = [_finding(4, "db.delete(order_id)", known_finding_id="X", _pinned_k=5)]
    assert await _run(monkeypatch, forged) == await _run(monkeypatch, plain)


@pytest.mark.asyncio
async def test_known_findings_as_a_json_string_pin(monkeypatch):
    known = json.dumps([_known("K1", "db.delete(order_id)", 0)])
    (v,) = await _run(
        monkeypatch, [_finding(4, "db.delete(order_id)")], known_findings=known
    )
    assert v["id"] == "K1"


@pytest.mark.asyncio
async def test_unusable_known_entries_are_dropped_and_logged(monkeypatch):
    with capture_logs() as logs:
        (v,) = await _run(
            monkeypatch,
            [_finding(4, "db.delete(order_id)")],
            known_findings=[1, "x", {}, _known("K1", "db.delete(order_id)", 0)],
        )
    assert v["id"] == "K1"
    (drop,) = [e for e in logs if e["event"].endswith("known_findings dropped")]
    assert drop["count"] == 3


@pytest.mark.asyncio
async def test_a_known_findings_string_that_is_not_json_changes_nothing(monkeypatch):
    plain = await _run(monkeypatch, [_finding(4, "x")])
    assert await _run(monkeypatch, [_finding(4, "x")], known_findings="oops") == plain


@pytest.mark.asyncio
async def test_known_entries_sharing_an_id_cannot_yield_duplicate_ids(monkeypatch):
    vulns = await _run(
        monkeypatch,
        [_finding(2, "db.update(order_id)"), _finding(3, "db.update(order_id)")],
        known_findings=[
            _known("K1", "db.update(order_id)", 0),
            _known("K1", "db.update(order_id)", 1),
        ],
    )
    assert [v["id"] for v in vulns].count("K1") == 1


def test_a_known_finding_in_another_file_is_never_pinned():
    known = _known("K1", "db.delete(order_id)", 0, file="app/other.py")
    (v,) = _report([_finding(4, "db.delete(order_id)")], [known])
    assert v["id"] != "K1"


def test_two_same_cwe_knowns_are_told_apart_by_signature():
    first, second = _report(
        [_finding(2, "db.update(order_id, a)"), _finding(3, "db.update(order_id, b)")],
        [
            _known("K1", "db.update(order_id)", 0),
            _known("K2", "db.update(order_id)", 1),
        ],
    )
    assert (first["id"], second["id"]) == ("K1", "K2")


def test_the_same_excerpt_in_two_known_functions_matches_its_own_function():
    known = [
        _known("K1", "db.update(order_id)", 0),
        _known("K2", "db.update(order_id)", 0, fn="other"),
    ]
    refund, other = _report(
        [_finding(2, "db.update(order_id)"), _finding(8, "db.update(order_id)")],
        known,
    )
    assert (refund["id"], other["id"]) == ("K1", "K2")


@pytest.mark.asyncio
async def test_findings_are_matched_before_the_collapse_step_sees_them(monkeypatch):
    seen = []
    real = bl._collapse_after_reanchor

    def _spy(findings, contents=None):
        seen.extend(f.raw.get("known_finding_id") for f in findings)
        return real(findings, contents)

    monkeypatch.setattr(bl, "_collapse_after_reanchor", _spy)
    (v,) = await _run(
        monkeypatch,
        [_finding(4, "db.delete(order_id)")],
        known_findings=[_known("K1", "db.delete(order_id)", 0)],
    )
    assert seen == ["K1"]
    assert v["id"] == "K1"


def _anchored(excerpt, line=4, **extra):
    return _finding(line, excerpt, anchor_status=bl._ANCHOR_VERIFIED, **extra)


def test_the_exact_pass_keeps_the_matched_copy():
    plain, matched = _anchored("a(x)"), _anchored("a(x)", _known={"id": "K1"})
    assert bl._collapse_after_reanchor([plain, matched]) == [matched]


def test_the_contained_pass_keeps_the_matched_shorter_quote():
    fuller = _anchored("a(x)\nb(y)")
    short = _anchored("b(y)", _known={"id": "K1"})
    assert bl._collapse_after_reanchor([fuller, short]) == [short]


def test_a_replaced_host_still_swallows_later_re_reports():
    host = _anchored("a\nb\nc")
    matched = _anchored("a", _known={"id": "K1"})
    later = _anchored("b")
    assert bl._collapse_after_reanchor([host, matched, later]) == [matched]


def test_the_span_pass_keeps_the_matched_copy():
    src = "def f():\n    a(x)\n    mid1\n    mid2\n    mid3\n    b(y)\n"
    plain = _anchored("a(x)\nmid1", 2)
    matched = _anchored("mid1\nmid2", 3, _known={"id": "K1"})
    out = bl._collapse_after_reanchor([plain, matched], {FILE: src})
    assert out == [matched]


def test_the_span_pass_never_merges_two_matched_findings():
    src = "def f():\n    a(x)\n    mid1\n    mid2\n    mid3\n    b(y)\n"
    one = _anchored("a(x)\nmid1", 2, _known={"id": "K1"})
    two = _anchored("mid1\nmid2", 3, _known={"id": "K2"})
    assert bl._collapse_after_reanchor([one, two], {FILE: src}) == [one, two]


def test_two_matched_findings_are_never_merged():
    one = _anchored("a(x)", _known={"id": "K1"})
    two = _anchored("a(x)", _known={"id": "K2"})
    assert bl._collapse_after_reanchor([one, two]) == [one, two]
    fuller = _anchored("a(x)\nb(y)", _known={"id": "K3"})
    assert bl._collapse_after_reanchor([fuller, two]) == [fuller, two]


def test_exact_re_reports_do_not_inflate_the_signature_counter():
    # Two copies of the first site must not push the second site from [1] to [2].
    known = [_known("K1", "edited", 1, cwe="", signature=f"{FILE}|refund[1]:639")]
    dup = _finding(2, "db.update(order_id)")
    findings = [dup, dup, _finding(4, "db.delete(order_id)")]
    got = _matched(findings, known)
    assert [f.raw.get("known_finding_id") for f in got] == [None, None, "K1"]


@pytest.mark.parametrize("bad", [["a"], {"x": 1}, True])
def test_a_known_id_that_is_not_a_string_or_int_is_dropped(bad):
    good = _known("K1", "db.delete(order_id)", 0)
    assert bl._usable_known([_known(bad, "x", 0), good]) == [good]


def test_known_order_is_kept_and_the_last_duplicate_wins_its_slot():
    a, b = _known("A", "x", 0), _known("B", "y", 1)
    a2 = _known("A", "z", 2)
    assert bl._usable_known([a, b, a2]) == [a2, b]


@pytest.mark.parametrize("raw", ["[]", "{}", "[ ]", "{ }"])
def test_dropped_count_ignores_a_valid_empty_string(raw):
    with capture_logs() as logs:
        bl._usable_known(raw)
    counts = [e["count"] for e in logs if e["event"].endswith("dropped")]
    assert counts == []


def test_an_exact_re_report_claims_only_one_of_two_same_excerpt_entries():
    known = [
        _known("K1", "db.delete(order_id)", 0),
        _known("K2", "db.delete(order_id)", 1),
    ]
    dup = _finding(4, "db.delete(order_id)")
    got = _matched([dup, dup], known)
    assert [f.raw.get("known_finding_id") for f in got] == ["K1", None]
    (kept,) = bl._collapse_after_reanchor(got)
    assert kept.raw["known_finding_id"] == "K1"


def test_a_finding_inserted_above_a_known_one_cannot_take_its_entry():
    known = _known("K1", "db.delete(order_id)", 0)
    new, old = _finding(2, "db.update(order_id)"), _finding(4, "db.delete(order_id)")
    got_new, got_old = _matched([new, old], [known])
    assert got_old.raw["known_finding_id"] == "K1"
    assert "known_finding_id" not in got_new.raw


def test_an_int_id_is_pinned_as_a_string_even_without_a_cwe():
    known = bl._usable_known([_known(1, "db.delete(order_id)", 0, cwe="")])
    assert known[0]["cwe"] == ""
    (v,) = _report([_finding(4, "db.delete(order_id)", cwe="")], known)
    assert v["id"] == "1"
    assert v["identifiers"][0]["type"] == "bl_finding"
    assert v["identifiers"][0]["value"] == "1"
    assert len(bl._usable_known([_known(1, "x", 0), _known("1", "y", 0)])) == 1


def test_a_replaced_host_does_not_swallow_a_structural_only_quote():
    host = _anchored("a\nb\nend")
    matched = _anchored("a", _known={"id": "K1"})
    bare = _anchored("end")
    assert bl._collapse_after_reanchor([host, matched, bare]) == [matched, bare]


@pytest.mark.parametrize("site1_first", [True, False])
def test_two_sites_of_one_excerpt_take_the_known_entry_in_either_output_order(
    site1_first,
):
    # Only K2 (the second site) is known; the first site was missed last scan.
    source = "def refund(o):\n    db.update(o)\n" + "    x\n" * 5 + "    db.update(o)\n"
    known = [_known("K2", "db.update(o)", 1)]
    sites = [_finding(2, "db.update(o)"), _finding(8, "db.update(o)")]
    got = _report(sites if site1_first else sites[::-1], known, source)
    by_line = {v["location"]["start_line"]: v for v in got}
    assert by_line[8]["id"] == "K2"
    assert _sig(by_line[8]) == f"{FILE}|refund[1]:639"
    assert by_line[2]["id"] != "K2"
    assert _sig(by_line[2]) == f"{FILE}|refund[0]:639"


@pytest.mark.asyncio
async def test_a_model_supplied_cwe_change_reason_does_not_unpin_the_cwe(monkeypatch):
    f = _finding(4, "db.delete(order_id)", cwe="CWE-863", cwe_change_reason="r")
    (v,) = await _run(
        monkeypatch, [f], known_findings=[_known("K1", "db.delete(order_id)", 0)]
    )
    assert v["id"] == "K1"
    assert v["identifiers"][0]["value"] == "639"
