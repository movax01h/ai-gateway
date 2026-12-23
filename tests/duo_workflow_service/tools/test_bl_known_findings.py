# pylint: disable=file-naming-for-tests
"""The writer pins a re-reported finding to the known finding at the same code."""

import hashlib
import json
from unittest.mock import patch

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


def _sha(k, cwe="639", fn="refund"):
    return hashlib.sha1(f"{FILE}|{fn}[{k}]:{cwe}".encode()).hexdigest()


def _hashed(kid="K1", k=0, **extra):
    return {"id": kid, "file": FILE, "signature_sha": _sha(k), **extra}


def test_a_hash_match_pins_identity_and_counter_to_the_known_entry():
    entry = _hashed(title="Known title", severity="High", cwe="639")
    (v,) = _report([_finding(4, "an edited excerpt")], [entry])
    assert (v["id"], v["name"], v["severity"]) == ("K1", "Known title", "High")
    assert _sig(v) == f"{FILE}|refund[0]:639"


def test_the_hash_search_finds_a_counter_the_provisional_count_missed():
    (v,) = _report([_finding(4, "db.delete(order_id)")], [_hashed(k=3)])
    assert (v["id"], _sig(v)) == ("K1", f"{FILE}|refund[3]:639")


def test_a_hash_that_matches_no_counter_does_not_pin():
    (v,) = _report([_finding(4, "db.delete(order_id)")], [_hashed(k=17)])
    assert v["id"] != "K1"


def test_a_cwe_flip_does_not_match_by_hash():
    (f,) = _matched([_finding(4, "db.delete(order_id)", cwe="CWE-863")], [_hashed()])
    assert "known_finding_id" not in f.raw


def test_an_entry_without_a_function_never_matches_by_excerpt():
    entry = {"id": "K1", "file": FILE, "code_excerpt": "db.delete(order_id)"}
    (f,) = _matched([_finding(4, "db.delete(order_id)")], [entry])
    assert "known_finding_id" not in f.raw


def test_an_entry_with_only_a_file_and_a_hash_is_accepted_and_uses_it_as_id():
    entry = {"file": FILE, "signature_sha": _sha(0)}
    assert bl._usable_known([entry]) == [{**entry, "id": _sha(0)}]


def test_entries_without_a_file_an_id_or_a_valid_hash_are_dropped_and_counted():
    bad = [
        {"id": "K1", "signature_sha": _sha(0)},
        {"file": FILE},
        {"file": FILE, "signature_sha": "abc"},
        {"file": FILE, "signature_sha": _sha(0).upper()},
    ]
    with capture_logs() as logs:
        assert bl._usable_known(bad) == []
    (drop,) = [e for e in logs if e["event"].endswith("dropped")]
    assert drop["count"] == 4


def test_an_entry_with_no_signature_hash_or_function_is_dropped_and_counted():
    bad = {"id": "K1", "file": FILE, "code_excerpt": "db.delete(order_id)"}
    good = _known("K2", "db.delete(order_id)", 0)
    with capture_logs() as logs:
        assert bl._usable_known([bad, good]) == [good]
    (drop,) = [e for e in logs if e["event"].endswith("dropped")]
    assert drop["count"] == 1


def test_the_k_16_hash_pins_and_k_17_is_the_first_that_does_not():
    (v,) = _report([_finding(4, "db.delete(order_id)")], [_hashed(k=16)])
    assert (v["id"], _sig(v)) == ("K1", f"{FILE}|refund[16]:639")


def test_entries_listed_in_another_order_do_not_swap_identities():
    first, second = _report(
        [_finding(2, "db.update(order_id)"), _finding(4, "db.delete(order_id)")],
        [_hashed("K1", k=1), _hashed("K0", k=0)],
    )
    assert (first["id"], second["id"]) == ("K0", "K1")


def test_a_hash_match_keeps_the_findings_own_cwe():
    entry = {**_hashed(cwe="79"), "signature_sha": _sha(0, cwe="89")}
    (v,) = _report([_finding(4, "x", cwe="CWE-89")], [entry])
    assert v["identifiers"][0]["value"] == "89"
    digest = hashlib.sha1(_sig(v).encode()).hexdigest()
    assert (v["id"], digest) == ("K1", entry["signature_sha"])


def test_an_unmatched_hashed_entry_is_counted_in_the_log():
    with capture_logs() as logs:
        _report([_finding(4, "x")], [_hashed(k=17)])
    (unmatched,) = [e for e in logs if e["event"].endswith("unmatched")]
    assert unmatched["count"] == 1


def test_several_unmatched_hashed_entries_are_counted_in_one_log_line():
    with capture_logs() as logs:
        _report([_finding(4, "x")], [_hashed("K1", k=17), _hashed("K2", k=18)])
    (unmatched,) = [e for e in logs if e["event"].endswith("unmatched")]
    assert unmatched["count"] == 2


@pytest.mark.parametrize("own_first", [True, False])
def test_the_entry_with_the_findings_own_counter_wins_in_either_list_order(own_first):
    quote = "db.delete(order_id)"
    entries = [
        _hashed("K0", k=0, code_excerpt=quote, function="refund"),
        _hashed("K1", k=1, code_excerpt=quote, function="refund"),
    ]
    got = _report(
        [_finding(2, "db.update(order_id)"), _finding(4, quote)],
        entries[::-1] if own_first else entries,
    )
    assert {v["location"]["start_line"]: v["id"] for v in got}[4] == "K1"


def test_two_entries_with_one_hash_never_give_two_findings_one_signature():
    vulns = _report(
        [_finding(2, "db.update(order_id)"), _finding(4, "db.delete(order_id)")],
        [_hashed("K1", k=0), _hashed("K2", k=0)],
    )
    assert vulns[0]["id"] == "K1"
    assert vulns[1]["id"] != "K2"
    assert len({_sig(v) for v in vulns}) == 2


@pytest.mark.parametrize("own_counter", [True, False])
@pytest.mark.parametrize("site1_first", [True, False])
def test_one_hash_only_entry_goes_to_the_same_finding_in_either_output_order(
    site1_first, own_counter
):
    # k=1 is the second finding's own counter; k=5 fits neither, so the first site (by line) wins.
    findings = [_finding(2, "db.update(order_id)"), _finding(4, "db.delete(order_id)")]
    k = 1 if own_counter else 5
    got = _report(findings if site1_first else findings[::-1], [_hashed(k=k)])
    by_line = {v["location"]["start_line"]: v for v in got}
    pinned_line = 4 if own_counter else 2
    assert by_line[pinned_line]["id"] == "K1"
    assert _sig(by_line[pinned_line]) == f"{FILE}|refund[{k}]:639"
    other = by_line[2 if own_counter else 4]
    assert other["id"] != "K1"
    assert _sig(other) != _sig(by_line[pinned_line])


def test_an_exact_re_report_claims_only_one_of_two_hash_only_entries():
    dup = _finding(4, "db.delete(order_id)")
    got = _matched([dup, dup], [_hashed("K1", k=0), _hashed("K2", k=1)])
    assert [f.raw.get("known_finding_id") for f in got] == ["K1", None]


def _step(line, quote):
    return {"file": FILE, "line": line, "code_excerpt": quote}


_SINK = _step(4, "db.delete(order_id)")
_TRIAGED = {"flow": [_SINK], "fix_line": _SINK, "verdict": "KEEP"}


@pytest.mark.asyncio
async def test_a_known_flowless_finding_that_takes_a_flow_stays_at_its_anchor(
    monkeypatch,
):
    flow = _finding(
        4, "db.delete(order_id)", flow=[_step(8, "db.update(order_id)"), _SINK]
    )
    flowless = _finding(8, "db.update(order_id)")
    known = [_known("K1", "db.update(order_id)", 0, fn="other")]
    (v,) = await _run(monkeypatch, [flow, flowless], known_findings=known)
    assert v["id"] == "K1"
    assert len(v["details"]["code_flows"]["items"]) == 1
    assert _sig(v) == f"{FILE}|other[0]:639"


@pytest.mark.asyncio
async def test_a_known_finding_keeps_its_severity_over_a_critical_duplicate(
    monkeypatch,
):
    known_side = _finding(2, "db.update(order_id)", **_TRIAGED)
    critical = _finding(4, "db.delete(order_id)", severity="critical", **_TRIAGED)
    known = [_known("K1", "db.update(order_id)", 0, severity="Low")]
    (v,) = await _run(monkeypatch, [critical, known_side], known_findings=known)
    assert (v["id"], v["severity"]) == ("K1", "Low")


def test_a_flow_finding_is_matched_by_its_sink_function_and_keeps_its_number():
    flow = _finding(8, "db.update(order_id)", flow=[_SINK])
    flow.raw["flow_sink"] = {"file": FILE, "line": 4}
    known = [_known("K1", "db.update(order_id)", 3, fn="refund")]
    (v,) = _report([flow], known)
    assert (v["id"], _sig(v)) == ("K1", f"{FILE}|refund[3]:639")


DB_SOURCE = "def purge(order_id):\n    db.delete(order_id)\n"
_SINK_SIGNATURE = "app/db.py|purge[0]:639"


def _sink_finding():
    finding = _finding(4, "db.delete(order_id)")
    finding.raw["flow_sink"] = {"file": "app/db.py", "line": 2}
    return finding


def _cross_file(findings, known):
    return bl._match_known(findings, {FILE: SOURCE, "app/db.py": DB_SOURCE}, known)


def test_a_flow_sink_in_another_file_matches_the_hash_of_the_sink_site():
    sha = hashlib.sha1(b"app/db.py|purge[0]:639").hexdigest()
    entry = {"id": "K1", "file": FILE, "signature_sha": sha}
    (f,) = _cross_file([_sink_finding()], [entry])
    assert f.raw["known_finding_id"] == "K1"
    assert f.raw["_known"]["signature"] == _SINK_SIGNATURE


@pytest.mark.parametrize("tracked_first", [True, False])
def test_an_entry_in_the_tracked_file_beats_a_cross_file_entry_with_the_same_hash(
    tracked_first,
):
    sha = hashlib.sha1(_SINK_SIGNATURE.encode()).hexdigest()
    tracked = {"id": "K-db", "file": "app/db.py", "signature_sha": sha}
    cross_file = {"id": "K-orders", "file": FILE, "signature_sha": sha}
    entries = [tracked, cross_file]
    (f,) = _cross_file([_sink_finding()], entries if tracked_first else entries[::-1])
    assert f.raw["known_finding_id"] == "K-db"


def test_signature_hashes_are_computed_once_per_scope_across_matching_tiers():
    findings = [_finding(2, "db.update(order_id)"), _finding(4, "db.delete(order_id)")]
    known = [
        _hashed(f"unrelated-{i}", signature_sha=_sha(0, fn=f"other_{i}"))
        for i in range(30)
    ]
    known.extend([_hashed(k=5, file="app/other.py"), _hashed("K2", k=5)])

    with patch.object(bl, "hashlib", wraps=hashlib) as hasher:
        first, second = _matched(findings, known)

    assert first.raw["known_finding_id"] == "K2"
    assert first.raw["_known"]["signature"] == f"{FILE}|refund[5]:639"
    assert "known_finding_id" not in second.raw
    assert hasher.sha1.call_count == bl._MAX_HASHED_K + 1


def test_a_plain_signature_of_another_file_never_matches_a_flow_sink():
    entry = {"id": "K1", "file": "app/other.py", "signature": _SINK_SIGNATURE}
    (f,) = _cross_file([_sink_finding()], [entry])
    assert "known_finding_id" not in f.raw


@pytest.mark.parametrize(
    "file,signature,matches",
    [
        (FILE, _SINK_SIGNATURE, False),
        (FILE, "app/db.py|purge[1]:639", False),
        ("app/db.py", _SINK_SIGNATURE, True),
        ("app/db.py", "app/db.py|purge[1]:639", True),
    ],
)
def test_an_excerpt_match_requires_the_entry_in_the_sink_file(file, signature, matches):
    entry = _known(
        "K1",
        "db.delete(order_id)",
        0,
        fn="purge",
        file=file,
        signature=signature,
    )
    (f,) = _cross_file([_sink_finding()], [entry])
    assert ("known_finding_id" in f.raw) is matches
