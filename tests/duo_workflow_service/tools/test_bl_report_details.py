# pylint: disable=file-naming-for-tests
"""Tests that BL pipeline internals and unmatched quotes stay out of the SAST report, and an unmatched line is said."""

import json

import pytest

import duo_workflow_service.tools.bl_write_sast_report as bl
from tests.duo_workflow_service.tools.test_bl_write_sast_report import (
    _audit,
    _build_report,
)


def test_no_anchor_state_reaches_the_report(bl_writer):
    report = _build_report(
        bl_writer,
        [
            {
                "file": "a.go",
                "new_line": 3,
                "anchor_status": bl._ANCHOR_CORRECTED,
                "anchor_claimed_line": 4,
                "claimed_file": "x/a.go",
            }
        ],
    )

    assert "details" not in report["vulnerabilities"][0]
    assert "x/a.go" not in json.dumps(report)


def test_an_unverified_line_is_stated_in_that_findings_description(bl_writer):
    report = _build_report(
        bl_writer,
        [
            {
                "file": "a.go",
                "new_line": 3,
                "body": "Leaks the token.",
                "anchor_status": bl._ANCHOR_VERIFIED,
            },
            {
                "file": "b.go",
                "new_line": 4,
                "body": "Leaks the key.",
                "anchor_status": bl._ANCHOR_CORRECTED,
            },
            {
                "file": "c.go",
                "new_line": 5,
                "body": "Leaks the id.",
                "anchor_status": bl._ANCHOR_UNVERIFIED,
            },
            {"file": "d.go", "new_line": 6, "anchor_status": bl._ANCHOR_UNVERIFIED},
        ],
    )
    descriptions = [v["description"] for v in report["vulnerabilities"]]

    assert [bl.UNVERIFIED_LINE_NOTE in d for d in descriptions] == [
        False,
        False,
        True,
        True,
    ]
    # The last paragraph, after the finding's own text.
    assert descriptions[2].endswith(f"Leaks the id.\n\n{bl.UNVERIFIED_LINE_NOTE}")
    assert descriptions[3].endswith(bl.UNVERIFIED_LINE_NOTE)
    # The plain sentence, never the internal state name.
    assert bl._ANCHOR_UNVERIFIED not in json.dumps(report["vulnerabilities"])


def test_a_finding_the_check_never_saw_also_carries_the_note(bl_writer):
    report = _build_report(bl_writer, [{"file": "a.go", "new_line": 3, "body": "x"}])

    assert report["vulnerabilities"][0]["description"].endswith(bl.UNVERIFIED_LINE_NOTE)


QUOTE = "token = load_other_secret()"


def _quoted(bl_writer, **anchor) -> dict:
    """The one vulnerability of a report built from a finding quoting ``QUOTE``."""
    finding = {
        "file": "a.go",
        "new_line": 3,
        "code_excerpt": QUOTE,
        "body": "Leaks it.",
    }
    (vuln,) = _build_report(bl_writer, [finding | anchor])["vulnerabilities"]
    return vuln


@pytest.mark.parametrize(
    "anchor",
    [{"anchor_status": bl._ANCHOR_UNVERIFIED}, {}],
    ids=["unmatched", "unchecked"],
)
def test_a_quote_not_found_in_the_scanned_files_is_left_out(bl_writer, anchor):
    vuln = _quoted(bl_writer, **anchor)

    assert QUOTE not in json.dumps(vuln)
    assert "raw_source_code_extract" not in vuln
    # The finding itself stays, with its location and the unmatched-line note.
    assert vuln["location"] == {"file": "a.go", "start_line": 3}
    assert vuln["description"].endswith(f"Leaks it.\n\n{bl.UNVERIFIED_LINE_NOTE}")


@pytest.mark.parametrize("status", [bl._ANCHOR_VERIFIED, bl._ANCHOR_CORRECTED])
def test_a_quote_found_in_the_scanned_files_stays(bl_writer, status):
    vuln = _quoted(bl_writer, anchor_status=status)

    assert vuln["raw_source_code_extract"] == QUOTE
    assert f"```\n{QUOTE}\n```" in vuln["description"]


def test_a_secret_in_the_triage_clause_is_redacted_in_the_audit_log(bl_writer):
    token = "glpat-abcdefghijklmnopqrst12"
    (audit,) = _audit(
        bl_writer,
        [{"file": "a.go", "new_line": 3, "verdict": "KEEP", "clause": f"KEEP {token}"}],
    )
    clause = audit[bl._TRIAGE_CLAUSE_DETAIL_KEY]

    assert token not in clause
    assert "[REDACTED]" in clause
