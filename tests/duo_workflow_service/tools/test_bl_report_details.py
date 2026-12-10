# pylint: disable=file-naming-for-tests
"""Tests that BL pipeline internals and unmatched quotes stay out of the SAST report, and an unmatched line is said."""

import json
from textwrap import dedent
from unittest.mock import patch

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


SOURCE = "package a\n\nfunc Leak() {\n\tif nil == user {\n\t\tsend(token)\n\t}\n}\n"


async def _scanned(bl_writer, quote: str, line: int) -> tuple:
    """The written report, and its one vulnerability, for a finding quoting ``quote`` at ``line`` of ``SOURCE``."""
    writes = {}

    async def _fake(metadata, action):
        if action.HasField("runReadFile"):
            return SOURCE
        writes["contents"] = action.runWriteFile.contents
        return "ok"

    finding = {"file": "a.go", "new_line": line, "code_excerpt": quote, "body": "b"}
    with patch.object(bl, "_execute_action", side_effect=_fake):
        await bl_writer._execute(json.dumps([finding]))
    report = json.loads(writes["contents"])
    (vuln,) = report["vulnerabilities"]
    return report, vuln


@pytest.mark.parametrize(
    "quote, line, written",
    [
        # One line matches, the other is code from somewhere else.
        (
            "if nil == user {\n  send(load_other_secret())",
            4,
            "\tif nil == user {\n\t\tsend(token)",
        ),
        ("if nil == user {\n  send(token)", 4, "\tif nil == user {\n\t\tsend(token)"),
        # A substring match writes the whole line it matched.
        ("nil", 4, "\tif nil == user {"),
        # Corrected: the line moved to where the quote really is.
        ("send(token)", 2, "\t\tsend(token)"),
    ],
    ids=["partly-foreign", "whole", "substring", "corrected"],
)
@pytest.mark.asyncio
async def test_a_located_quote_is_written_as_the_scanned_files_lines(
    bl_writer, quote, line, written
):
    report, vuln = await _scanned(bl_writer, quote, line)

    assert vuln["raw_source_code_extract"] == written
    assert f"```\n{dedent(written)}\n```" in vuln["description"]
    assert "load_other_secret" not in json.dumps(report)


def test_the_window_aligns_on_a_later_quote_line():
    # Line 5 matches the quote's second line, so the window starts at line 4.
    assert (
        bl._scanned_excerpt(SOURCE, "if nil == user {\n  send(token)", 5)
        == "\tif nil == user {\n\t\tsend(token)"
    )


@pytest.mark.parametrize(
    "quote, line",
    [("send(token)", 0), ("send(token)", 99), ("", 5), ("  \n\t\n", 5)],
    ids=["line-zero", "past-the-end", "empty-quote", "blank-quote"],
)
def test_no_window_means_no_excerpt(quote, line):
    assert bl._scanned_excerpt(SOURCE, quote, line) == ""


def test_a_verified_finding_whose_file_was_not_read_writes_no_quote(bl_writer):
    (vuln,) = _build_report(
        bl_writer,
        [
            {
                "file": "a.go",
                "new_line": 5,
                "code_excerpt": "send(token)",
                "anchor_status": bl._ANCHOR_VERIFIED,
            }
        ],
        sources={"b.go": SOURCE},
    )["vulnerabilities"]

    assert "raw_source_code_extract" not in vuln
    assert "send(token)" not in json.dumps(vuln)
    assert vuln["location"] == {"file": "a.go", "start_line": 5}


@pytest.mark.asyncio
async def test_the_corrected_line_is_where_the_excerpt_comes_from(bl_writer):
    _, vuln = await _scanned(bl_writer, "send(token)", 2)

    assert vuln["location"] == {"file": "a.go", "start_line": 5}


@pytest.mark.asyncio
async def test_a_quote_not_found_in_the_scanned_files_is_left_out(bl_writer):
    report, vuln = await _scanned(bl_writer, "token = load_other_secret()", 4)

    assert "load_other_secret" not in json.dumps(report)
    assert "raw_source_code_extract" not in vuln
    # The finding itself stays, with its location and the unmatched-line note.
    assert vuln["location"] == {"file": "a.go", "start_line": 4}
    assert vuln["description"].endswith(f"b\n\n{bl.UNVERIFIED_LINE_NOTE}")


def test_a_finding_the_check_never_saw_writes_no_quote(bl_writer):
    (vuln,) = _build_report(
        bl_writer, [{"file": "a.go", "new_line": 3, "code_excerpt": "steal()"}]
    )["vulnerabilities"]

    assert "steal()" not in json.dumps(vuln)


def test_a_secret_in_the_triage_clause_is_redacted_in_the_audit_log(bl_writer):
    token = "glpat-abcdefghijklmnopqrst12"
    (audit,) = _audit(
        bl_writer,
        [{"file": "a.go", "new_line": 3, "verdict": "KEEP", "clause": f"KEEP {token}"}],
    )
    clause = audit[bl._TRIAGE_CLAUSE_DETAIL_KEY]

    assert token not in clause
    assert "[REDACTED]" in clause
