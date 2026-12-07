"""Tests for the pure BL findings helpers shared by the dedup and report-writer tools."""

import pytest
from langchain_core.tools import ToolException

from duo_workflow_service.bl_security.findings import (
    FLOW_MAX_STEPS,
    Finding,
    FlowStep,
    coerce_to_list,
    findings_input,
    json_or_none,
    parse_flow,
)


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"line": "42"}, 42),
        ({"line": "not-a-number"}, 0),
        ({"new_line": 7}, 7),
        ({}, 0),
    ],
)
def test_line_of(finding, expected):
    assert Finding.from_dict(finding).line == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        ([1, 2], [1, 2]),
        ("[1, 2]", [1, 2]),
        ({"a": 1}, [{"a": 1}]),
    ],
)
def test_coerce_to_list(raw, expected):
    assert coerce_to_list(raw) == expected


@pytest.mark.parametrize("text", ["[1, 2] -- done", "```json\n[1, 2]\n```", "x"])
def test_coerce_to_list_reads_strict_json_only(text):
    # Every input was written by an earlier step with json.dumps, so text
    # around a JSON value is a defect, not prose to salvage the value from.
    assert coerce_to_list(text) == []


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"cwe": "CWE-639"}, "639"),
        ({"CWE": 862}, "862"),
        ({"cwe": "none"}, ""),
        ({}, ""),
    ],
)
def test_cwe_digits(finding, expected):
    assert Finding.from_dict(finding).cwe == expected


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"code_excerpt": "a", "excerpt": "b"}, "a"),
        ({"excerpt": "b"}, "b"),
        ({}, ""),
    ],
)
def test_excerpt_of(finding, expected):
    assert Finding.from_dict(finding).excerpt == expected


def test_norm_excerpt_collapses_whitespace_and_case():
    finding = Finding.from_dict({"code_excerpt": "  Foo(\n\t X )  "})
    assert finding.norm_excerpt == "foo( x )"


_KEYED = {"cwe": "CWE-639", "path": "a.py", "line": 9, "excerpt": "Get(Id)"}


def test_dedup_key_is_cwe_file_line_bucket_and_normalized_excerpt():
    assert Finding.from_dict(_KEYED).dedup_key() == ("639", "a.py", 2, "get(id)")


@pytest.mark.parametrize(
    ("change", "same_key"),
    [
        ({"line": 8}, True),  # same line bucket (8 // 4 == 9 // 4)
        ({"line": 12}, False),  # next line bucket
        ({"excerpt": "other"}, False),  # same bucket, different statement
    ],
)
def test_dedup_key_buckets_lines_and_keeps_the_excerpt(change, same_key):
    changed = Finding.from_dict({**_KEYED, **change})
    assert (changed.dedup_key() == Finding.from_dict(_KEYED).dedup_key()) is same_key


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ("not json", None),
    ],
)
def test_json_or_none(text, expected):
    assert json_or_none(text) == expected


@pytest.mark.parametrize("raw", [[1], "[1]", " [1] "])
def test_findings_input_accepts_a_list(raw):
    assert findings_input(raw, "findings") == [1]


@pytest.mark.parametrize("raw", [None, "Error: x [0]", "{}", {}, 42])
def test_findings_input_refuses_anything_else(raw):
    with pytest.raises(ToolException, match="`findings` is not a findings list"):
        findings_input(raw, "findings")


def test_findings_input_redacts_secrets_in_the_error():
    token = "glpat-abcdefghijklmnopqrst12"
    with pytest.raises(ToolException) as exc:
        findings_input(f"Error: failed reading key = '{token}'", "findings")
    assert token not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"verdict": " drop "}, "DROP"),
        ({}, ""),
    ],
)
def test_verdict_of(finding, expected):
    assert Finding.from_dict(finding).verdict == expected


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"clause": " KEEP-x "}, "KEEP-x"),
        ({}, ""),
    ],
)
def test_audit_clause_of(finding, expected):
    assert Finding.from_dict(finding).clause == expected


class TestFinding:
    MODEL_DICT = {
        "CWE": 639,
        "path": "app/a.py",
        "lineNumber": "12",
        "excerpt": "  User.find(params[:id])  ",
        "description": "IDOR on the user lookup.",
        "severity": "high",
        "verdict": " keep ",
        "clause": " KEEP-missing-guard ",
        "triage_evidence": " no owner check ",
        "tier": 1,
    }

    def test_from_dict_resolves_the_model_key_aliases(self):
        f = Finding.from_dict(self.MODEL_DICT)

        assert (f.cwe, f.file, f.line) == ("639", "app/a.py", 12)
        assert f.excerpt == "  User.find(params[:id])  "
        assert f.norm_excerpt == "user.find(params[:id])"
        assert (f.body, f.text) == ("", "IDOR on the user lookup.")
        assert (f.verdict, f.clause, f.evidence) == (
            "KEEP",
            "KEEP-missing-guard",
            "no owner check",
        )

    def test_to_dict_returns_the_dict_as_written(self):
        assert Finding.from_dict(self.MODEL_DICT).to_dict() == self.MODEL_DICT

    def test_to_dict_returns_a_copy(self):
        f = Finding.from_dict(self.MODEL_DICT)
        out = f.to_dict()
        out["added_by_caller"] = True
        out["tier"] = 2
        assert "added_by_caller" not in f.raw
        assert f.raw["tier"] == 1
        assert f.to_dict() == self.MODEL_DICT

    def test_body_wins_over_description(self):
        f = Finding.from_dict({"body": "b", "description": "d"})
        assert f.text == "b"

    def test_a_non_string_file_is_read_as_text(self):
        # A list would be unhashable in every dedup key.
        assert Finding.from_dict({"file": ["a.py"]}).file == "['a.py']"

    def test_non_string_prose_is_read_as_text(self):
        assert Finding.from_dict({"body": ["a dos"]}).body == "['a dos']"
        assert Finding.from_dict({"body": "", "description": 7}).text == "7"

    def test_file_wins_over_path(self):
        assert Finding.from_dict({"file": "a.py", "path": "b.py"}).file == "a.py"

    def test_keeps_its_own_copy_and_is_hashable(self):
        raw = dict(self.MODEL_DICT)
        f = Finding.from_dict(raw)
        raw["tier"] = 2
        assert f.to_dict() == self.MODEL_DICT
        assert hash(f) == hash(Finding.from_dict(self.MODEL_DICT))

    def test_with_changes_writes_only_the_given_keys_into_raw_and_fields(self):
        f = Finding.from_dict({"file": "a.py", "new_line": 1, "tier": 1})
        g = f.with_changes(
            file="b.py", new_line=7, anchor_status="corrected", anchor_claimed_line=1
        )

        assert (g.file, g.line, g.anchor_status, g.anchor_claimed_line) == (
            "b.py",
            7,
            "corrected",
            "1",
        )
        assert g.to_dict() == {
            "file": "b.py",
            "new_line": 7,
            "tier": 1,
            "anchor_status": "corrected",
            "anchor_claimed_line": 1,
        }
        assert (g.claimed_file, g.anchor_reason) == ("", "")

    def test_with_changes_leaves_the_original_untouched(self):
        f = Finding.from_dict({"file": "a.py"})
        f.with_changes(file="b.py", claimed_file="a.py", anchor_reason="r")

        assert f.to_dict() == {"file": "a.py"}
        assert (f.file, f.claimed_file, f.anchor_reason) == ("a.py", "", "")


def test_a_flow_parses_to_steps_entry_first():
    raw = [
        {"file": "routes.js", "line": 1, "code_excerpt": "router.post(x)"},
        {"file": "orders.js", "line": "3", "excerpt": "order.refund()"},
    ]

    assert parse_flow(raw) == (
        FlowStep("routes.js", 1, "router.post(x)"),
        FlowStep("orders.js", 3, "order.refund()"),
    )


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "not a list",
        [],
        [{"file": "a.js", "line": 1, "code_excerpt": "x"}, "step"],
        [{"file": "a.js", "line": 1}],
        [{"file": "", "line": 1, "code_excerpt": "x"}],
        [{"file": ["a.js"], "line": 1, "code_excerpt": "x"}],
        [{"line": 1, "code_excerpt": "x"}],
        [
            {"file": "a.js", "line": 1, "code_excerpt": "x"},
            {"line": 2, "code_excerpt": "y"},
            {"file": "a.js", "line": 3, "code_excerpt": "z"},
        ],
        [
            {"file": "a.js", "line": 1, "code_excerpt": "x"},
            {"file": "a.js", "line": 2},
            {"file": "a.js", "line": 3, "code_excerpt": "z"},
        ],
    ],
)
def test_a_malformed_flow_parses_to_no_steps(raw):
    assert parse_flow(raw) == ()


def test_an_overlong_flow_keeps_its_sink():
    raw = [
        {"file": "a.js", "line": n, "code_excerpt": f"step{n}"}
        for n in range(1, FLOW_MAX_STEPS + 3)
    ]

    steps = parse_flow(raw)

    assert len(steps) == FLOW_MAX_STEPS
    assert steps[-1].excerpt == f"step{FLOW_MAX_STEPS + 2}"
