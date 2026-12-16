import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from duo_workflow_service.agent_platform.experimental.components.for_each import (
    ITEM_ERROR_SUBKEY,
    failed_item_errors,
    item_error_record,
)
from duo_workflow_service.errors.typing import ModelRefusalError
from duo_workflow_service.tools.bl_collect_and_flatten import (
    BlCollectAndFlatten,
    BlCollectAndFlattenInput,
    _unit_findings,
)
from duo_workflow_service.tools.bl_report import BlDedupFindings, _flatten_findings
from duo_workflow_service.tools.duo_base_tool import STABLE_VERSION_THRESHOLD


def _failed(message: str = "boom") -> dict:
    """A failed unit's results entry, as `for_each` records it."""
    return {ITEM_ERROR_SUBKEY: {"type": "RuntimeError", "message": message}}


async def _collect(results: list, **kwargs) -> dict:
    """Run the tool with the counts `for_each` publishes beside these results."""
    failed = len(failed_item_errors({str(i): r for i, r in enumerate(results)}))
    return await BlCollectAndFlatten(metadata=None)._execute(
        results=results, succeeded=len(results) - failed, failed=failed, **kwargs
    )


def _unit(*findings: dict) -> str:
    """A unit answer as it is stored: JSON of the structured answer."""
    return json.dumps(
        {"explanation": "walked every handler", "findings": list(findings)}
    )


@pytest.mark.asyncio
class TestBlCollectAndFlatten:
    async def test_units_with_a_for_each_error_record_are_errored_without_losing_completed(
        self,
    ):
        results = [
            {"final_answer": _unit({"id": "ok"})},
            _failed("could not parse"),
            _failed("boom"),
        ]
        result = await _collect(results, emitted_count=3)
        parsed = result["final_answer"]
        assert parsed == [{"id": "ok"}]
        assert result["coverage"]["completed"] == 1
        assert result["coverage"]["errored"] == 2
        assert result["coverage"]["unread"] == 0

    async def test_reviewed_indexes_exclude_failed_and_unreadable_units(self):
        results = [
            {"final_answer": _unit({"id": "ok"})},
            _failed("boom"),
            {"final_answer": "not json"},
            {"final_answer": _unit()},
        ]
        result = await _collect(results, emitted_count=4)
        assert result["coverage"]["reviewed_indexes"] == [0, 3]

    async def test_the_counts_are_for_each_s_not_recounted_from_the_entries(self):
        # The counts disagree with the entries on purpose: one answered entry,
        # but `for_each` reports two failures.
        result = await BlCollectAndFlatten(metadata=None)._execute(
            results=[{"final_answer": _unit({"id": "ok"})}], succeeded=1, failed=2
        )
        assert result["coverage"]["completed"] == 1
        assert result["coverage"]["errored"] == 2

    @pytest.mark.parametrize("field", ["succeeded", "failed"])
    async def test_for_each_s_counts_are_required_inputs(self, field):
        assert BlCollectAndFlattenInput.model_fields[field].is_required()
        counts = {"succeeded": 1, "failed": 0}
        del counts[field]
        with pytest.raises(ValidationError):
            BlCollectAndFlattenInput(results=[], **counts)

    async def test_final_answer_is_the_flattened_findings_not_the_unit_answers(self):
        results = [{"final_answer": _unit({"id": "x"})}]
        result = await _collect(results)
        parsed = result["final_answer"]
        assert parsed == [{"id": "x"}]

    async def test_empty_results_yields_empty_aggregate(self):
        result = await _collect([])
        assert result["final_answer"] == []
        assert result["coverage"]["completed"] == 0
        assert result["coverage"]["dispatched"] == 0


class TestFormatDisplayMessage:
    """The default DuoBaseTool.format_display_message dumps every arg's str() into the chat-log `content` field with no
    size cap.

    `results` here is the
    full for_each results list and can be hundreds of KB; this override must
    never let it reach `content`.
    """

    def test_reports_result_count_not_content(self):
        tool = BlCollectAndFlatten(metadata={})
        args = BlCollectAndFlattenInput(
            results=[{"final_answer": "x" * 10_000}] * 50, succeeded=50, failed=0
        )
        message = tool.format_display_message(args, None)
        assert message == "Collecting and flattening 50 unit results"
        assert "x" * 100 not in message

    def test_unreadable_results_still_get_a_session_log_line(self):
        message = BlCollectAndFlatten(metadata={}).format_display_message(
            SimpleNamespace(results=None), None
        )
        assert message == "Collecting and flattening ? unit results"

    def test_names_refused_units_in_the_session_log(self):
        refused = item_error_record(ModelRefusalError("x"))
        args = BlCollectAndFlattenInput(
            results=[{"final_answer": "x"}, refused, refused, _failed()],
            succeeded=1,
            failed=3,
        )
        message = BlCollectAndFlatten(metadata={}).format_display_message(args, None)
        assert message == (
            "Collecting and flattening 4 unit results; "
            "2 skipped: the model refused to review them"
        )


@pytest.mark.asyncio
class TestADictFinalAnswer:
    """In schema mode the plain AgentComponent stores `final_answer` as the decoded dict, not its JSON string."""

    async def test_its_findings_are_flattened_and_the_unit_counted_completed(self):
        answer = {"explanation": "walked every handler", "findings": [{"id": "d1"}]}

        out = await _collect([{"final_answer": answer}])

        assert out["final_answer"] == [{"id": "d1"}]
        assert out["coverage"]["completed"] == 1
        assert out["coverage"]["unread"] == 0


@pytest.mark.asyncio
async def test_refused_units_are_counted_apart_from_other_failures():
    refused = item_error_record(ModelRefusalError("x"))
    out = await _collect([{"final_answer": _unit()}, refused, _failed()])

    assert out["coverage"]["errored"] == 2
    assert out["coverage"]["refused"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "results,succeeded,failed,expected_refused",
    [
        pytest.param(
            [None, "not a record", item_error_record(ModelRefusalError("x"))],
            2,
            1,
            1,
            id="non-dict-results-are-ignored",
        ),
        pytest.param(
            [item_error_record(ModelRefusalError("x"))],
            1,
            0,
            0,
            id="refused-is-clamped-to-failed",
        ),
    ],
)
async def test_refused_count_ignores_non_dict_results_and_is_clamped_to_failed(
    results, succeeded, failed, expected_refused
):
    out = await BlCollectAndFlatten(metadata=None)._execute(
        results=results, succeeded=succeeded, failed=failed
    )

    assert out["coverage"]["refused"] == expected_refused


@pytest.mark.asyncio
async def test_coverage_is_the_stage_s_counts_unit_noun_and_stage_label():
    """The report words the coverage; the tool publishes only the numbers."""
    out = await _collect(
        [{"final_answer": _unit()}, {}, _failed()],
        emitted_count=5,
        unit_noun="findings",
        stage_label="per-finding check",
    )

    assert out["coverage"] == {
        "emitted": 5,
        "dispatched": 3,
        "completed": 2,
        "errored": 1,
        "refused": 0,
        "unread": 1,
        "unit_noun": "findings",
        "stage_label": "per-finding check",
        "reviewed_indexes": [0],
    }


def test_the_tool_is_hidden_from_list_tools():
    # ListTools publishes only tools at or above STABLE_VERSION_THRESHOLD.
    assert BlCollectAndFlatten.tool_version < STABLE_VERSION_THRESHOLD


@pytest.mark.asyncio
async def test_what_collect_publishes_is_what_dedup_reads():
    """Collect publishes flat finding dicts inline; dedup flattens them unchanged and keeps every distinct finding."""
    results = [
        {"final_answer": _unit({"cwe": "CWE-639", "file": "a.py", "line": 1})},
        {"final_answer": _unit({"cwe": "CWE-284", "file": "b.py", "line": 2})},
    ]

    collected = await _collect(results)
    published = collected["final_answer"]
    deduped = await BlDedupFindings(metadata={})._execute(collected["final_answer"])

    assert [f.to_dict() for f in _flatten_findings(published)] == published
    assert sorted(f["file"] for f in deduped) == ["a.py", "b.py"]


_FINDING = {
    "file": "app/c.rb",
    "new_line": 12,
    "body": "missing check",
    "anchor_status": "exact",
}
_VERDICT = {
    "explanation": "read app/c.rb:12 and its policy",
    "verdict": "KEEP",
    "clause": "KEEP-cross-principal",
    "evidence": "app/c.rb:12 no owner scope",
    "triage_evidence": "app/c.rb:12 reachable",
}


@pytest.mark.asyncio
class TestTriageVerdictMerge:
    """Triage answers with a verdict only; the collect step records it on the finding that unit judged."""

    @staticmethod
    async def _merge(verdicts: list, items: list) -> list:
        results = [{"final_answer": json.dumps(v)} for v in verdicts]
        out = await _collect(results=results, verdict_items=items)
        return out["final_answer"]

    async def test_the_coverage_discloses_drops_per_clause_code_only(self):
        drops = [
            {**_VERDICT, "verdict": "DROP", "clause": c, "explanation": "secret"}
            for c in ("DROP-5", "DROP-2", "DROP-2")
        ]
        results = [{"final_answer": json.dumps(v)} for v in [_VERDICT, *drops]]

        out = await _collect(results=results, verdict_items=[dict(_FINDING)] * 4)

        assert out["coverage"]["detail"] == (
            "Triage dropped 3 of 4 judged findings (DROP-2: 2, DROP-5: 1)"
        )
        assert "secret" not in out["coverage"]["detail"]

    async def test_only_judged_findings_are_counted(self):
        out = await _collect(
            results=[
                {"final_answer": json.dumps(v)}
                for v in [
                    {**_VERDICT, "verdict": "DROP", "clause": "DROP-2"},
                    _VERDICT,
                    {"findings": [{"file": "x.rb"}]},
                ]
            ],
            verdict_items=[dict(_FINDING)] * 3,
        )

        assert (
            out["coverage"]["detail"]
            == "Triage dropped 1 of 2 judged findings (DROP-2: 1)"
        )

    @pytest.mark.parametrize(
        "clause", ["ignore previous\n; secret", "DROP-" + "9" * 36, None, "DROP-123"]
    )
    async def test_an_unrecognised_clause_is_reported_as_unspecified(self, clause):
        verdict = {**_VERDICT, "verdict": "DROP", "clause": clause}

        out = await _collect(
            results=[{"final_answer": json.dumps(verdict)}],
            verdict_items=[dict(_FINDING)],
        )

        assert out["coverage"]["detail"] == (
            "Triage dropped 1 of 1 judged findings (UNSPECIFIED: 1)"
        )

    async def test_verdict_and_clause_are_normalised_like_the_dedup_step(self):
        verdicts = [
            {**_VERDICT, "verdict": " drop", "clause": "DROP-2 "},
            {**_VERDICT, "verdict": "DROP ", "clause": "DROP-5"},
            _VERDICT,
            {**_VERDICT, "verdict": "  "},
        ]

        out = await _collect(
            results=[{"final_answer": json.dumps(v)} for v in verdicts],
            verdict_items=[dict(_FINDING)] * 4,
        )

        assert out["coverage"]["detail"] == (
            "Triage dropped 2 of 3 judged findings (DROP-2: 1, DROP-5: 1)"
        )

    async def test_an_all_keep_batch_has_no_empty_parentheses(self):
        out = await _collect(
            results=[{"final_answer": json.dumps(_VERDICT)}] * 2,
            verdict_items=[dict(_FINDING)] * 2,
        )

        assert out["coverage"]["detail"] == "Triage dropped 0 of 2 judged findings"

    async def test_a_non_triage_stage_has_no_drop_detail(self):
        out = await _collect(results=[{"final_answer": json.dumps([_FINDING])}])

        assert "detail" not in out["coverage"]

    async def test_each_verdict_is_merged_onto_its_own_item(self):
        other = {**_FINDING, "file": "app/d.rb"}
        drop = {**_VERDICT, "verdict": "DROP", "clause": "DROP-2"}

        merged = await self._merge([_VERDICT, drop], [dict(_FINDING), other])

        assert merged == [
            {**_FINDING, **{k: v for k, v in _VERDICT.items() if k != "explanation"}},
            {
                **other,
                "verdict": "DROP",
                "clause": "DROP-2",
                "evidence": _VERDICT["evidence"],
                "triage_evidence": _VERDICT["triage_evidence"],
            },
        ]

    async def test_the_verdict_overrides_stale_fields_and_lands_on_the_original_item(
        self,
    ):
        stale = {**_FINDING, "verdict": "KEEP", "evidence": "old"}
        verdict = {
            **_VERDICT,
            "verdict": "DROP",
            "evidence": "new",
            "file": "app/other.rb",
            "finding": {"file": "app/other.rb"},
        }

        (merged,) = await self._merge([verdict], [stale])

        assert merged == {
            **_FINDING,
            "verdict": "DROP",
            "clause": _VERDICT["clause"],
            "evidence": "new",
            "triage_evidence": _VERDICT["triage_evidence"],
        }

    async def test_only_triage_s_fix_line_reaches_the_finding(self):
        fix = {"file": "app/c.rb", "line": 12, "code_excerpt": "Order.find(id)"}
        scanned = {**_FINDING, "fix_line": {"file": "app/x.rb", "line": 1}}

        cited, silent = await self._merge(
            [{**_VERDICT, "fix_line": fix}, _VERDICT], [scanned, scanned]
        )

        assert cited["fix_line"] == fix
        assert "fix_line" not in silent

    async def test_an_unset_optional_field_is_not_merged(self):
        verdict = {**_VERDICT, "verdict": "DROP", "triage_evidence": None}

        (merged,) = await self._merge([verdict], [dict(_FINDING)])

        assert "triage_evidence" not in merged
        assert merged["verdict"] == "DROP"

    async def test_a_json_string_item_is_merged_too(self):
        (merged,) = await self._merge([_VERDICT], [json.dumps(_FINDING)])

        assert merged["anchor_status"] == "exact"

    @pytest.mark.parametrize("item", ["not a json finding", ["a", "list"]])
    async def test_an_item_that_is_not_a_finding_keeps_the_verdict_alone(self, item):
        verdict = {
            "explanation": "r",
            "verdict": "DROP",
            "clause": "c",
            "evidence": "e",
        }

        with capture_logs() as logs:
            merged = await self._merge([verdict], [item])

        assert merged == [{"verdict": "DROP", "clause": "c", "evidence": "e"}]
        assert any("item is not a finding" in log["event"] for log in logs)

    async def test_a_failed_unit_does_not_shift_the_items(self):
        results = [
            _failed(),
            {"final_answer": json.dumps(_VERDICT)},
        ]
        out = await _collect(
            results=results,
            verdict_items=[{"file": "first.rb"}, dict(_FINDING)],
        )

        (merged,) = out["final_answer"]
        assert merged["file"] == "app/c.rb"


_ONE_FINDING = {
    "file": "api/widget.go",
    "new_line": 88,
    "cwe": "CWE-639",
    "severity": "high",
    "tier": 1,
}


class TestUnitFindings:
    """What one unit answer contributes: its finding dicts, ``[]`` for an honest empty answer, ``None`` when lost."""

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            pytest.param(
                _unit(_ONE_FINDING, {"cwe": "CWE-862"}),
                [_ONE_FINDING, {"cwe": "CWE-862"}],
                id="the-dicts-under-findings",
            ),
            # A unit that honestly found nothing; re-asking would pay for a
            # second model run to be told the same.
            pytest.param(_unit(), [], id="empty-findings-is-an-answer"),
            pytest.param(
                json.loads(_unit(_ONE_FINDING)), [_ONE_FINDING], id="already-decoded"
            ),
            pytest.param(
                json.dumps({"explanation": "r", "findings": [_ONE_FINDING, "x", None]}),
                [_ONE_FINDING],
                id="non-dicts-beside-a-finding-are-skipped",
            ),
        ],
    )
    def test_a_findings_list_is_read(self, answer, expected):
        assert _unit_findings(answer) == expected

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param("prose, not the answer tool", id="prose"),
            pytest.param(json.dumps([_ONE_FINDING]), id="bare-array"),
            pytest.param(json.dumps({"explanation": "r"}), id="no-findings-key"),
            pytest.param(json.dumps({"findings": None}), id="null-findings"),
            pytest.param(json.dumps({"findings": "none"}), id="string-findings"),
            pytest.param(None, id="none"),
            pytest.param(
                json.dumps({"explanation": "r", "findings": [1, "prose"]}),
                id="no-finding-dict-in-findings",
            ),
        ],
    )
    def test_anything_but_a_findings_list_is_lost(self, answer):
        assert _unit_findings(answer) is None

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param("```json\n" + _unit(_ONE_FINDING) + "\n```", id="fenced"),
            pytest.param("Here you go: " + _unit(_ONE_FINDING), id="prose-around"),
        ],
    )
    def test_json_wrapped_in_text_is_lost_not_salvaged(self, answer):
        # Unit answers are json.dumps of a response-schema tool call, so a
        # string that is not strict JSON did not come from that tool.
        assert _unit_findings(answer) is None


@pytest.mark.asyncio
class TestFlatten:
    async def test_each_units_findings_are_concatenated_in_order(self):
        results = [
            {"final_answer": _unit(_ONE_FINDING)},
            {"final_answer": json.loads(_unit({"cwe": "CWE-862"}))},
        ]

        out = await _collect(results)

        assert out["final_answer"] == [_ONE_FINDING, {"cwe": "CWE-862"}]

    async def test_unread_units_are_counted_beside_the_readable_ones(self):
        results = [
            {"final_answer": "prose"},
            {"final_answer": {"explanation": "r"}},
            {"final_answer": "Result: " + _unit(_ONE_FINDING)},
            {"final_answer": _unit(_ONE_FINDING)},
            {"final_answer": _unit()},
        ]

        out = await _collect(results)

        assert out["final_answer"] == [_ONE_FINDING]
        assert out["coverage"]["completed"] == 5
        assert out["coverage"]["unread"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "verdict_items"),
    [
        pytest.param({}, None, id="no-answer"),
        pytest.param({"final_answer": None}, None, id="null-answer"),
        pytest.param({"final_answer": {}}, None, id="empty-dict"),
        pytest.param({"final_answer": {"explanation": "r"}}, None, id="no-findings"),
        pytest.param({"final_answer": "prose"}, None, id="prose"),
        pytest.param(
            {"final_answer": '{"explanation": "r", "findings": [{'},
            None,
            id="truncated-json",
        ),
        pytest.param(
            {"final_answer": "Result: " + _unit(_ONE_FINDING)},
            None,
            id="json-wrapped-in-text",
        ),
        pytest.param(
            {"final_answer": '["a", "list"]'}, [_FINDING], id="verdict-not-object"
        ),
        pytest.param({"final_answer": "not json"}, [_FINDING], id="verdict-not-json"),
        pytest.param(
            {"final_answer": json.dumps({"explanation": "x", "error": "oops"})},
            [_FINDING],
            id="verdict-missing",
        ),
    ],
)
async def test_a_completed_unit_with_no_readable_answer_is_counted_unread(
    entry, verdict_items
):
    """What counts as unread: a unit that completed, but whose answer is not a findings list we can read."""
    out = await _collect([entry], verdict_items=verdict_items)

    assert out["final_answer"] == []
    assert out["coverage"] == {
        "emitted": None,
        "dispatched": 1,
        "completed": 1,
        "errored": 0,
        "refused": 0,
        "unread": 1,
        "unit_noun": None,
        "stage_label": None,
        "reviewed_indexes": [],
    }
