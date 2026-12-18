"""Tests for the deterministic bl_write_sast_report tool."""

import json
import re
from typing import Optional
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.tools import ToolException
from structlog.testing import capture_logs

import duo_workflow_service.tools.bl_report as dedup_mod
import duo_workflow_service.tools.bl_write_sast_report as bl
from ai_gateway.model_metadata import ModelMetadata, ModelMetadataByTag
from ai_gateway.model_selection import ModelSelectionConfig
from contract import contract_pb2
from duo_workflow_service.bl_security.findings import TRIAGE_CLAUSE_MAX, Finding
from duo_workflow_service.tools.bl_write_sast_report import (
    BlWriteSastReport,
    BlWriteSastReportInput,
)
from duo_workflow_service.tools.duo_base_tool import STABLE_VERSION_THRESHOLD
from lib.context import current_model_metadata_with_size_context


# The writer's helpers take parsed findings. These run them on the dicts the
# tests are written in, and hand dicts back, so assertions read the keys the
# writer records (``Finding.to_dict`` carries them).
def _parsed(findings):
    return [Finding.from_dict(f) for f in findings]


async def _verify_anchors(writer, findings, *args):
    parsed = _parsed(findings)
    counts = await writer._verify_anchors(parsed, *args)
    findings[:] = [f.to_dict() for f in parsed]
    return counts


def _build_report(writer, findings, *args, **kwargs):
    return writer._build_report(_parsed(findings), *args, **kwargs)


def _collapse_after_reanchor(findings, *args):
    return [f.to_dict() for f in bl._collapse_after_reanchor(_parsed(findings), *args)]


def _audit(writer, findings, **kwargs):
    """The per-finding audit records ``_build_report`` logs, in report order."""
    with capture_logs() as logs:
        _build_report(writer, findings, **kwargs)
    return [log for log in logs if log["event"] == "bl_write_sast_report finding"]


def _patch_execute(**kwargs):
    """Patch the executor round trip the tool awaits; ``kwargs`` configure its ``AsyncMock``."""
    return patch.object(bl, "_execute_action", new_callable=AsyncMock, **kwargs)


def _sent(execute: AsyncMock, field: str) -> list:
    """The ``field`` payloads of the actions the patched ``_execute_action`` was awaited with."""
    return [
        getattr(action, field)
        for _, action in (call.args for call in execute.await_args_list)
        if action.HasField(field)
    ]


def test_the_bl_tools_are_hidden_from_list_tools():
    # ListTools publishes only tools at or above STABLE_VERSION_THRESHOLD.
    assert BlWriteSastReport.tool_version < STABLE_VERSION_THRESHOLD


class TestModelDetail:
    """The `Model` value: which model reviewed, which effort level capped it, and nothing invented."""

    @pytest.mark.parametrize(
        ("name", "scan_effort", "expected"),
        [
            ("Claude Sonnet 5.5", "low", "Claude Sonnet 5.5 (low scan effort)"),
            ("Claude Sonnet 5.5", "  HIGH ", "Claude Sonnet 5.5 (high scan effort)"),
            ("Claude Sonnet 5.5", None, "Claude Sonnet 5.5"),
            ("Claude Sonnet 5.5", "turbo", "Claude Sonnet 5.5"),
            ("Claude Sonnet 5.5", 7, "Claude Sonnet 5.5"),
            ("", "low", ""),
        ],
    )
    def test_the_effort_is_named_beside_the_model(self, name, scan_effort, expected):
        # A declared level is named after the model; anything else leaves the bare
        # name, never echoed back to the customer.
        assert bl._model_detail(name, scan_effort) == expected

    @staticmethod
    def _by_tag(identifier: str, friendly_name: Optional[str] = None):
        """A real by-tag metadata whose default is the model `identifier` names.

        `friendly_name` is set explicitly, because the real builder always fills it: leaving it out
        would test a metadata this service never receives.
        """
        definition = ModelSelectionConfig.instance().get_model(identifier)
        return ModelMetadataByTag(
            default=ModelMetadata(
                llm_definition=definition,
                name=identifier,
                provider="gitlab",
                friendly_name=friendly_name,
            ),
            by_tag={},
        )

    def _name_with(self, metadata) -> str:
        # `reset_context` clears the context var after each test.
        current_model_metadata_with_size_context.set(metadata)
        return bl._model_name()

    def test_the_name_is_the_routed_default_model(self):
        # Routing swaps `default` to the model it picked, so the row names the model
        # that actually ran the prompts, not the one the by-tag table lists first.
        asked = self._by_tag("claude_haiku_4_5_20251001_vertex")
        routed = asked.model_copy(
            update={"default": self._by_tag("claude_sonnet_5_5_vertex").default}
        )

        assert self._name_with(asked) == "Claude Haiku 4.5"
        assert self._name_with(routed) == "Claude Sonnet 5.5"

    def test_no_metadata_names_no_model(self):
        assert self._name_with(None) == ""

    @pytest.mark.parametrize(
        ("friendly_name", "expected"),
        [
            ("Sonnet (custom)", "Sonnet (custom)"),
            ("  ", "Claude Sonnet 5.5"),
            (None, "Claude Sonnet 5.5"),
        ],
        ids=["friendly-name-wins", "blank-falls-back", "missing-falls-back"],
    )
    def test_the_friendly_name_wins_and_a_blank_one_falls_back(
        self, friendly_name, expected
    ):
        # A blank or missing friendly name is not a name: it falls back rather than erasing the row.
        metadata = self._by_tag("claude_sonnet_5_5_vertex", friendly_name)

        assert self._name_with(metadata) == expected

    @pytest.mark.asyncio
    async def test_execute_writes_the_row_from_the_run_s_metadata(self, bl_writer):
        # The entry point: the row comes from the context, never from the tool's
        # arguments, so this is the spec that fails if the join is dropped.
        written = {}

        async def _fake(metadata, action):
            if action.HasField("runWriteFile"):
                written["contents"] = action.runWriteFile.contents
            return "ok"

        # `reset_context` resets the context var after each test.
        current_model_metadata_with_size_context.set(
            self._by_tag("claude_sonnet_5_5_vertex")
        )
        with patch.object(bl, "_execute_action", new_callable=AsyncMock) as execute:
            execute.side_effect = _fake
            await bl_writer._execute(
                [{"file": "a.rb", "body": "x"}], scan_effort="standard"
            )

        report = json.loads(written["contents"])
        assert report["vulnerabilities"][0]["details"]["Model"]["value"] == (
            "Claude Sonnet 5.5 (standard scan effort)"
        )
        # No discovery line here and no bound cap, so the message still names the effort.
        assert "Model: Claude Sonnet 5.5 (standard scan effort)" in [
            m["value"] for m in report["scan"]["messages"]
        ]

    @staticmethod
    def _set_model():
        current_model_metadata_with_size_context.set(
            TestModelDetail._by_tag("claude_sonnet_5_5_vertex")
        )

    @staticmethod
    async def _written_report(bl_writer, **kwargs):
        written = {}

        async def _fake(metadata, action):
            if action.HasField("runWriteFile"):
                written["contents"] = action.runWriteFile.contents
            return "ok"

        with patch.object(bl, "_execute_action", new_callable=AsyncMock) as execute:
            execute.side_effect = _fake
            await bl_writer._execute([{"file": "a.rb", "body": "x"}], **kwargs)
        return written["contents"]

    @pytest.mark.asyncio
    async def test_the_model_message_sits_with_the_scan_disclosure(self, bl_writer):
        self._set_model()
        report = json.loads(await self._written_report(bl_writer))
        values = [m["value"] for m in report["scan"]["messages"]]

        assert "Model: Claude Sonnet 5.5" in values
        assert values[-1].startswith(bl._ANCHOR_MESSAGE_PREFIX)

    @pytest.mark.asyncio
    async def test_the_model_message_keeps_the_level_when_no_other_line_states_it(
        self, bl_writer
    ):
        self._set_model()
        report = json.loads(await self._written_report(bl_writer, scan_effort="low"))
        values = [m["value"] for m in report["scan"]["messages"]]

        assert "Model: Claude Sonnet 5.5 (low scan effort)" in values

    @pytest.mark.asyncio
    async def test_the_model_message_leaves_the_level_to_the_discovery_line(
        self, bl_writer
    ):
        self._set_model()
        report = json.loads(
            await self._written_report(
                bl_writer,
                scan_effort="low",
                discovery_units=[{"name": "a", "files": ["a.rb"]}],
            )
        )
        values = [m["value"] for m in report["scan"]["messages"]]

        assert any(v.startswith("Discovery: effort low") for v in values)
        assert "Model: Claude Sonnet 5.5" in values
        assert not any("(low scan effort)" in v for v in values)

    @pytest.mark.asyncio
    async def test_the_model_message_keeps_the_level_when_the_stage_is_turned_off(
        self, bl_writer
    ):
        # A stage that dispatched nothing emits a warning that names no level, so the
        # model line has to keep it.
        self._set_model()
        report = json.loads(
            await self._written_report(
                bl_writer,
                scan_effort="low",
                review_coverage={
                    "emitted": 10,
                    "dispatched": 0,
                    "completed": 0,
                    "errored": 0,
                    "unread": 0,
                    "unit_noun": "file groups",
                },
            )
        )
        values = [m["value"] for m in report["scan"]["messages"]]

        assert not any("This scan ran at the low effort level." in v for v in values)
        assert "Model: Claude Sonnet 5.5 (low scan effort)" in values

    @pytest.mark.asyncio
    async def test_the_model_message_keeps_the_level_when_a_findings_cap_binds(
        self, bl_writer
    ):
        # The cap here is a findings cap, and `_file_group_cap_bound` only counts the
        # file-group noun, so the model line keeps the level.
        self._set_model()
        report = json.loads(
            await self._written_report(
                bl_writer,
                scan_effort="low",
                triage_coverage={
                    "emitted": 432,
                    "dispatched": 150,
                    "completed": 150,
                    "errored": 0,
                    "unread": 0,
                    "unit_noun": "findings",
                },
            )
        )
        values = [m["value"] for m in report["scan"]["messages"]]

        assert "Model: Claude Sonnet 5.5 (low scan effort)" in values

    @pytest.mark.asyncio
    async def test_the_model_message_keeps_the_level_for_an_undeclared_effort(
        self, bl_writer
    ):
        # An effort the table does not know leaves `_model_detail` bare, so there is no
        # level to drop and the line still names the model.
        self._set_model()
        report = json.loads(
            await self._written_report(
                bl_writer, scan_effort="turbo", review_coverage=_FILE_GROUP_CAP
            )
        )
        values = [m["value"] for m in report["scan"]["messages"]]

        assert "Model: Claude Sonnet 5.5" in values

    @pytest.mark.asyncio
    async def test_the_model_message_leaves_the_level_to_a_bound_cap_warning(
        self, bl_writer
    ):
        self._set_model()
        report = json.loads(
            await self._written_report(
                bl_writer, scan_effort="low", review_coverage=_FILE_GROUP_CAP
            )
        )
        values = [m["value"] for m in report["scan"]["messages"]]

        assert any("This scan ran at the low effort level." in v for v in values)
        assert "Model: Claude Sonnet 5.5" in values

    @pytest.mark.asyncio
    async def test_execute_writes_no_row_when_no_metadata_reached_the_run(
        self, bl_writer
    ):
        # The path the approved rule names: no metadata, no row, even with an effort set.
        written = {}

        async def _fake(metadata, action):
            if action.HasField("runWriteFile"):
                written["contents"] = action.runWriteFile.contents
            return "ok"

        # The explicit set says what this test is about; `reset_context` clears it after.
        current_model_metadata_with_size_context.set(None)
        with patch.object(bl, "_execute_action", new_callable=AsyncMock) as execute:
            execute.side_effect = _fake
            await bl_writer._execute([{"file": "a.rb", "body": "x"}], scan_effort="low")

        assert written["contents"]
        report = json.loads(written["contents"])
        assert "details" not in report["vulnerabilities"][0]
        assert not any(
            m["value"].startswith("Model:") for m in report["scan"]["messages"]
        )


def test_the_report_writer_takes_no_project_id():
    """Nothing in the report comes from the project id, so the tool does not accept one."""
    assert "project_id" not in BlWriteSastReportInput.model_fields


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
class TestHelpers:
    def test_find_excerpt_line_empty_and_no_match(self):
        assert bl._find_excerpt_line("", "x") == 0
        assert bl._find_excerpt_line("some content", "") == 0
        assert bl._find_excerpt_line("a\nb\nc", "zzz") == 0

    def test_find_excerpt_line_hint_picks_closest(self):
        content = "x\nfoo(bar)\ny\nfoo(bar)\nz"
        # two matches on lines 2 and 4; hint biases toward the closer one
        assert bl._find_excerpt_line(content, "foo(bar)", hint=4) == 4
        assert bl._find_excerpt_line(content, "foo(bar)") == 2

    def test_find_excerpt_line_first_line_fallback(self):
        # whole multi-line excerpt does not match, but its first line does
        content = "def handler():\n    do_thing()\n    return 1"
        assert bl._find_excerpt_line(content, "def handler():\n    REFORMATTED") == 1

    def test_find_excerpt_line_prefers_the_line_that_pins_one_site(self):
        """A quote opening on a repeated annotation must anchor on its unique line.

        The excerpt opens with a decorator that recurs at an unrelated site far away. Anchoring on the FIRST excerpt
        line makes the finding land on that unrelated site; the signature line inside the same excerpt occurs once and
        identifies the real one.
        """
        content = "\n".join(
            ["@guard_post"]  # line 1 - the decoy occurrence
            + ["    def unrelated_sibling(self):"]
            + ["filler"] * 20
            + ["@guard_post"]  # line 23 - the real site
            + ["    def target_handler(self):"]  # line 24
            + ["        return do_work()"]
        )
        excerpt = "@guard_post\n    def target_handler(self):\n        return do_work()"
        # hint is absent/wrong, exactly the condition the anchor pass exists for
        assert bl._find_excerpt_line(content, excerpt) == 24
        assert bl._find_excerpt_line(content, excerpt, hint=1) == 24
        assert bl._find_excerpt_line(content, excerpt, hint=999) == 24

    def test_find_excerpt_line_ambiguous_everywhere_still_uses_hint(self):
        """When no excerpt line is unique, fall back to fewest-matches + hint."""
        content = "\n".join(["a()", "b()", "filler", "a()", "b()"])
        excerpt = "a()\nb()"
        assert bl._find_excerpt_line(content, excerpt, hint=5) == 4
        assert bl._find_excerpt_line(content, excerpt) == 1

    def test_find_excerpt_line_ignores_structural_only_excerpt_lines(self):
        """A bare `}` in the excerpt must never become the search key."""
        content = "\n".join(["}", "}", "}", "int unique_marker = 1;", "}"])
        assert bl._find_excerpt_line(content, "int unique_marker = 1;\n}") == 4


# --------------------------------------------------------------------------- #
# BlWriteSastReport._build_report (sync)
# --------------------------------------------------------------------------- #
class TestBuildReport:
    def test_schema_identity_and_cwe_identifier(self, bl_writer):
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/x.rb",
                "new_line": 12,
                "severity": "high",
                "body": "IDOR on record lookup",
                "code_excerpt": "Record.find(params[:id])",
            }
        ]
        report = _build_report(bl_writer, findings)
        # 15.2.2 is the first schema version defining `scan.partial_scan`.
        assert report["version"] == bl._REPORT_SCHEMA_VERSION == "15.2.2"
        # analyzer + scanner identity
        assert report["scan"]["analyzer"]["id"] == "gitlab_bl_security_analyzer"
        assert report["scan"]["scanner"]["vendor"]["name"] == "GitLab"
        assert report["scan"]["status"] == "success"
        assert "partial_scan" not in report["scan"]
        v = report["vulnerabilities"][0]
        assert v["severity"] == "High"
        assert v["location"] == {"file": "app/x.rb", "start_line": 12}
        ident = v["identifiers"][0]
        assert ident["type"] == "cwe"
        assert ident["name"] == "CWE-639"
        assert ident["url"].endswith("/639.html")
        assert (
            v["name"] == "Authorization bypass through user-controlled key in app/x.rb"
        )
        # id is a stable sha256 hex digest
        assert len(v["id"]) == 64

    def test_no_cwe_fallback_identifier_and_differential(self, bl_writer):
        findings = [{"file": "a.py", "line": 3, "body": "some finding"}]
        report = _build_report(bl_writer, findings, partial=True)
        assert report["scan"]["partial_scan"] == {"mode": "differential"}
        v = report["vulnerabilities"][0]
        # no cwe -> synthetic bl_finding identifier, name without CWE prefix
        assert v["identifiers"][0]["type"] == "bl_finding"
        assert not v["name"].startswith("CWE-")

    def test_reviewed_files_listed_without_partial_scan(self, bl_writer):
        report = bl_writer._build_report(
            _parsed([{"file": "a.py"}]), reviewed_files=["a.py", "b.py"]
        )
        assert report["scan"]["reviewed_files"] == ["a.py", "b.py"]
        assert "partial_scan" not in report["scan"]

    def test_reviewed_files_omitted_when_unknown(self, bl_writer):
        scan = bl_writer._build_report(_parsed([{"file": "a.py"}]))["scan"]
        assert "reviewed_files" not in scan

    def test_the_model_row_names_the_model_and_effort(self, bl_writer):
        # `model` is the bare name; the row adds the effort from `scan_effort`.
        report = bl_writer._build_report(
            _parsed([{"file": "a.py"}]), model="Claude Sonnet 5.5", scan_effort="low"
        )

        assert report["vulnerabilities"][0]["details"] == {
            "Model": {
                "type": "text",
                "name": "Model",
                "value": "Claude Sonnet 5.5 (low scan effort)",
            }
        }

    def test_empty_body_defaults_to_finding_name(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.py"}])
        assert report["vulnerabilities"][0]["name"] == "Business-logic finding in a.py"


# --------------------------------------------------------------------------- #
# BlWriteSastReport._reanchor (async)
# --------------------------------------------------------------------------- #
class TestReanchor:
    @pytest.mark.asyncio
    async def test_relocates_to_excerpt_line(self, bl_writer):
        content = "class Foo\n  def show\n    Record.find(params[:id])\n  end\nend"
        findings = [
            {"file": "a.rb", "new_line": 99, "code_excerpt": "Record.find(params[:id])"}
        ]
        with _patch_execute(return_value=content):
            counts = await _verify_anchors(bl_writer, findings)
        assert counts[bl._ANCHOR_CORRECTED] == 1
        assert findings[0]["new_line"] == 3  # relocated to the real line

    @pytest.mark.asyncio
    async def test_skips_findings_without_excerpt_or_file(self, bl_writer):
        findings = [{"file": "a.rb"}, {"code_excerpt": "x"}]
        with _patch_execute() as execute:
            counts = await _verify_anchors(bl_writer, findings)
        execute.assert_not_awaited()
        assert counts == {
            bl._ANCHOR_VERIFIED: 0,
            bl._ANCHOR_CORRECTED: 0,
            bl._ANCHOR_UNVERIFIED: 2,
        }
        # Nothing to check against => the anchor is a CLAIM, and says so.
        assert [f["anchor_status"] for f in findings] == [bl._ANCHOR_UNVERIFIED] * 2

    @pytest.mark.asyncio
    async def test_an_excluded_file_is_not_read_and_stays_unverified(self):
        """The same exclusion rules ``_repair_path`` applies to a listing apply to the claimed file itself."""
        excluding = BlWriteSastReport(
            metadata={"outbox": object(), "project": {"exclusion_rules": ["secret/**"]}}
        )
        findings = [
            {"file": "secret/a.rb", "new_line": 1, "code_excerpt": "Record.find"}
        ]

        with _patch_execute(return_value="Record.find(params[:id])") as execute:
            counts = await _verify_anchors(excluding, findings)

        assert counts[bl._ANCHOR_UNVERIFIED] == 1
        assert findings[0]["anchor_reason"] == bl._ANCHOR_EXCLUDED
        execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_flow_check_that_raises_leaves_the_finding_without_flow_state(
        self, monkeypatch, bl_writer
    ):
        """The flow check is best-effort: a failure drops its record and never fails the anchor pass."""

        async def _fake(metadata, action):
            return "Record.find(params[:id])"

        def _boom(*_args):
            raise RuntimeError("boom")

        monkeypatch.setattr(bl, "_execute_action", _fake)
        monkeypatch.setattr(bl, "verify_flow", _boom)
        excerpt = "Record.find(params[:id])"
        flow = [{"file": "a.rb", "line": 1, "code_excerpt": excerpt}]
        findings = [
            {
                "file": "a.rb",
                "new_line": 1,
                "code_excerpt": excerpt,
                "flow": flow,
                "flow_steps": [{"status": "verified"}],
            }
        ]

        counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_VERIFIED] == 1
        assert "flow_steps" not in findings[0]
        assert "flow_sink" not in findings[0]

    @pytest.mark.asyncio
    async def test_a_flow_step_on_a_blocked_path_is_not_read_and_stays_unverified(
        self, monkeypatch
    ):
        """A flow step's file goes through the same exclusion rules, denylist and traversal guard as the anchor."""
        reads: list = []

        async def _fake(metadata, action):
            reads.append(action.runReadFile.filepath)
            return "Record.find(params[:id])"

        monkeypatch.setattr(bl, "_execute_action", _fake)
        writer = BlWriteSastReport(
            metadata={"outbox": object(), "project": {"exclusion_rules": ["secret/**"]}}
        )
        blocked = ["secret/b.rb", ".env", "../etc/passwd"]
        excerpt = "Record.find(params[:id])"
        flow = [{"file": p, "line": 1, "code_excerpt": excerpt} for p in blocked]
        findings = [
            {
                "file": "a.rb",
                "new_line": 1,
                "code_excerpt": excerpt,
                "flow": flow,
                "verdict": "KEEP",
                "fix_line": {"file": ".env", "line": 1, "code_excerpt": excerpt},
            }
        ]

        await _verify_anchors(writer, findings)

        assert reads == ["a.rb"]
        assert [s["status"] for s in findings[0]["flow_steps"]] == ["unverified"] * 3
        assert "flow_sink" not in findings[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path", [".env", ".ssh/id_rsa", "../etc/passwd", "app/../../x.rb"]
    )
    async def test_a_denylisted_or_traversal_path_is_not_read(self, bl_writer, path):
        """Model-written paths go through the always-on denylist and traversal guard, as ReadFile does."""
        findings = [{"file": path, "new_line": 1, "code_excerpt": "SECRET"}]

        with _patch_execute(return_value="SECRET=1") as execute:
            counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_UNVERIFIED] == 1
        assert findings[0]["anchor_reason"] == bl._ANCHOR_EXCLUDED
        execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_repaired_path_on_the_denylist_is_not_read(self, bl_writer):
        """A path repair that lands on a denylisted file does not read it."""

        def _fake(metadata, action):
            return ".ssh/id_rsa\n" if action.HasField("findFiles") else ""

        findings = [{"file": "id_rsa", "new_line": 1, "code_excerpt": "KEY"}]

        with _patch_execute(side_effect=_fake) as execute:
            await _verify_anchors(bl_writer, findings)

        assert [r.filepath for r in _sent(execute, "runReadFile")] == ["id_rsa"]
        assert findings[0]["file"] == "id_rsa"
        assert findings[0]["anchor_reason"] == bl._ANCHOR_UNREADABLE

    @pytest.mark.asyncio
    async def test_a_list_valued_file_is_unverified_not_raised(self, bl_writer):
        """A non-string ``file`` is read as text, so the pass records it unreadable instead of raising."""
        findings = [{"file": ["a.rb"], "new_line": 1, "code_excerpt": "Record.find"}]

        with _patch_execute(return_value=""):
            await _verify_anchors(bl_writer, findings)

        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED
        assert findings[0]["anchor_reason"] == bl._ANCHOR_UNREADABLE

    @pytest.mark.asyncio
    async def test_read_failure_leaves_finding_and_caches_none(self, bl_writer):
        findings = [
            {"file": "a.rb", "new_line": 5, "code_excerpt": "x"},
            {
                "file": "a.rb",
                "new_line": 6,
                "code_excerpt": "x",
            },  # second: cache hit -> None
        ]
        with _patch_execute(side_effect=RuntimeError("read blew up")):
            counts = await _verify_anchors(bl_writer, findings)
        assert counts[bl._ANCHOR_UNVERIFIED] == 2
        # The line is KEPT (a correct finding is never discarded over a bad
        # coordinate), but it is marked as unchecked.
        assert findings[0]["new_line"] == 5
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED

    @pytest.mark.asyncio
    async def test_loop_level_exception_is_swallowed(self, bl_writer):
        # the per-finding try/except must swallow this and keep going
        findings = [{"file": "a.py", "code_excerpt": "x = 1"}]
        with (
            patch.object(
                bl,
                "validate_duo_context_exclusions",
                side_effect=RuntimeError("boom in the path check"),
            ),
            _patch_execute(return_value="irrelevant"),
        ):
            counts = await _verify_anchors(bl_writer, findings)
        assert counts[bl._ANCHOR_VERIFIED] == 0
        # A finding whose verification BLEW UP is unverified, not fine.
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED


# --------------------------------------------------------------------------- #
# BlWriteSastReport._execute (async end-to-end write path)
# --------------------------------------------------------------------------- #
class TestWriteExecute:
    @pytest.mark.asyncio
    async def test_writes_report_and_publishes(self, bl_writer):
        content = "line1\nRecord.find(params[:id])\nline3"

        def _fake(metadata, action):
            return content if action.HasField("runReadFile") else "ok"

        findings = json.dumps(
            [
                {
                    "cwe": "CWE-639",
                    "file": "a.rb",
                    "new_line": 1,
                    "severity": "critical",
                    "body": "IDOR",
                    "code_excerpt": "Record.find(params[:id])",
                }
            ]
        )
        with _patch_execute(side_effect=_fake) as execute:
            out = await bl_writer._execute(findings)
        assert "Wrote 1 vulnerabilities" in out
        # One file write straight to the pinned path; no command is executed.
        (write,) = _sent(execute, "runWriteFile")
        assert write.filepath == "gl-sast-report.json"
        file_actions = _sent(execute, "runReadFile") + [write]
        assert execute.await_count == len(file_actions)
        report = json.loads(write.contents)
        assert report["vulnerabilities"][0]["severity"] == "Critical"
        # reanchor relocated to line 2
        assert report["vulnerabilities"][0]["location"]["start_line"] == 2

    @pytest.mark.asyncio
    async def test_an_executor_write_error_is_not_reported_as_success(self, bl_writer):
        failure = ToolException("Action error: unable to create file")
        with (
            _patch_execute(side_effect=failure),
            pytest.raises(ToolException, match="unable to create file"),
        ):
            await bl_writer._execute([{"file": "a.rb", "body": "x"}])

    @pytest.mark.asyncio
    async def test_an_error_only_in_the_response_text_is_not_success(self, bl_writer):
        # An executor that puts the failure in the response text, not the
        # error field, must not produce "Wrote N".
        legacy = "Error running tool: file is gitignored: gl-sast-report.json"
        with (
            _patch_execute(return_value=legacy),
            pytest.raises(ToolException, match="gl-sast-report.json failed"),
        ):
            await bl_writer._execute([{"file": "a.rb", "body": "x"}])

    @pytest.mark.asyncio
    async def test_success_event_extra_is_empty_before_any_write(self, bl_writer):
        assert bl_writer.success_event_extra == {}

    @pytest.mark.asyncio
    async def test_success_event_extra_counts_the_written_findings(self, bl_writer):
        findings = json.dumps(
            [
                {
                    "cwe": "CWE-862",
                    "file": "container.go",
                    "new_line": 10,
                    "body": "missing authz on commit",
                    "code_excerpt": "upload.Commit()",
                },
                {
                    "cwe": "CWE-863",
                    "file": "container.go",
                    "new_line": 4,
                    "body": "uuid is not owner-checked",
                    "code_excerpt": 'upload := uploader.Get(ctx.Params["uuid"])',
                },
                {
                    "cwe": "CWE-284",
                    "file": "container.go",
                    "new_line": 7,
                    "body": "wrong role checked",
                    "code_excerpt": "if !ctx.User.IsAdmin() { return }",
                },
                {
                    "cwe": "CWE-285",
                    "file": "container.go",
                    "new_line": 4,
                    "body": "upload creation is not authorized",
                    "code_excerpt": "uploader.Create(ctx)",
                },
            ]
        )

        with _patch_execute(
            side_effect=lambda _m, action: (
                _TWO_FUNCS if action.HasField("runReadFile") else "ok"
            )
        ) as execute:
            await bl_writer._execute(findings)

        (write,) = _sent(execute, "runWriteFile")
        written = len(json.loads(write.contents)["vulnerabilities"])
        extra = bl_writer.success_event_extra
        assert set(extra) == {
            "findings_written",
            "findings_before_collapse",
            "anchors_verified",
            "anchors_corrected",
            "anchors_unverified",
        }
        assert all(type(v) is int for v in extra.values())
        assert extra["findings_written"] == written == 4
        assert extra["findings_before_collapse"] >= extra["findings_written"]
        assert extra["anchors_verified"] == 2
        assert extra["anchors_corrected"] == 1
        assert extra["anchors_unverified"] == 1

    @pytest.mark.asyncio
    async def test_success_event_extra_is_a_copy(self, bl_writer):
        with _patch_execute(return_value="ok"):
            await bl_writer._execute([])

        bl_writer.success_event_extra["findings_written"] = 99

        assert bl_writer.success_event_extra["findings_written"] == 0

    @pytest.mark.asyncio
    async def test_success_event_extra_counts_zero_without_findings(self, bl_writer):
        with _patch_execute(return_value="ok"):
            await bl_writer._execute([])

        assert bl_writer.success_event_extra == {
            "findings_written": 0,
            "findings_before_collapse": 0,
            "anchors_verified": 0,
            "anchors_corrected": 0,
            "anchors_unverified": 0,
        }

    @pytest.mark.asyncio
    async def test_success_event_extra_counts_the_collapsed_findings(self, bl_writer):
        # Two claims on one site: reported 2, written 1.
        content = "line1\nRecord.find(params[:id])\nline3"
        finding = {"cwe": "CWE-639", "file": "a.rb", "body": "IDOR"}
        excerpt = "Record.find(params[:id])"
        findings = [
            {**finding, "new_line": 1, "code_excerpt": excerpt},
            {**finding, "new_line": 40, "code_excerpt": excerpt},
        ]

        with _patch_execute(
            side_effect=lambda _m, action: (
                content if action.HasField("runReadFile") else "ok"
            )
        ):
            await bl_writer._execute(findings)

        extra = bl_writer.success_event_extra
        assert extra["findings_before_collapse"] == 2
        assert extra["findings_written"] == 1

    @pytest.mark.asyncio
    async def test_success_event_extra_anchors_are_unverified_when_the_pass_fails(
        self, bl_writer
    ):
        findings = [{"cwe": "CWE-639", "file": "a.rb", "new_line": 1, "body": "IDOR"}]

        with (
            _patch_execute(return_value="ok"),
            patch.object(bl, "_AnchorVerifier", side_effect=RuntimeError("boom")),
        ):
            await bl_writer._execute(findings)

        extra = bl_writer.success_event_extra
        assert extra["findings_written"] == 1
        assert extra["anchors_verified"] == 0
        assert extra["anchors_corrected"] == 0
        assert extra["anchors_unverified"] == 1

    @pytest.mark.asyncio
    async def test_a_failed_write_leaves_no_success_event_extra(self, bl_writer):
        with (
            _patch_execute(return_value="Error: file is gitignored"),
            pytest.raises(ToolException),
        ):
            await bl_writer._execute([{"file": "a.rb", "body": "x"}])

        assert bl_writer.success_event_extra == {}

    @pytest.mark.asyncio
    async def test_a_failed_write_clears_the_previous_calls_extra(self, bl_writer):
        with _patch_execute(return_value="ok"):
            await bl_writer._execute([{"file": "a.rb", "body": "x"}])
        assert bl_writer.success_event_extra["findings_written"] == 1

        with (
            _patch_execute(return_value="Error: file is gitignored"),
            pytest.raises(ToolException),
        ):
            await bl_writer._execute([{"file": "a.rb", "body": "x"}])

        assert bl_writer.success_event_extra == {}

    @pytest.mark.asyncio
    async def test_re_reports_converging_on_one_line_collapse_in_the_report(
        self, bl_dedup, bl_writer
    ):
        # Dedup keyed on the claimed lines (1 and 40: different buckets), so
        # both survive it. Anchor correction moves both to line 2, and only
        # the second pass in _execute can then see them as one.
        content = "line1\nRecord.find(params[:id])\nline3"

        def _fake(metadata, action):
            return content if action.HasField("runReadFile") else "ok"

        finding = {"cwe": "CWE-639", "file": "a.rb", "body": "IDOR"}
        excerpt = "Record.find(params[:id])"
        findings = [
            {**finding, "new_line": 1, "code_excerpt": excerpt},
            {**finding, "new_line": 40, "code_excerpt": excerpt},
        ]
        assert len(await bl_dedup._execute([findings])) == 2

        with _patch_execute(side_effect=_fake) as execute:
            out = await bl_writer._execute(findings)

        assert "Wrote 1 vulnerabilities" in out
        (write,) = _sent(execute, "runWriteFile")
        vulns = json.loads(write.contents)["vulnerabilities"]
        assert [v["location"]["start_line"] for v in vulns] == [2]

    @pytest.mark.asyncio
    async def test_reanchor_exception_does_not_abort_write(self, bl_writer):
        with (
            _patch_execute(return_value="ok") as execute,
            patch.object(
                BlWriteSastReport,
                "_verify_anchors",
                new_callable=AsyncMock,
                side_effect=RuntimeError("reanchor exploded"),
            ) as verify,
        ):
            out = await bl_writer._execute([{"file": "a.rb", "body": "x", "line": 5}])
        verify.assert_awaited_once()
        assert "Wrote 1 vulnerabilities" in out
        # report still written despite reanchor failure
        assert len(_sent(execute, "runWriteFile")) == 1

    @pytest.fixture
    def written_scan(self, bl_writer):
        """Run `_execute` against a mocked executor; return the written `scan`."""
        with patch.object(
            bl, "_execute_action", new_callable=AsyncMock, return_value="ok"
        ) as execute:

            async def run(**kwargs):
                await bl_writer._execute([{"file": "a.py"}], **kwargs)
                writes = [
                    call.args[1].runWriteFile.contents
                    for call in execute.call_args_list
                    if call.args[1].HasField("runWriteFile")
                ]
                return json.loads(writes[-1])["scan"]

            yield run

    @pytest.mark.asyncio
    async def test_reviewed_files_derived_from_units(self, written_scan):
        scan = await written_scan(
            reviewed_units=[{"files": ["b.py", "a.py"]}, {"files": ["a.py", "c.py"]}],
            review_coverage={"reviewed_indexes": [0, 1]},
        )
        assert scan["reviewed_files"] == ["a.py", "b.py", "c.py"]
        assert "partial_scan" not in scan

    @pytest.mark.asyncio
    async def test_reviewed_files_omitted_without_units(self, written_scan):
        scan = await written_scan()
        assert "reviewed_files" not in scan

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "read,expected",
        [
            ([0, 1, 2], ["a.py", "b.py", "c.py", "d.py"]),  # all succeeded
            ([0, 2], ["a.py", "b.py", "c.py"]),  # unit 1 failed or garbled
            ([2], ["a.py", "c.py"]),  # shared a.py stays via unit 2
            ([], []),  # every unit failed: known-empty, listed as []
        ],
    )
    async def test_reviewed_files_skip_failed_and_unreadable_units(
        self, written_scan, read, expected
    ):
        scan = await written_scan(
            reviewed_units=[
                {"files": ["a.py", "b.py"]},
                {"files": ["d.py"]},
                {"files": ["a.py", "c.py"]},
            ],
            review_coverage={"reviewed_indexes": read},
        )
        assert scan["reviewed_files"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "coverage",
        [None, {}, {"reviewed": 3}],  # no reviewed_indexes: unknown, not all-reviewed
    )
    async def test_reviewed_files_omitted_without_indexes(self, written_scan, coverage):
        scan = await written_scan(
            reviewed_units=[{"files": ["a.py"]}], review_coverage=coverage
        )
        assert "reviewed_files" not in scan

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "coverage", [None, {"reviewed_indexes": []}]
    )  # zero units dispatched: known-empty whatever the coverage says
    async def test_reviewed_files_empty_units_listed_as_empty(
        self, written_scan, coverage
    ):
        scan = await written_scan(reviewed_units=[], review_coverage=coverage)
        assert scan["reviewed_files"] == []

    @pytest.mark.asyncio
    async def test_reviewed_files_omitted_when_units_none(self, written_scan):
        scan = await written_scan(
            reviewed_units=None, review_coverage={"reviewed_indexes": [0]}
        )
        assert "reviewed_files" not in scan

    @pytest.mark.asyncio
    async def test_reviewed_files_paths_normalized(self, written_scan):
        scan = await written_scan(
            reviewed_units=[{"files": ["./a.py", "/b.py", "a.py", "d/./c.py"]}],
            review_coverage={"reviewed_indexes": [0]},
        )
        assert scan["reviewed_files"] == ["a.py", "b.py", "d/./c.py"]


class TestAFailedUpstreamStepFailsTheStep:
    """A failed flow step publishes ``None``, and the next step still runs.

    These go through ``ainvoke``, the path the flow's step takes, so a
    ``handle_tool_error`` that turned the raise into returned text would fail
    them.
    """

    @pytest.fixture(name="execute")
    def execute_fixture(self):
        with _patch_execute(return_value="ok") as execute:
            yield execute

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "findings",
        [None, "Error: x", "null", "42", '[{"cwe": "CWE-284"}] -- then it failed'],
    )
    async def test_the_report_refuses_and_writes_nothing(
        self, bl_writer, execute, findings
    ):
        with pytest.raises(ToolException, match="earlier step most likely failed"):
            await bl_writer.ainvoke({"findings": findings})
        assert _sent(execute, "runWriteFile") == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("findings", [{}, '{"error":"boom"}'])
    async def test_the_report_refuses_a_dict(self, bl_writer, execute, findings):
        with pytest.raises(ToolException, match="earlier step most likely failed"):
            await bl_writer.ainvoke({"findings": findings})
        assert _sent(execute, "runWriteFile") == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("findings", [[], "[]"])
    async def test_an_empty_list_still_writes_a_zero_finding_report(
        self, bl_writer, execute, findings
    ):
        out = await bl_writer.ainvoke({"findings": findings})
        assert "Wrote 0 vulnerabilities" in out
        written = json.loads(_sent(execute, "runWriteFile")[0].contents)
        assert written["vulnerabilities"] == []
        assert written["scan"]["status"] == "success"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text", ["Error: tool failed on item [0]", 'Error: {"detail": "timeout"}']
    )
    async def test_a_bracket_inside_an_error_string_is_not_parsed(
        self, bl_dedup, bl_writer, execute, text
    ):
        with pytest.raises(ToolException, match="is not a findings list"):
            await bl_dedup.ainvoke({"batches": text})
        with pytest.raises(ToolException, match="is not a findings list"):
            await bl_writer.ainvoke({"findings": text})
        assert _sent(execute, "runWriteFile") == []

    @pytest.mark.asyncio
    async def test_a_failed_write_raises_through_ainvoke(self, bl_writer):
        def _fail(metadata, action):
            if action.HasField("runWriteFile"):
                raise ToolException("Action error: unable to create file")
            return "ok"

        with (
            _patch_execute(side_effect=_fail),
            pytest.raises(ToolException, match="unable to create file"),
        ):
            await bl_writer.ainvoke({"findings": []})


def _site(idx, line, cwe="CWE-639", excerpt=None, body=None):
    """One vulnerable site in the shared fixture file."""
    return {
        "cwe": cwe,
        "file": "svc/handlers.py",
        "new_line": line,
        "code_excerpt": (
            excerpt if excerpt is not None else f"return Widget{idx}.objects.all()"
        ),
        "body": body if body is not None else f"handler_{idx} misses its owner check",
    }


class TestVulnerabilityIdDistinctness:
    def _ids(self, writer, findings):
        report = _build_report(writer, findings)
        return [v["id"] for v in report["vulnerabilities"]]

    def test_sites_sharing_a_statement_get_distinct_ids(self, bl_writer):
        # Same CWE, same file, identical excerpt -> the fingerprint alone would
        # give all three ONE id and the ingesting side would see a single vuln.
        shared = "return self.queryset"
        ids = self._ids(
            bl_writer, [_site(i, 100 + i * 50, excerpt=shared) for i in range(3)]
        )
        assert len(set(ids)) == 3

    def test_excerptless_sites_sharing_a_body_get_distinct_ids(self, bl_writer):
        # No excerpt -> fingerprint falls back to the body prefix, which N
        # sibling-pass findings about one missing control also share.
        ids = self._ids(
            bl_writer,
            [
                {
                    "cwe": "CWE-862",
                    "file": "svc/handlers.py",
                    "new_line": ln,
                    "body": "no role check on this action",
                }
                for ln in (10, 90, 300)
            ],
        )
        assert len(set(ids)) == 3

    def test_unique_finding_id_stays_line_independent(self, bl_writer):
        # The anti-churn property: a lone finding's id must not move when the
        # (frequently wrong) line number does.
        first = self._ids(bl_writer, [_site(0, 100)])
        moved = self._ids(bl_writer, [_site(0, 512)])
        assert first == moved

    def test_same_site_reported_twice_keeps_one_id(self, bl_writer):
        # Identical statement AND identical line -> genuinely one vuln.
        ids = self._ids(bl_writer, [_site(0, 100), _site(0, 100)])
        assert len(set(ids)) == 1

    def test_a_relabelled_finding_keeps_its_id(self, bl_writer):
        # The customer-visible property the CWE-free key exists for: the same site,
        # quoted identically, re-labelled between runs must keep ONE id; with the
        # CWE in the key it would read downstream as one vuln resolved plus a new
        # one found.
        run1 = self._ids(bl_writer, [_site(0, 100, cwe="CWE-639")])
        run2 = self._ids(bl_writer, [_site(0, 100, cwe="CWE-862")])
        assert run1 == run2

    def test_distinct_sites_are_told_apart_even_when_relabelled(self, bl_writer):
        # The guard the CWE-free id makes load-bearing. Two genuinely different
        # sites quoting the same statement collide on (file, fingerprint), so only
        # the line can tell them apart. If _shared_fingerprints still keyed on the
        # CWE, their differing CWEs would split them into two singleton keys ->
        # NEITHER flagged as shared, NEITHER given a line, and both hashing to the
        # identical id.
        shared = "return self.queryset"
        ids = self._ids(
            bl_writer,
            [
                _site(0, 100, cwe="CWE-639", excerpt=shared),
                _site(1, 400, cwe="CWE-862", excerpt=shared),
            ],
        )
        assert len(set(ids)) == 2

    def test_cwe_is_still_reported_though_it_is_not_identity(self, bl_writer):
        # Out of the id is not out of the report: the CWE stays in `identifiers`,
        # which is what the Vulnerability Report displays and filters on.
        report = _build_report(bl_writer, [_site(0, 100, cwe="CWE-862")])
        ident = report["vulnerabilities"][0]["identifiers"][0]
        assert ident["type"] == "cwe"
        assert ident["name"] == "CWE-862"
        assert ident["value"] == "862"
        assert ident["url"].endswith("/862.html")


def _finding(**over):
    base = {
        "cwe": "CWE-862",
        "file": "svc/hooks.py",
        "new_line": 42,
        "severity": "high",
        "code_excerpt": "func Handle(w, r) {",
        "body": "webhook secret returned to a non-admin caller",
    }
    base.update(over)
    return base


class TestTriageVerdictAudit:
    """Every adjudication decision must be recorded, and a DROP must still drop.

    The adjudicator returns the finding annotated with verdict/clause/evidence for BOTH verdicts; this tool logs every
    decision and removes only the DROPs.
    """

    @pytest.mark.asyncio
    async def test_audit_fields_do_not_change_dedup_or_the_report(
        self, bl_dedup, bl_writer
    ):
        # Two reports of the SAME site that the adjudicator annotated
        # differently must still collapse to one: the audit fields are not part
        # of the dedup key, so instrumentation cannot inflate the finding count.
        with patch.object(dedup_mod, "_log"):
            out = await bl_dedup._execute(
                [
                    [
                        _finding(verdict="KEEP", clause="KEEP-cross-principal"),
                        _finding(verdict="KEEP", clause="KEEP-incorrect-guard"),
                    ]
                ]
            )
        assert len(out) == 1
        # Verified, so the quote is reported.
        out[0]["anchor_status"] = bl._ANCHOR_VERIFIED
        source = "\n" * 41 + "func Handle(w, r) {\n"
        report = _build_report(bl_writer, out, sources={"svc/hooks.py": source})
        vuln = report["vulnerabilities"][0]
        # The vulnerability object must not grow audit fields: it carries only
        # the fixed set below. `details` holds only the writer's own rows, the model
        # and the code flow, and is absent here because no model was set; the anchor
        # state and the triage clause + verdict
        # are pipeline internals, they go to the log, and the RAW model-authored keys (`verdict` / `clause` /
        # `evidence` / `triage_evidence`) are never emitted at all.
        assert set(vuln) == {
            "id",
            "name",
            "description",
            "severity",
            "location",
            "identifiers",
            "raw_source_code_extract",
            "solution",
            "tracking",
        }
        assert "details" not in vuln
        assert not {"verdict", "clause", "evidence", "triage_evidence"} & set(vuln)


# --------------------------------------------------------------------------- #
# SCAN COVERAGE DISCLOSURE — the report says what the scan actually opened
# --------------------------------------------------------------------------- #
# Caps truncate a run (discovery dispatches only some review units, triage only
# some candidates). The report must say so, or a partial scan is
# indistinguishable from a complete one to whoever reads it.
# Each stage's coverage record as `bl_collect_and_flatten` publishes it, and the
# sentences the report words from it.
_REVIEW_COVERAGE = {
    "emitted": 1339,
    "dispatched": 150,
    "completed": 150,
    "errored": 0,
    "unread": 0,
    "unit_noun": "review units",
}
_REVIEW_SUMMARY = "Reviewed 150 of 150 review units."
_REVIEW_TRUNCATION = (
    "The scan limit was reached: 150 of 1339 review units were sent for review; "
    "1189 were never reviewed."
)

_TRIAGE_COVERAGE = {
    "emitted": 432,
    "dispatched": 150,
    "completed": 150,
    "errored": 0,
    "unread": 0,
    "unit_noun": "findings",
}
_TRIAGE_SUMMARY = "Reviewed 150 of 150 findings."
_TRIAGE_TRUNCATION = (
    "The scan limit was reached: 150 of 432 findings were sent for review; "
    "282 were never reviewed."
)

# A file-group stage that hit the cap. The review pass and the sibling pass both
# use this noun, so a cap on each is one scan-limit fact.
_FILE_GROUP_CAP = {
    "emitted": 500,
    "dispatched": 62,
    "completed": 62,
    "errored": 0,
    "unread": 0,
    "unit_noun": "file groups",
}
_FILE_GROUP_CAP_SENTENCE = (
    "The scan limit was reached: 62 of 500 file groups were sent for review; "
    "438 were never reviewed."
)
_FILE_GROUP_TRUNCATION = (
    f"{_FILE_GROUP_CAP_SENTENCE} BL_SCAN_EFFORT (low, standard, high) sets how many "
    "file groups a scan reviews. Set BL_SCAN_EFFORT higher to review more. "
    "Coverage per effort level is described in the docs: "
    "https://docs.gitlab.com/user/application_security/"
    "business_logic_scanning/#configure-a-scan"
)

_COMPLETE_COVERAGE = {
    "emitted": 4,
    "dispatched": 4,
    "completed": 4,
    "errored": 0,
    "unread": 0,
    "unit_noun": "review units",
}
_COMPLETE_SUMMARY = "Reviewed 4 of 4 review units."

# The schema's own vocabulary for scan.messages[].level, quoted so a widened
# enum here has to be a deliberate edit rather than a typo that ships.
_SCHEMA_LEVELS = {"info", "warn", "fatal"}


# --------------------------------------------------------------------------- #
# The triage clause travels WITH the surviving finding, in the log
#
# "Did this KEEP arm ever fire?" must be answerable with a grep over the logs.
# It is pipeline state, so it stays out of the customer-facing report.
# --------------------------------------------------------------------------- #
class TestTriageClauseReachesTheLog:
    def test_the_clause_and_verdict_are_logged_and_not_reported(self, bl_writer):
        findings = [_finding(verdict="KEEP", clause="KEEP-incorrect-guard")]
        report = _build_report(bl_writer, findings)
        (audit,) = _audit(bl_writer, findings)

        # THE assertion: the arm that let this finding survive is in the log
        # line, keyed by the vulnerability id...
        assert audit["vulnerability_id"] == report["vulnerabilities"][0]["id"]
        assert audit[bl._TRIAGE_CLAUSE_DETAIL_KEY] == "KEEP-incorrect-guard"
        assert audit[bl._TRIAGE_VERDICT_DETAIL_KEY] == "KEEP"
        assert bl._ANCHOR_DETAIL_KEY in audit
        # ...and not in the report a customer reads.
        assert "details" not in report["vulnerabilities"][0]
        assert "KEEP-incorrect-guard" not in json.dumps(report)

    @pytest.mark.asyncio
    async def test_the_clause_survives_the_real_triage_path_end_to_end(
        self, bl_writer, bl_dedup
    ):
        # Not a hand-built dict: the same list the adjudicator returns, through
        # the audit + dedup layer that removes the DROPs, into the report. This
        # is what proves the field is actually available where the report is
        # assembled rather than only in the log.
        out = await bl_dedup._execute(
            [
                [
                    _finding(
                        file="keep.py",
                        verdict="KEEP",
                        clause="KEEP-stale-authorization-state",
                    ),
                    _finding(file="drop.py", verdict="DROP", clause="DROP-2"),
                ]
            ]
        )
        report = _build_report(bl_writer, out)

        assert [v["location"]["file"] for v in report["vulnerabilities"]] == ["keep.py"]
        (audit,) = _audit(bl_writer, out)
        assert audit[bl._TRIAGE_CLAUSE_DETAIL_KEY] == "KEEP-stale-authorization-state"

    def test_an_unadjudicated_finding_says_so_rather_than_going_silent(self, bl_writer):
        # A finding that never went through triage carries no annotation. The
        # key is still emitted: absence would read as "adjudicated and fine".
        (audit,) = _audit(bl_writer, [_finding()])

        assert bl._TRIAGE_VERDICT_DETAIL_KEY not in audit
        assert "no triage annotation" in audit[bl._TRIAGE_CLAUSE_DETAIL_KEY]

    def test_a_verdict_with_no_clause_is_not_dressed_up_as_one(self, bl_writer):
        # Three distinct states, three distinct strings: annotated, never
        # annotated, and annotated-without-a-reason. Collapsing the third into
        # either of the others invents a criterion the adjudicator never named.
        (audit,) = _audit(bl_writer, [_finding(verdict="KEEP")])

        assert audit[bl._TRIAGE_VERDICT_DETAIL_KEY] == "KEEP"
        assert "named no clause" in audit[bl._TRIAGE_CLAUSE_DETAIL_KEY]

    def test_the_clause_is_bounded(self, bl_writer):
        # The clause is LLM output. A 500-finding run must not be able to grow
        # the log without bound through it.
        (audit,) = _audit(bl_writer, [_finding(verdict="KEEP", clause="K" * 500)])

        assert len(audit[bl._TRIAGE_CLAUSE_DETAIL_KEY]) == TRIAGE_CLAUSE_MAX


def _messages(report: dict) -> list[dict]:
    """The COVERAGE messages only.

    ``scan.messages`` also carries the anchor-verification disclosure (see
    ``TestAnchorVerificationIsDisclosedInTheReport``); the coverage tests below
    are about coverage, so that one is filtered out here rather than woven into
    nine exact-list assertions that are not about it. It is not hidden: it has
    its own tests, and ``test_every_message_is_shaped_the_way_the_schema_defines``
    reads the unfiltered array.
    """
    return [
        m
        for m in report["scan"]["messages"]
        if not m["value"].startswith(bl._ANCHOR_MESSAGE_PREFIX)
    ]


def _anchor_message(report: dict) -> dict:
    """The single anchor-verification entry in ``scan.messages``."""
    found = [
        m
        for m in report["scan"]["messages"]
        if m["value"].startswith(bl._ANCHOR_MESSAGE_PREFIX)
    ]
    assert len(found) == 1, f"expected exactly one anchor message, got {found}"
    return found[0]


class TestScanCoverageIsDisclosedInTheReport:
    """The report must not read as complete when it is not.

    Where it goes is decided by the SAST report schema this tool declares:
    ``scan.messages`` is an array of ``{level, value}`` with ``level``
    in info/warn/fatal, described by the schema as "Communication intended for
    the initiator of a scan." That is the one field in the format built to
    carry this, which is why nothing new is invented alongside it.
    """

    def test_every_message_is_shaped_the_way_the_schema_defines(self, bl_writer):
        report = _build_report(
            bl_writer,
            [{"file": "a.py"}],
            [_REVIEW_COVERAGE, _COMPLETE_COVERAGE, _TRIAGE_COVERAGE],
        )
        # Deliberately the UNFILTERED array: every entry the tool emits must be
        # schema-shaped, the anchor-verification one included.
        messages = report["scan"]["messages"]

        assert messages, "the report disclosed no coverage at all"
        for message in messages:
            assert set(message) == {"level", "value"}
            assert message["level"] in _SCHEMA_LEVELS
            # minLength: 1 in the schema.
            assert isinstance(message["value"], str) and message["value"]

    def test_a_capped_stage_states_the_summary_and_the_truncation(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.py"}], [_REVIEW_COVERAGE])
        levels = [(m["level"], m["value"]) for m in _messages(report)]

        # What was covered is INFO; a cap that actually bound is a WARNing,
        # because it means findings were discarded, not merely counted.
        assert levels == [
            ("info", _REVIEW_SUMMARY),
            ("warn", _REVIEW_TRUNCATION),
        ]

    def test_a_complete_stage_gets_no_truncation_warning(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.py"}], [_COMPLETE_COVERAGE])

        assert _messages(report) == [{"level": "info", "value": _COMPLETE_SUMMARY}]

    def test_findings_truncated_by_triage_are_disclosed_too(self, bl_writer):
        # The SECOND cap. Discovery coverage alone would still let a report of
        # 150 adjudicated findings out of 432 candidates read as the whole set.
        report = _build_report(bl_writer, [{"file": "a.py"}], [_TRIAGE_COVERAGE])
        warnings = [m["value"] for m in _messages(report) if m["level"] == "warn"]

        assert warnings == [_TRIAGE_TRUNCATION]

    @pytest.mark.asyncio
    async def test_the_scan_effort_is_named_in_the_warning(
        self, bl_writer, monkeypatch
    ):
        # The flow wires the scan's effort level into the writer; the warning
        # names it, so a reader can tell which level capped the run.
        captured = {}

        async def fake_action(metadata, action):
            captured["report"] = json.loads(action.runWriteFile.contents)
            return "ok"

        monkeypatch.setattr(bl, "_execute_action", fake_action)
        await bl_writer._execute(
            [{"file": "a.py"}],
            review_coverage=_FILE_GROUP_CAP,
            scan_effort="low",
        )
        warnings = [
            m["value"]
            for m in captured["report"]["scan"]["messages"]
            if m["level"] == "warn" and "file groups" in m["value"]
        ]
        (warning,) = warnings

        assert warning.startswith(_FILE_GROUP_CAP_SENTENCE)
        assert "This scan ran at the low effort level." in warning
        assert "Set BL_SCAN_EFFORT to standard or high to review more." in warning

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scan_effort", "advice"),
        [
            ("standard", "Set BL_SCAN_EFFORT to high to review more."),
            (" High ", "This scan ran at the high effort level."),
        ],
        ids=["standard-points-at-high", "case-and-space-read-as-the-level"],
    )
    async def test_each_level_gets_the_advice_for_raising_it(
        self, bl_writer, monkeypatch, scan_effort, advice
    ):
        # Each level names the next one up, and a level typed with stray case or
        # spaces is read as the level it is.
        captured = {}

        async def fake_action(metadata, action):
            captured["report"] = json.loads(action.runWriteFile.contents)
            return "ok"

        monkeypatch.setattr(bl, "_execute_action", fake_action)
        await bl_writer._execute(
            [{"file": "a.py"}],
            review_coverage=dict(_FILE_GROUP_CAP),
            scan_effort=scan_effort,
        )
        (warning,) = [
            m["value"]
            for m in captured["report"]["scan"]["messages"]
            if m["level"] == "warn" and "file groups" in m["value"]
        ]

        assert warning.startswith(_FILE_GROUP_CAP_SENTENCE)
        assert advice in warning

    @pytest.mark.asyncio
    async def test_a_scan_at_the_top_level_is_not_told_to_raise_it(
        self, bl_writer, monkeypatch
    ):
        # High is the top level, so the advice changes rather than pointing at a level above it.
        captured = {}

        async def fake_action(metadata, action):
            captured["report"] = json.loads(action.runWriteFile.contents)
            return "ok"

        monkeypatch.setattr(bl, "_execute_action", fake_action)
        await bl_writer._execute(
            [{"file": "a.py"}],
            review_coverage=dict(_FILE_GROUP_CAP),
            scan_effort="high",
        )
        (warning,) = [
            m["value"]
            for m in captured["report"]["scan"]["messages"]
            if m["level"] == "warn" and "file groups" in m["value"]
        ]

        assert "This scan ran at the high effort level." in warning
        assert "Set BL_SCAN_EFFORT" not in warning

    def test_a_level_that_is_not_one_is_not_reported_as_the_level_that_ran(self):
        # A level outside the three the table has is echoed with what happened, rather than
        # claimed as the level the scan ran at.
        warning = bl._truncation_sentence("file groups", 500, 62, "turbo")

        assert warning.startswith(_FILE_GROUP_CAP_SENTENCE)
        assert 'BL_SCAN_EFFORT was set to "turbo", which is not a level' in warning

    def test_the_two_file_group_passes_emit_one_scan_limit_warning(self, bl_writer):
        # The review pass and the sibling pass cap the same discovered file
        # groups, so their identical warning is one fact, reported once.
        report = _build_report(
            bl_writer, [{"file": "a.py"}], [_FILE_GROUP_CAP, dict(_FILE_GROUP_CAP)]
        )
        warnings = [m["value"] for m in _messages(report) if m["level"] == "warn"]

        assert warnings == [_FILE_GROUP_TRUNCATION]

    def test_a_findings_cap_is_not_folded_into_the_file_group_warning(self, bl_writer):
        # A triage cap over findings is a different fact and still gets its own.
        report = _build_report(
            bl_writer, [{"file": "a.py"}], [_FILE_GROUP_CAP, _TRIAGE_COVERAGE]
        )
        warnings = [m["value"] for m in _messages(report) if m["level"] == "warn"]

        assert warnings == [_FILE_GROUP_TRUNCATION, _TRIAGE_TRUNCATION]

    def test_a_run_that_reports_no_coverage_says_so(self, bl_writer):
        # THE failure mode this exists to close: silence is what made a partial
        # scan look complete, so an absent record must be stated, not skipped.
        report = _build_report(bl_writer, [{"file": "a.py"}], [None, None])
        (message,) = _messages(report)

        assert message["level"] == "warn"
        assert "not reported" in message["value"]
        assert "must not be read as covering the whole repository" in message["value"]

    def test_a_stage_record_that_arrives_as_json_text_still_counts(self, bl_writer):
        # Context values reach a tool as whatever the graph put there; a record
        # that survived a JSON round-trip must not silently disappear.
        report = _build_report(
            bl_writer, [{"file": "a.py"}], [json.dumps(_COMPLETE_COVERAGE)]
        )

        assert _messages(report) == [{"level": "info", "value": _COMPLETE_SUMMARY}]

    def test_unreadable_stage_records_are_ignored_not_fatal(self, bl_writer):
        # A malformed record must never break report generation -- it just
        # leaves that stage undisclosed, and with NO stage readable the report
        # falls back to saying coverage is unknown.
        assert bl._coverage_record("{not json") is None
        assert bl._coverage_record(7) is None
        report = _build_report(bl_writer, [{"file": "a.py"}], ["{not json", 7])

        assert _messages(report) == [
            {"level": "warn", "value": bl._COVERAGE_UNAVAILABLE}
        ]

    def test_a_record_with_no_counts_contributes_nothing(self, bl_writer):
        report = _build_report(
            bl_writer, [{"file": "a.py"}], [{"unit_noun": "review units", "emitted": 3}]
        )

        assert _messages(report) == [
            {"level": "warn", "value": bl._COVERAGE_UNAVAILABLE}
        ]

    @pytest.mark.parametrize("emitted", ["", [], {}])
    def test_a_record_with_a_falsy_non_integer_emitted_contributes_nothing(
        self, bl_writer, emitted
    ):
        record = {"dispatched": 3, "completed": 3, "errored": 0, "emitted": emitted}

        report = _build_report(bl_writer, [{"file": "a.py"}], [record])

        assert _messages(report) == [
            {"level": "warn", "value": bl._COVERAGE_UNAVAILABLE}
        ]

    @pytest.mark.parametrize(
        "key", ["emitted", "completed", "errored", "refused", "unread"]
    )
    def test_a_record_with_a_non_integer_count_contributes_nothing(
        self, bl_writer, key
    ):
        record = {"dispatched": 3, "completed": 3, "errored": 0, key: "9"}

        report = _build_report(bl_writer, [{"file": "a.py"}], [record])

        assert _messages(report) == [
            {"level": "warn", "value": bl._COVERAGE_UNAVAILABLE}
        ]

    @pytest.mark.asyncio
    async def test_execute_carries_all_three_stages_into_the_written_file(
        self, bl_writer
    ):
        # The end-to-end shape: the three coverage inputs the flow wires in
        # must land in the file that is actually published.
        with _patch_execute(return_value="ok") as execute:
            await bl_writer._execute(
                [{"file": "a.rb", "body": "x", "line": 5}],
                review_coverage=_REVIEW_COVERAGE,
                sibling_coverage=_COMPLETE_COVERAGE,
                triage_coverage=_TRIAGE_COVERAGE,
            )
        (write,) = _sent(execute, "runWriteFile")
        messages = _messages(json.loads(write.contents))

        assert [m["value"] for m in messages] == [
            _REVIEW_SUMMARY,
            _REVIEW_TRUNCATION,
            _COMPLETE_SUMMARY,
            _TRIAGE_SUMMARY,
            _TRIAGE_TRUNCATION,
        ]

    def test_a_stage_detail_is_an_info_message_after_its_summary(self, bl_writer):
        record = {
            "dispatched": 3,
            "completed": 3,
            "unit_noun": "findings",
            "detail": "Triage dropped 1.",
        }

        report = _build_report(bl_writer, [{"file": "a.py"}], [record])

        assert [m["value"] for m in _messages(report)] == [
            "Reviewed 3 of 3 findings.",
            "Triage dropped 1.",
        ]

    @staticmethod
    async def _written_values(bl_writer, **kwargs):
        written = {}

        async def _fake(metadata, action):
            if action.HasField("runWriteFile"):
                written["contents"] = action.runWriteFile.contents
            return "ok"

        with patch.object(bl, "_execute_action", new_callable=AsyncMock) as execute:
            execute.side_effect = _fake
            await bl_writer._execute(
                [{"file": "a.rb", "body": "x", "line": 5}], **kwargs
            )
        scan = json.loads(written["contents"])["scan"]
        return [m["value"] for m in scan["messages"]]

    _UNITS = [
        {"name": "a", "files": ["b.rb", "a.rb"]},
        {"name": "c", "files": ["c.rb"]},
    ]
    _TUNER = {"globs": ["core/gate.ext"], "anchor_patterns": ["x"]}

    @pytest.mark.asyncio
    async def test_the_discovery_fingerprint_sits_before_the_anchor_message(
        self, bl_writer
    ):
        values = await self._written_values(
            bl_writer,
            discovery_units=json.dumps(self._UNITS),
            scan_effort="High",
            tuner_answer=self._TUNER,
        )

        line = values[-2]
        assert line.startswith(
            "Discovery: effort high, 2 file groups discovered, "
            "2 tuner-accepted globs/anchors, groups hash "
        )
        assert re.fullmatch(r"[0-9a-f]{12}", line.rsplit(" ", 1)[1])

    @pytest.mark.asyncio
    async def test_a_scoped_scan_reports_no_accepted_tuner_additions(self, bl_writer):
        values = await self._written_values(
            bl_writer,
            discovery_units=self._UNITS,
            tuner_answer=self._TUNER,
            target_files="a.rb",
        )

        assert ", 0 tuner-accepted globs/anchors, " in values[-2]

    @pytest.mark.asyncio
    async def test_no_discovery_units_means_no_discovery_line(self, bl_writer):
        values = await self._written_values(bl_writer, tuner_answer=self._TUNER)

        assert not any(v.startswith("Discovery:") for v in values)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "units, reason",
        [
            (None, "missing"),
            ("", "unreadable"),
            ("not json", "unreadable"),
            ({"a": 1}, "unreadable"),
        ],
    )
    async def test_a_skipped_discovery_line_is_logged(self, bl_writer, units, reason):
        with capture_logs() as logs:
            await self._written_values(bl_writer, discovery_units=units)

        skipped = [
            e
            for e in logs
            if e["event"] == "bl_write_sast_report discovery line skipped"
        ]
        assert [(e["log_level"], e["reason"]) for e in skipped] == [("warning", reason)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("units", [_UNITS, [], "[]", [1, 2]])
    async def test_a_written_discovery_line_logs_no_skip(self, bl_writer, units):
        with capture_logs() as logs:
            await self._written_values(bl_writer, discovery_units=units)

        assert not any("discovery line skipped" in e["event"] for e in logs)

    def test_the_tool_declares_an_argument_for_every_stage(self):
        fields = bl.BlWriteSastReportInput.model_fields

        for name in ("review_coverage", "sibling_coverage", "triage_coverage"):
            assert name in fields, name
            # Optional, so a run missing a stage still writes a report.
            assert fields[name].default is None


# A stage that lost units: 10 failed, and 4 completed but could not be read.
_LOSSY_COVERAGE = {
    "emitted": 40,
    "dispatched": 40,
    "completed": 30,
    "errored": 10,
    "unread": 4,
    "unit_noun": "review units",
}
_LOSSY_SUMMARY = "Reviewed 26 of 40 review units."
_LOSSY_LOSS = (
    "14 of 40 review units are missing from the results "
    "(4 returned an answer that could not be read; 10 failed)."
)


class TestCoverageSentences:
    """Each stage's counts as the report words them: `summary`, plus `truncation`/`loss` when they apply."""

    @pytest.mark.parametrize(
        ("noun", "counts", "expected"),
        [
            pytest.param(
                "findings",
                {"emitted": 12, "dispatched": 12, "completed": 12, "errored": 0},
                {"summary": "Reviewed 12 of 12 findings."},
                id="clean",
            ),
            pytest.param(
                "review units",
                {"emitted": 150, "dispatched": 62, "completed": 62, "errored": 0},
                {
                    "summary": "Reviewed 62 of 62 review units.",
                    "truncation": "The scan limit was reached: 62 of 150 review units "
                    "were sent for review; 88 were never reviewed.",
                },
                id="cap-bound",
            ),
            pytest.param(
                "review units",
                {"emitted": 5, "dispatched": 0, "completed": 0, "errored": 0},
                {
                    "summary": "No review units were dispatched for this stage.",
                    "truncation": "This stage does not run at this scan effort level: "
                    "none of the 5 review units were sent for review.",
                },
                id="stage-off",
            ),
            pytest.param(
                "review units",
                {
                    "emitted": 40,
                    "dispatched": 40,
                    "completed": 40,
                    "errored": 0,
                    "unread": 14,
                },
                {
                    "summary": "Reviewed 26 of 40 review units.",
                    "loss": "14 of 40 review units are missing from the results "
                    "(14 returned an answer that could not be read).",
                },
                id="loss-unread",
            ),
            pytest.param(
                "units",
                {
                    "emitted": 10,
                    "dispatched": 10,
                    "completed": 9,
                    "errored": 1,
                    "unread": 2,
                },
                {
                    "summary": "Reviewed 7 of 10 units.",
                    "loss": "3 of 10 units are missing from the results "
                    "(2 returned an answer that could not be read; 1 failed).",
                },
                id="loss-errored-and-unread",
            ),
            pytest.param(
                "review units",
                {
                    "emitted": 62,
                    "dispatched": 62,
                    "completed": 59,
                    "errored": 3,
                    "refused": 2,
                },
                {
                    "summary": "Reviewed 59 of 62 review units.",
                    "loss": "3 of 62 review units are missing from the results "
                    "(2 skipped: the model refused to review them; 1 failed).",
                },
                id="loss-refused",
            ),
            pytest.param(
                "file groups",
                {
                    "emitted": 4,
                    "dispatched": 4,
                    "completed": 2,
                    "errored": 2,
                    "refused": 2,
                },
                {
                    "summary": "Reviewed 2 of 4 file groups.",
                    "loss": "2 of 4 file groups are missing from the results "
                    "(2 skipped: the model refused to review them).",
                },
                id="loss-only-refused",
            ),
            pytest.param(
                "findings",
                {"emitted": 0, "dispatched": 0, "completed": 0, "errored": 0},
                {"summary": "No findings were dispatched for this stage."},
                id="nothing-dispatched",
            ),
        ],
    )
    def test_coverage_sentences(self, noun, counts, expected):
        # The whole dict is asserted, so a sentence that should not apply fails
        # the case: a cap must never read as a loss, nor a loss as a cap.
        assert bl._coverage_sentences(noun=noun, **counts) == expected

    def test_a_stage_label_names_the_stage_that_is_off(self):
        counts = {"emitted": 101, "dispatched": 0, "completed": 0, "errored": 0}

        assert bl._coverage_sentences(
            noun="file groups", stage_label="sibling comparison pass", **counts
        ) == {
            "summary": "No file groups were dispatched for the sibling comparison "
            "pass.",
            "truncation": "The sibling comparison pass does not run at this scan "
            "effort level: none of the 101 file groups were sent for review.",
        }

    def test_a_stage_label_reaches_the_report_message_of_a_stage_that_is_off(
        self, bl_writer
    ):
        record = {
            "emitted": 101,
            "dispatched": 0,
            "completed": 0,
            "errored": 0,
            "unread": 0,
            "unit_noun": "file groups",
            "stage_label": "sibling comparison pass",
        }
        report = _build_report(bl_writer, [{"file": "a.py"}], [record])

        assert [(m["level"], m["value"]) for m in _messages(report)] == [
            (
                "info",
                "No file groups were dispatched for the sibling comparison pass.",
            ),
            (
                "warn",
                "The sibling comparison pass does not run at this scan effort "
                "level: none of the 101 file groups were sent for review.",
            ),
        ]


def test_a_stages_refused_count_reaches_the_report(bl_writer):
    record = {"dispatched": 4, "completed": 3, "errored": 1, "refused": 1}
    report = _build_report(
        bl_writer, [{"file": "a.py"}], [{**record, "unit_noun": "file groups"}]
    )

    assert (
        "warn",
        "1 of 4 file groups are missing from the results "
        "(1 skipped: the model refused to review them).",
    ) in [(m["level"], m["value"]) for m in _messages(report)]


class TestDiscardedUnitsAreDisclosedInTheReport:
    """A stage that produced findings and then threw them away because it could not read them must say so in the
    artifact the reader is handed.

    Units can all be recorded ``completed`` while some are discarded at the parser, so without this a report identical
    to a clean one comes out of a scan missing part of its work.
    """

    def test_a_lossy_stage_warns_even_though_no_cap_bound(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.py"}], [_LOSSY_COVERAGE])
        levels = [(m["level"], m["value"]) for m in _messages(report)]

        assert levels == [
            ("info", _LOSSY_SUMMARY),
            ("warn", _LOSSY_LOSS),
        ]

    def test_a_stage_that_lost_nothing_adds_no_warning(self, bl_writer):
        clean = {**_LOSSY_COVERAGE, "completed": 40, "errored": 0, "unread": 0}
        report = _build_report(bl_writer, [{"file": "a.py"}], [clean])

        assert _messages(report) == [
            {"level": "info", "value": "Reviewed 40 of 40 review units."}
        ]

    def test_a_record_without_a_unit_noun_says_units(self, bl_writer):
        record = {k: v for k, v in _LOSSY_COVERAGE.items() if k != "unit_noun"}
        report = _build_report(bl_writer, [{"file": "a.py"}], [record])

        assert [(m["level"], m["value"]) for m in _messages(report)] == [
            ("info", "Reviewed 26 of 40 units."),
            (
                "warn",
                "14 of 40 units are missing from the results "
                "(4 returned an answer that could not be read; 10 failed).",
            ),
        ]

    def test_a_capped_and_lossy_stage_reports_both_losses_apart(self, bl_writer):
        # A cap that bound is a CHOICE; a discarded unit is a DEFECT. Collapsing
        # them into one message would let the second hide behind the first.
        both = {**_LOSSY_COVERAGE, "emitted": 100}
        report = _build_report(bl_writer, [{"file": "a.py"}], [both])
        warnings = [m["value"] for m in _messages(report) if m["level"] == "warn"]

        assert warnings == [
            "The scan limit was reached: 40 of 100 review units were sent for "
            "review; 60 were never reviewed.",
            _LOSSY_LOSS,
        ]

    def test_every_loss_message_still_matches_the_schema(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.py"}], [_LOSSY_COVERAGE])

        for message in _messages(report):
            assert set(message) == {"level", "value"}
            assert message["level"] in _SCHEMA_LEVELS
            assert isinstance(message["value"], str) and message["value"]


# --------------------------------------------------------------------------- #
# ANCHOR VERIFICATION
#
# These tests pin the three outcomes as DISTINCT, VISIBLE states. The collapse in
# either direction is the defect: an unverifiable anchor read as "fine" hides a
# real mislocation behind a bad coordinate, and an unverifiable anchor dropped
# discards a correct security finding.
# --------------------------------------------------------------------------- #

# A file with two functions, so a wrong anchor lands in the WRONG ONE.
_TWO_FUNCS = "\n".join(
    [
        "package container",  # 1
        "",  # 2
        "func PostBlobsUploads(ctx *Context) {",  # 3
        "\tuploader.Create(ctx)",  # 4
        "\treturn",  # 5
        "}",  # 6
        "",  # 7
        "func PutBlobsUpload(ctx *Context) {",  # 8
        '\tupload := uploader.Get(ctx.Params["uuid"])',  # 9
        "\tupload.Commit()",  # 10
        "}",  # 11
    ]
)


class TestAnchorVerificationOutcomes:
    @pytest.mark.asyncio
    async def test_a_quote_found_at_the_claimed_line_is_verified(self, bl_writer):
        findings = [
            {
                "file": "container.go",
                "new_line": 10,
                "code_excerpt": "upload.Commit()",
            }
        ]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts == {
            bl._ANCHOR_VERIFIED: 1,
            bl._ANCHOR_CORRECTED: 0,
            bl._ANCHOR_UNVERIFIED: 0,
        }
        assert findings[0]["anchor_status"] == bl._ANCHOR_VERIFIED
        assert findings[0]["new_line"] == 10  # emitted as-is
        assert "anchor_claimed_line" not in findings[0]

    @pytest.mark.asyncio
    async def test_a_quote_found_elsewhere_moves_the_line_and_keeps_the_claim(
        self, bl_writer
    ):
        """THE CASE THAT PAYS.

        The claim (line 4) is in ``PostBlobsUploads``; the quoted statement is
        in ``PutBlobsUpload`` at line 9. The finding is CORRECT and its anchor
        is RECOVERABLE, so the line is moved to where the quote actually is -
        and the line the model claimed is kept, because a correction that erases
        what it corrected cannot be audited.
        """
        findings = [
            {
                "file": "container.go",
                "new_line": 4,
                "code_excerpt": 'upload := uploader.Get(ctx.Params["uuid"])',
            }
        ]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts == {
            bl._ANCHOR_VERIFIED: 0,
            bl._ANCHOR_CORRECTED: 1,
            bl._ANCHOR_UNVERIFIED: 0,
        }
        assert findings[0]["anchor_status"] == bl._ANCHOR_CORRECTED
        assert findings[0]["new_line"] == 9
        assert findings[0]["anchor_claimed_line"] == 4

    @pytest.mark.asyncio
    async def test_a_quote_that_is_nowhere_in_the_file_is_unverified_not_dropped(
        self, bl_writer
    ):
        findings = [
            {
                "file": "container.go",
                "new_line": 7,
                "code_excerpt": "if !ctx.User.IsAdmin() { return }",
            }
        ]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts == {
            bl._ANCHOR_VERIFIED: 0,
            bl._ANCHOR_CORRECTED: 0,
            bl._ANCHOR_UNVERIFIED: 1,
        }
        # Not dropped - a sound security claim must survive a bad coordinate.
        assert len(findings) == 1
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED
        assert findings[0]["new_line"] == 7  # the model's claim, kept as such
        assert "not appear" in findings[0]["anchor_reason"]

    @pytest.mark.asyncio
    async def test_a_finding_with_no_quote_is_unverified(self, bl_writer):
        """A pass whose output carries NO excerpt produces structurally uncheckable anchors.

        That is a fact about the run and belongs in the data, not an absence that reads as agreement.
        """
        findings = [{"file": "container.go", "new_line": 5, "cwe": "CWE-639"}]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_UNVERIFIED] == 1
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED
        assert findings[0]["anchor_reason"] == bl._ANCHOR_NO_EXCERPT

    @pytest.mark.asyncio
    async def test_a_finding_with_no_file_is_unverified(self, bl_writer):
        findings = [{"new_line": 5, "code_excerpt": "upload.Commit()"}]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_UNVERIFIED] == 1
        assert "no file path" in findings[0]["anchor_reason"]

    @pytest.mark.asyncio
    async def test_a_finding_that_claimed_no_line_is_not_reported_as_a_corrected_claim(
        self, bl_writer
    ):
        """0 and "never stated" are different facts.

        ``_line_of`` returns 0 for a finding that carried no line at all. The
        anchor still moves (to where the quote is), but recording
        ``anchor_claimed_line: 0`` would assert the model claimed line 0, which
        it did not.
        """
        findings = [{"file": "container.go", "code_excerpt": "upload.Commit()"}]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_CORRECTED] == 1
        assert findings[0]["new_line"] == 10
        assert "anchor_claimed_line" not in findings[0]
        assert "no line number" in findings[0]["anchor_reason"]

    @pytest.mark.asyncio
    async def test_all_three_outcomes_are_counted_separately_in_one_pass(
        self, bl_writer
    ):
        findings = [
            {"file": "c.go", "new_line": 10, "code_excerpt": "upload.Commit()"},
            {"file": "c.go", "new_line": 4, "code_excerpt": "upload.Commit()"},
            {"file": "c.go", "new_line": 7, "code_excerpt": "nothing::like_this()"},
            {"file": "c.go", "new_line": 5},
        ]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts == {
            bl._ANCHOR_VERIFIED: 1,
            bl._ANCHOR_CORRECTED: 1,
            bl._ANCHOR_UNVERIFIED: 2,
        }
        # Every finding carries a state; none is left unlabelled.
        assert all("anchor_status" in f for f in findings)


class TestAnchorVerificationIsDisclosed:
    """A state nobody records is a state nobody can audit.

    The per-finding anchor state is pipeline-internal, so it goes to the log
    (one record per finding, keyed by vulnerability id). The quote it was checked
    against stays in the report, in the schema's own
    ``vulnerability.raw_source_code_extract``.
    """

    def test_every_vulnerability_logs_an_explicit_anchor_state(self, bl_writer):
        findings = [
            {"file": "a.go", "new_line": 3, "anchor_status": bl._ANCHOR_VERIFIED},
            {"file": "b.go", "new_line": 4, "anchor_status": bl._ANCHOR_UNVERIFIED},
        ]

        states = [a[bl._ANCHOR_DETAIL_KEY] for a in _audit(bl_writer, findings)]
        assert states == [bl._ANCHOR_VERIFIED, bl._ANCHOR_UNVERIFIED]

    def test_an_unverified_anchor_is_distinguishable_from_a_verified_one(
        self, bl_writer
    ):
        (verified,) = _audit(
            bl_writer,
            [{"file": "a.go", "new_line": 3, "anchor_status": bl._ANCHOR_VERIFIED}],
        )
        (unverified,) = _audit(
            bl_writer,
            [
                {
                    "file": "a.go",
                    "new_line": 3,
                    "anchor_status": bl._ANCHOR_UNVERIFIED,
                    "anchor_reason": "the quoted code does not appear in the file",
                }
            ],
        )

        # Same file, same line, same everything the scorer binds on...
        assert verified["file"] == unverified["file"]
        assert verified["line"] == unverified["line"]
        # ...and yet they are not the same claim, and the log says which.
        assert verified[bl._ANCHOR_DETAIL_KEY] != unverified[bl._ANCHOR_DETAIL_KEY]
        assert "does not appear" in unverified[bl._ANCHOR_REASON_DETAIL_KEY]

    def test_a_corrected_anchor_logs_the_line_originally_claimed(self, bl_writer):
        (audit,) = _audit(
            bl_writer,
            [
                {
                    "file": "container.go",
                    "new_line": 9,
                    "anchor_status": bl._ANCHOR_CORRECTED,
                    "anchor_claimed_line": 4,
                }
            ],
        )

        assert audit["line"] == 9
        assert audit[bl._ANCHOR_DETAIL_KEY] == bl._ANCHOR_CORRECTED
        assert audit[bl._ANCHOR_CLAIMED_DETAIL_KEY] == "4"

    def test_a_finding_verification_never_saw_is_not_reported_as_verified(
        self, bl_writer
    ):
        """``_verify_anchors`` is best-effort and ``_execute`` swallows its failure, so a report CAN be built from
        unannotated findings.

        Absent must not read as checked - that is the same collapse, arrived at
        from the other side.
        """
        (audit,) = _audit(bl_writer, [{"file": "a.go", "new_line": 3}])

        assert audit[bl._ANCHOR_DETAIL_KEY] == bl._ANCHOR_UNVERIFIED
        assert audit[bl._ANCHOR_REASON_DETAIL_KEY] == bl._ANCHOR_NOT_RUN

    def test_the_verbatim_quote_travels_with_the_finding(self, bl_writer):
        report = _build_report(
            bl_writer,
            [
                {
                    "file": "a.go",
                    "new_line": 3,
                    "code_excerpt": "upload.Commit()",
                    "anchor_status": bl._ANCHOR_VERIFIED,
                }
            ],
            sources={"a.go": "\n\nupload.Commit()\n"},
        )

        # The evidence the check was made against is auditable downstream.
        assert report["vulnerabilities"][0]["raw_source_code_extract"] == (
            "upload.Commit()"
        )

    def test_no_quote_means_no_empty_extract_field(self, bl_writer):
        report = _build_report(bl_writer, [{"file": "a.go", "new_line": 3}])

        assert "raw_source_code_extract" not in report["vulnerabilities"][0]

    def test_the_anchor_state_does_not_change_a_finding_id(self, bl_writer):
        """Comparability guard.

        The vulnerability ``id`` is the identity downstream joins on. Anchor
        verification is disclosure and must not move IDs.
        """
        bare = _build_report(
            bl_writer, [{"cwe": "CWE-862", "file": "a.go", "code_excerpt": "x()"}]
        )["vulnerabilities"][0]["id"]
        annotated = _build_report(
            bl_writer,
            [
                {
                    "cwe": "CWE-862",
                    "file": "a.go",
                    "code_excerpt": "x()",
                    "anchor_status": bl._ANCHOR_UNVERIFIED,
                    "anchor_reason": "whatever",
                }
            ],
        )["vulnerabilities"][0]["id"]

        assert bare == annotated

    def test_a_clean_run_says_so_at_info_level(self, bl_writer):
        report = _build_report(
            bl_writer,
            [{"file": "a.go", "new_line": 3, "anchor_status": bl._ANCHOR_VERIFIED}],
        )
        message = _anchor_message(report)

        assert message["level"] == "info"
        assert "1 were found at the reported line" in message["value"]

    def test_any_unverified_anchor_makes_the_disclosure_a_warning(self, bl_writer):
        report = _build_report(
            bl_writer,
            [
                {"file": "a.go", "new_line": 3, "anchor_status": bl._ANCHOR_VERIFIED},
                {"file": "b.go", "new_line": 4, "anchor_status": bl._ANCHOR_CORRECTED},
                {"file": "c.go", "new_line": 5, "anchor_status": bl._ANCHOR_UNVERIFIED},
            ],
        )
        message = _anchor_message(report)

        assert message["level"] == "warn"
        assert "1 were found at the reported line" in message["value"]
        assert "1 were moved" in message["value"]
        assert "1 could not be checked" in message["value"]

    def test_a_report_with_no_findings_still_states_the_anchor_position(
        self, bl_writer
    ):
        report = _build_report(bl_writer, [])
        message = _anchor_message(report)

        assert message["level"] == "info"
        assert "0 findings" in message["value"]


class TestAnchorVerificationEndToEnd:
    @pytest.mark.asyncio
    async def test_execute_emits_all_three_states_into_the_written_report(
        self, bl_writer
    ):
        """Each anchor outcome is distinguishable in the written report."""

        def _fake(metadata, action):
            return _TWO_FUNCS if action.HasField("runReadFile") else "ok"

        findings = json.dumps(
            [
                {
                    "cwe": "CWE-862",
                    "file": "container.go",
                    "new_line": 10,
                    "body": "missing authz on commit",
                    "code_excerpt": "upload.Commit()",
                },
                {
                    "cwe": "CWE-863",
                    "file": "container.go",
                    "new_line": 4,
                    "body": "uuid is not owner-checked",
                    "code_excerpt": 'upload := uploader.Get(ctx.Params["uuid"])',
                },
                {
                    "cwe": "CWE-284",
                    "file": "container.go",
                    "new_line": 7,
                    "body": "wrong role checked",
                    "code_excerpt": "if !ctx.User.IsAdmin() { return }",
                },
                {
                    "cwe": "CWE-639",
                    "file": "container.go",
                    "new_line": 5,
                    "body": "IDOR, sibling pass emits no excerpt",
                },
            ]
        )

        with _patch_execute(side_effect=_fake) as execute, capture_logs() as logs:
            out = await bl_writer._execute(findings)

        assert "Wrote 4 vulnerabilities" in out
        (write,) = _sent(execute, "runWriteFile")
        report = json.loads(write.contents)
        audits = [log for log in logs if log["event"] == "bl_write_sast_report finding"]
        assert [a["vulnerability_id"] for a in audits] == [
            v["id"] for v in report["vulnerabilities"]
        ]
        got = [(a["line"], a[bl._ANCHOR_DETAIL_KEY]) for a in audits]
        assert got == [
            (10, bl._ANCHOR_VERIFIED),
            (9, bl._ANCHOR_CORRECTED),  # relocated out of the wrong function
            (7, bl._ANCHOR_UNVERIFIED),  # kept, but flagged as a claim
            (5, bl._ANCHOR_UNVERIFIED),  # kept, but flagged as a claim
        ]
        assert _anchor_message(report)["level"] == "warn"

    @pytest.mark.asyncio
    async def test_the_outcome_mix_is_logged(self, bl_writer):
        findings = json.dumps(
            [
                {
                    "file": "container.go",
                    "new_line": 10,
                    "code_excerpt": "upload.Commit()",
                }
            ]
        )

        with _patch_execute(return_value=_TWO_FUNCS), capture_logs() as logs:
            await bl_writer._execute(findings)

        entry = next(
            log for log in logs if log["event"] == "bl_write_sast_report input"
        )
        assert entry["anchors_verified"] == 1
        assert entry["anchors_corrected"] == 0
        assert entry["anchors_unverified"] == 0


class TestCodeFlowAcrossFiles:
    @pytest.mark.asyncio
    async def test_a_sink_in_another_file_is_read_and_reported_as_a_code_flow(
        self, monkeypatch, bl_writer
    ):
        """A flow from the anchor's file to a sink in another file reads that file and reports the located steps."""
        files = {
            "routes.js": 'router.post("/orders/:id/refund", refund)\n',
            "orders.js": "function refund(req) {\n"
            "    const order = Order.find(req.params.id)\n"
            "    order.refund()\n"
            "}\n",
        }
        reads, writes = [], {}

        async def _fake(metadata, action):
            if action.HasField("runReadFile"):
                reads.append(action.runReadFile.filepath)
                return files.get(action.runReadFile.filepath, "")
            if action.HasField("runWriteFile"):
                writes["contents"] = action.runWriteFile.contents
            return "ok"

        monkeypatch.setattr(bl, "_execute_action", _fake)
        route = 'router.post("/orders/:id/refund", refund)'
        finding = {
            "cwe": "CWE-639",
            "file": "routes.js",
            "new_line": 1,
            "code_excerpt": route,
            "body": "The refund route has no authorization.",
            "flow": [
                {"file": "routes.js", "line": 1, "code_excerpt": route},
                {"file": "orders.js", "line": 3, "code_excerpt": "order.refund()"},
            ],
        }

        await bl_writer._execute(json.dumps([finding]))

        assert "orders.js" in reads
        (vuln,) = json.loads(writes["contents"])["vulnerabilities"]
        (flow,) = vuln["details"]["code_flows"]["items"]
        assert [
            (
                n["node_type"],
                n["file_location"]["file_name"],
                n["file_location"]["line_start"],
            )
            for n in flow
        ] == [("source", "routes.js", 1), ("sink", "orders.js", 3)]

    @pytest.mark.asyncio
    async def test_a_code_flow_does_not_replace_the_model_row(self, bl_writer):
        # Both rows are facts about the same finding: the flow must be added
        # beside the model, not instead of it.
        files = {
            "routes.js": 'router.post("/orders/:id/refund", refund)\n',
            "orders.js": "function refund(req) {\n"
            "    const order = Order.find(req.params.id)\n"
            "    order.refund()\n"
            "}\n",
        }
        finding = {
            "cwe": "CWE-639",
            "file": "routes.js",
            "new_line": 1,
            "code_excerpt": 'router.post("/orders/:id/refund", refund)',
            "body": "The refund route has no authorization.",
            "flow": [
                {"file": "routes.js", "line": 1, "code_excerpt": "refund)"},
                {"file": "orders.js", "line": 3, "code_excerpt": "order.refund()"},
            ],
        }

        async def _fake(metadata, action):
            if action.HasField("runReadFile"):
                return files.get(action.runReadFile.filepath, "")
            return "ok"

        current_model_metadata_with_size_context.set(
            TestModelDetail._by_tag("claude_sonnet_5_5_vertex")
        )
        with patch.object(
            bl, "_execute_action", new_callable=AsyncMock, side_effect=_fake
        ) as write:
            await bl_writer._execute(json.dumps([finding]))

        (vuln,) = json.loads(write.call_args.args[1].runWriteFile.contents)[
            "vulnerabilities"
        ]
        assert set(vuln["details"]) == {"Model", "code_flows"}


class TestPostReanchorCollapse:
    """Dedup runs BEFORE re-anchoring, so N re-reports of one site never collapse.

    The exact-dedup key is ``(cwe, file, line//4, excerpt)`` and the line it sees is
    the one the MODEL claimed, so re-reports claiming different lines land in
    different buckets and survive dedup. ``_verify_anchors`` then corrects them all
    to the one real line.

    The report collapses again AFTER the anchors are corrected. It must not disturb
    the opposite case: N genuinely copy-pasted sites re-anchor to N different lines
    and have to survive.
    """

    @pytest.mark.asyncio
    async def test_reports_of_one_site_collapse_after_reanchor(self, bl_writer):
        # ONE occurrence of the statement in the file, at line 4.
        content = "a\nb\nc\ntoken = params[:token]\ne\nf\ng\n"

        # Six re-reports of that one site, each guessing a different line.
        findings = [
            {
                "cwe": "CWE-862",
                "file": "oauth.rb",
                "new_line": claimed,
                "code_excerpt": "token = params[:token]",
                "body": "revoke accepts a token without client authentication",
            }
            for claimed in (196, 222, 244, 270, 280, 379)
        ]
        with _patch_execute(return_value=content):
            counts = await _verify_anchors(bl_writer, findings)
        assert counts[bl._ANCHOR_CORRECTED] == 6
        assert {f["new_line"] for f in findings} == {4}, (
            "all six should re-anchor to one line"
        )

        out = _collapse_after_reanchor(findings)
        assert len(out) == 1, (
            f"six reports of one site should collapse to 1, got {len(out)}"
        )

    @pytest.mark.asyncio
    async def test_copy_pasted_sites_still_survive(self, bl_writer):
        # FIVE real occurrences of the same statement, 10 lines apart.
        lines = []
        for i in range(5):
            lines.extend(["pad"] * 9)
            lines.append("return self.queryset")
        content = "\n".join(lines) + "\n"

        # One finding per real site, each hinting near its own occurrence.
        findings = [
            {
                "cwe": "CWE-639",
                "file": "views.py",
                "new_line": 10 + i * 10,
                "code_excerpt": "return self.queryset",
                "body": f"handler {i} misses its owner check",
            }
            for i in range(5)
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        out = _collapse_after_reanchor(findings)
        assert len(out) == 5, (
            f"five distinct copy-pasted sites must survive, got {len(out)}"
        )

    @pytest.mark.asyncio
    async def test_distinct_statements_in_one_bucket_survive(self, bl_writer):
        # Two DIFFERENT statements that re-anchor into the same line bucket.
        content = "activate(user)\ndeactivate(user)\n"
        findings = [
            {
                "cwe": "CWE-862",
                "file": "admin.ex",
                "new_line": 900,
                "code_excerpt": "activate(user)",
                "body": "activate misses a role check",
            },
            {
                "cwe": "CWE-862",
                "file": "admin.ex",
                "new_line": 901,
                "code_excerpt": "deactivate(user)",
                "body": "deactivate misses a role check",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        # lines 1 and 2 -> same bucket (1//4 == 2//4 == 0); the excerpt keeps them apart
        out = _collapse_after_reanchor(findings)
        assert len(out) == 2, "different statements must not merge on a shared bucket"

    @pytest.mark.asyncio
    async def test_unverified_anchors_are_not_merged_on_a_guessed_line(self, bl_writer):
        # The excerpt is absent from the file: both stay `unverified`, keeping their
        # CLAIMED lines. They are different sites and must not be collapsed.
        findings = [
            {
                "cwe": "CWE-200",
                "file": "x.rb",
                "new_line": 10,
                "code_excerpt": "never appears",
                "body": "one",
            },
            {
                "cwe": "CWE-200",
                "file": "x.rb",
                "new_line": 400,
                "code_excerpt": "never appears",
                "body": "two",
            },
        ]
        with _patch_execute(return_value="unrelated\n"):
            counts = await _verify_anchors(bl_writer, findings)
        assert counts[bl._ANCHOR_UNVERIFIED] == 2
        out = _collapse_after_reanchor(findings)
        assert len(out) == 2, "unverified anchors keep claimed lines and stay distinct"


class TestContainmentCollapse:
    """Re-reports quoting a longer or shorter span of ONE site keep distinct exact keys.

    The exact key needs a byte-identical excerpt, so all of them survive it.

    Typical residuals: two findings differing only by a trailing ``end``, one quoting just
    the inner line of another, and one carrying an extra ``with`` clause.

    The fallback is LINE-SET SUBSET inside an already-narrow ``(cwe, file, line bucket)``
    group -- never raw substring, which would merge ``activate(user)`` into
    ``deactivate(user)``.
    """

    @pytest.mark.asyncio
    async def test_trailing_end_only_difference_collapses_keeping_fuller_quote(
        self, bl_writer
    ):
        content = 'def revoke(conn, params) do\n  token = params["token"]\nend\n'
        findings = [
            {
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 120,
                "code_excerpt": 'def revoke(conn, params) do\n  token = params["token"]',
                "body": "revoke accepts a token without client authentication",
            },
            {
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 260,
                "code_excerpt": 'def revoke(conn, params) do\n  token = params["token"]\nend',
                "body": "revoke accepts a token without client authentication",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        out = _collapse_after_reanchor(findings)
        assert len(out) == 1, (
            f"a trailing `end` is not a second defect, got {len(out)} findings"
        )
        assert out[0]["code_excerpt"].strip().endswith("end"), (
            "the survivor must be the FULLER quote"
        )

    @pytest.mark.asyncio
    async def test_sub_span_of_another_excerpt_collapses(self, bl_writer):
        content = 'def revoke(conn, params) do\n  token = params["token"]\nend\n'
        findings = [
            {
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 300,
                "code_excerpt": 'def revoke(conn, params) do\n  token = params["token"]\nend',
                "body": "revoke accepts a token without client authentication",
            },
            {
                # Only the inner line -- a strict sub-span of the finding above.
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 44,
                "code_excerpt": '  token = params["token"]',
                "body": "the revoke token is read without authenticating the client",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        out = _collapse_after_reanchor(findings)
        assert len(out) == 1, (
            f"a sub-span quote of one site is not a second defect, got {len(out)}"
        )
        assert "def revoke" in out[0]["code_excerpt"], (
            "the survivor must be the FULLER quote"
        )

    @pytest.mark.asyncio
    async def test_extra_with_clause_collapses(self, bl_writer):
        content = (
            "with {:ok, user} <- fetch(conn) do\n"
            "  with {:ok, app} <- fetch_app(conn) do\n"
            "    update(user, params)\n"
            "  end\n"
            "end\n"
        )
        shorter = "with {:ok, user} <- fetch(conn) do\n  update(user, params)\nend"
        longer = (
            "with {:ok, user} <- fetch(conn) do\n"
            "  with {:ok, app} <- fetch_app(conn) do\n"
            "  update(user, params)\n"
            "end"
        )
        findings = [
            {
                "cwe": "CWE-639",
                "file": "user_controller.ex",
                "new_line": 210,
                "code_excerpt": shorter,
                "body": "update writes another user's record",
            },
            {
                "cwe": "CWE-639",
                "file": "user_controller.ex",
                "new_line": 480,
                "code_excerpt": longer,
                "body": "update writes another user's record",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        out = _collapse_after_reanchor(findings)
        assert len(out) == 1, (
            f"one extra `with` clause is not a second defect, got {len(out)}"
        )
        assert "fetch_app" in out[0]["code_excerpt"], (
            "the survivor must be the FULLER quote"
        )

    @pytest.mark.asyncio
    async def test_substring_must_not_merge_distinct_handlers(self, bl_writer):
        """GUARD. ``activate(user)`` IS a substring of ``deactivate(user)``.

        These are two distinct handlers that re-anchor into one bucket in one file. A
        substring containment rule would silently merge them; line-set subset keeps them apart because
        ``{"activate(user)"}`` is not a subset of ``{"deactivate(user)"}``.
        """
        content = "deactivate(user)\nactivate(user)\n"
        findings = [
            {
                "cwe": "CWE-862",
                "file": "admin_api_controller.ex",
                "new_line": 900,
                "code_excerpt": "deactivate(user)",
                "body": "deactivate misses an admin role check",
            },
            {
                "cwe": "CWE-862",
                "file": "admin_api_controller.ex",
                "new_line": 901,
                "code_excerpt": "activate(user)",
                "body": "activate misses an admin role check",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        assert {f["new_line"] for f in findings} == {1, 2}, (
            "both must land in one line bucket for this guard to be exercised"
        )
        out = _collapse_after_reanchor(findings)
        assert len(out) == 2, (
            "substring containment must NOT merge activate/deactivate, "
            f"got {len(out)} findings"
        )

    @pytest.mark.asyncio
    async def test_degenerate_structural_only_subset_does_not_merge(self, bl_writer):
        """GUARD -- a line-set of nothing but ``end`` is a subset of almost anything."""
        content = "update(user, params)\nend\n"
        findings = [
            {
                "cwe": "CWE-639",
                "file": "user_controller.ex",
                "new_line": 300,
                "code_excerpt": "update(user, params)\nend",
                "body": "update writes another user's record",
            },
            {
                "cwe": "CWE-639",
                "file": "user_controller.ex",
                "new_line": 301,
                "code_excerpt": "end",
                "body": "a block terminator quoted on its own",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        out = _collapse_after_reanchor(findings)
        assert len(out) == 2, (
            f"a structural-only excerpt must not be merged away, got {len(out)}"
        )

    @pytest.mark.asyncio
    async def test_containment_does_not_cross_line_buckets(self, bl_writer):
        """Containment is scoped to an already-narrow group, so two real sites far apart in one file that quote the same
        statement both survive."""
        content = "run_query(sql)\n" + "pad\n" * 39 + "run_query(sql)\n"
        findings = [
            {
                "cwe": "CWE-89",
                "file": "repo.rb",
                "new_line": 1,
                "code_excerpt": "run_query(sql)\nend",
                "body": "first site interpolates user input",
            },
            {
                "cwe": "CWE-89",
                "file": "repo.rb",
                "new_line": 41,
                "code_excerpt": "run_query(sql)",
                "body": "second site interpolates user input",
            },
        ]
        with _patch_execute(return_value=content):
            await _verify_anchors(bl_writer, findings)
        assert {f["new_line"] for f in findings} == {1, 41}, (
            "the two sites must re-anchor to different buckets"
        )
        out = _collapse_after_reanchor(findings)
        assert len(out) == 2, (
            f"containment must not reach across line buckets, got {len(out)}"
        )

    def test_is_structural_line_classifies_noise_and_code(self):
        for noise in (
            "end",
            "}",
            ")",
            "do",
            "else",
            "{",
            "];",
            "end)",
            "  END  ",
            ";",
            "",
        ):
            assert bl._is_structural_line(noise), f"{noise!r} should be structural"
        for code in ("token = params[:token]", "end_user = fetch()", "do_thing(user)"):
            assert not bl._is_structural_line(code), f"{code!r} should be substantive"
        assert bl._has_substantive_line({"end", "token = x"})
        assert not bl._has_substantive_line({"end", "}"})
        assert not bl._has_substantive_line(set())


class TestOverlappingSpanMerge:
    # Re-reports of one handler quote different parts of it.
    ORDERS_PY = """import sqlite3
from flask import Blueprint

from app.auth import login_required
from app.db import get_db

bp = Blueprint("orders", __name__)


@login_required
@bp.route("/orders/<int:order_id>")
def get_order(order_id):
    db = get_db()
    row = db.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return dict(row)

@bp.route("/orders/<int:order_id>/refund", methods=["POST"])
@login_required
def refund_order(order_id):
    get_db().execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order_id,))
    get_db().commit()
    return {"ok": True}


@bp.route("/orders/<int:order_id>/lines")
@login_required
def order_lines(order_id):
    return {"lines": []}

@bp.route("/orders/<int:order_id>/cancel", methods=["POST"])
def cancel_order(order_id):
    order = get_db().execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    if order["status"] != "shipped":
        get_db().execute("DELETE FROM orders WHERE id = ?", (order_id,))
    return {"ok": True}
"""

    async def _collapse(self, writer, *spans):
        lines = self.ORDERS_PY.splitlines()
        findings = [
            {
                "cwe": cwe,
                "file": "app/orders.py",
                "new_line": start,
                "code_excerpt": "\n".join(lines[start - 1 : end]),
                "body": f"finding at {start}",
            }
            for start, end, cwe in spans
        ]
        verifier = bl._AnchorVerifier(writer)
        with _patch_execute(return_value=self.ORDERS_PY):
            await _verify_anchors(writer, findings, verifier)
        return [f["body"] for f in _collapse_after_reanchor(findings, verifier.cache)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first,second",
        [
            ((11, 12), (12, 13)),
            ((17, 20), (20, 20)),
            ((31, 32), (32, 33)),
            ((32, 34), (34, 35)),
        ],
    )
    async def test_quotes_of_one_handler_merge(self, bl_writer, first, second):
        out = await self._collapse(bl_writer, (*first, "CWE-639"), (*second, "CWE-639"))
        assert out == [f"finding at {first[0]}"]

    @pytest.mark.asyncio
    async def test_the_report_writer_merges_them(self, bl_writer):
        def _fake(metadata, action):
            return self.ORDERS_PY if action.HasField("runReadFile") else "ok"

        lines = self.ORDERS_PY.splitlines()
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/orders.py",
                "new_line": start,
                "code_excerpt": "\n".join(lines[start - 1 : end]),
                "body": "Any user can refund any order.",
            }
            for start, end in ((17, 20), (20, 20))
        ]
        with _patch_execute(side_effect=_fake) as execute:
            await bl_writer._execute(json.dumps(findings))
        (write,) = _sent(execute, "runWriteFile")
        assert len(json.loads(write.contents)["vulnerabilities"]) == 1

    VIEWS_PY = """@login_required
def update_a(request):
    obj = A.objects.get(pk=request.GET["id"])
    obj.save()
def update_b(request):
    obj = B.objects.get(pk=request.GET["id"])
    obj.delete()
@login_required
def other(request):
    return None
"""

    async def _collapse_views(self, writer, *excerpts):
        findings = [
            {"cwe": "CWE-639", "file": "views.py", "new_line": 1, "code_excerpt": exc}
            for exc in excerpts
        ]
        verifier = bl._AnchorVerifier(writer)
        with _patch_execute(return_value=self.VIEWS_PY):
            await _verify_anchors(writer, findings, verifier)
        return findings, _collapse_after_reanchor(findings, verifier.cache)

    @pytest.mark.asyncio
    async def test_a_decorator_first_quote_does_not_reach_the_next_function(
        self, bl_writer
    ):
        lines = self.VIEWS_PY.splitlines()
        findings, out = await self._collapse_views(
            bl_writer, "\n".join(lines[0:4]), "\n".join(lines[4:7])
        )
        assert findings[0]["new_line"] == 2
        assert len(out) == 2

    def test_an_unverified_quote_is_not_merged(self):
        lines = self.VIEWS_PY.splitlines()
        findings = [
            {
                "cwe": "CWE-639",
                "file": "views.py",
                "new_line": line,
                "code_excerpt": lines[1],
                "anchor_status": status,
            }
            # Lines in different buckets, so only this pass could merge them.
            for line, status in ((2, bl._ANCHOR_VERIFIED), (9, bl._ANCHOR_UNVERIFIED))
        ]
        out = _collapse_after_reanchor(findings, {"views.py": self.VIEWS_PY})
        assert len(out) == 2

    def _merge(self, *specs):
        lines = self.ORDERS_PY.splitlines()
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/orders.py",
                "new_line": start,
                "code_excerpt": "\n".join(lines[start - 1 : end]),
                "anchor_status": status,
            }
            for start, end, status in specs
        ]
        out = _collapse_after_reanchor(findings, {"app/orders.py": self.ORDERS_PY})
        return [f["new_line"] for f in out]

    def test_a_verified_finding_is_kept_over_a_corrected_one(self):
        kept = self._merge(
            (17, 20, bl._ANCHOR_CORRECTED), (20, 20, bl._ANCHOR_VERIFIED)
        )
        assert kept == [20]

    def test_the_lowest_line_is_kept_when_both_are_verified(self):
        kept = self._merge((20, 20, bl._ANCHOR_VERIFIED), (17, 20, bl._ANCHOR_VERIFIED))
        assert kept == [17]

    @pytest.mark.asyncio
    async def test_different_functions_stay_apart(self, bl_writer):
        out = await self._collapse(bl_writer, (14, 14, "CWE-639"), (20, 20, "CWE-639"))
        assert len(out) == 2

    @pytest.mark.asyncio
    async def test_a_line_repeated_in_the_file_is_not_shared(self, bl_writer):
        out = await self._collapse(bl_writer, (20, 22, "CWE-639"), (34, 35, "CWE-639"))
        assert len(out) == 2

    @pytest.mark.asyncio
    async def test_a_different_cwe_stays_apart(self, bl_writer):
        out = await self._collapse(bl_writer, (11, 12, "CWE-639"), (12, 13, "CWE-862"))
        assert len(out) == 2


# --------------------------------------------------------------------------- #
# Anchor verification must read the file IN FULL
#
# The executor that serves these actions (the Node `duo` CLI) caps a read at
# 51,200 bytes / 2,000 lines on a whole-line boundary and appends a
# "(Showing lines X-Y of N total. Use offset=Z ...)" footer. An unbounded
# `runReadFile` therefore returns a SILENT PREFIX: nothing raises, the result is
# a perfectly ordinary non-empty string, and only the footer says otherwise.
#
# If `_verify_anchors` searched only that prefix, quotes below the cut would be
# declared "not present in the file" (a false `unverified`) or matched to a
# lookalike inside the prefix and MOVED there.
#
# The other fakes in this module return whole files with no footer, so none of
# them exercise pagination. This one reproduces the truncation.
# --------------------------------------------------------------------------- #
class _PaginatingReader:
    """An `_execute_action` fake that truncates a read and advertises a resume offset.

    ``execute`` is the coroutine function to patch in as the ``side_effect``. Mirrors
    `_PaginatingExecutor` in tests/duo_workflow_service/executor/test_action.py, which
    documents the production behaviour being imitated.
    """

    def __init__(self, files: dict, max_bytes: int = 51_200):
        self.files = files
        self.max_bytes = max_bytes

    async def execute(self, metadata, action):
        if not action.HasField("runReadFile"):
            return "ok"
        req = action.runReadFile
        lines = self.files[req.filepath].split("\n")
        start = req.offset if req.HasField("offset") else 0
        if start >= len(lines):
            return f"[Offset {start} is beyond end of file ({len(lines)} lines).]"
        page: list = []
        size = 0
        for i in range(start, len(lines)):
            size += len(lines[i]) + 1
            if page and size > self.max_bytes:
                break
            page.append(lines[i])
        end = start + len(page)
        body = "\n".join(page)
        if end < len(lines):
            body += (
                f"\n\n[Showing lines {start}-{end - 1} of {len(lines)} total. "
                f"Use offset={end} to continue reading.]"
            )
        return body


# A handler file over the cap, in the shape that does the damage: one call line
# that recurs at hundreds of unrelated sites, and the ONE signature that pins the
# real site sitting past the cut. 1,000 decoy blocks puts the true site well
# beyond both the 51,200-byte and the 2,000-line cap.
_DECOY_BLOCKS = 1_000


def _oversized_handler_file() -> tuple[str, int]:
    """Return (content, 1-based line the anchor pass should settle on).

    That is the SIGNATURE line, not the ``db.Exec`` line below it:
    :func:`bl._find_excerpt_line` deliberately prefers the excerpt key that pins
    exactly ONE site, and here only the signature does.
    """
    lines = ["package handlers", ""]
    for i in range(_DECOY_BLOCKS):
        lines += [
            f"func decoyHandler{i:04d}(ctx *Context) {{",
            "\tdb.Exec(query)",
            "}",
            "",
        ]
    signature_line = len(lines) + 1  # 1-based
    lines += [
        "func DeleteProjectHandler(ctx *Context) {",
        "\tdb.Exec(query)",  # <- the vulnerable statement this finding is about
        "}",
    ]
    return "\n".join(lines), signature_line


_OVERSIZED, _TRUE_LINE = _oversized_handler_file()

# The quote the detect prompt requires: verbatim, and it spans the signature that
# makes the site identifiable plus the statement itself.
_EXCERPT = "func DeleteProjectHandler(ctx *Context) {\n\tdb.Exec(query)"


class TestAnchorVerificationReadsTheWholeFile:
    @pytest.mark.asyncio
    async def test_the_fake_reproduces_the_production_truncation(self):
        """Control: the fake must genuinely truncate.

        If the true site already fits inside page one, every assertion below is
        vacuous and the regression test proves nothing.
        """
        assert len(_OVERSIZED.encode()) > 51_200
        assert len(_OVERSIZED.splitlines()) > 2_000
        reader = _PaginatingReader({"handlers.go": _OVERSIZED})
        page = await reader.execute(
            {},
            contract_pb2.Action(
                runReadFile=contract_pb2.ReadFile(filepath="handlers.go")
            ),
        )
        assert "Showing lines" in page
        assert "DeleteProjectHandler" not in page, (
            "the true site must sit BEYOND the first page for this test to bite"
        )
        # ...while the lookalike the truncated matcher would settle for is inside it.
        assert "db.Exec(query)" in page

    @pytest.mark.asyncio
    async def test_a_quote_beyond_the_first_page_anchors_on_the_true_line(
        self, bl_writer
    ):
        """A quote past the first page is located by reading the whole file.

        Without pagination the only key that survives is the recurring
        ``db.Exec(query)``, which matches hundreds of decoys inside the prefix,
        and the finding is MOVED onto the nearest one -- thousands of lines from
        the code it describes. Reading in full restores the unique signature key,
        which pins exactly one site.
        """
        reader = _PaginatingReader({"handlers.go": _OVERSIZED})
        findings = [
            {
                "cwe": "CWE-862",
                "file": "handlers.go",
                "new_line": _TRUE_LINE,
                "code_excerpt": _EXCERPT,
            }
        ]

        with _patch_execute(side_effect=reader.execute) as execute:
            counts = await _verify_anchors(bl_writer, findings)

        assert findings[0]["new_line"] == _TRUE_LINE, (
            f"anchor MOVED to line {findings[0]['new_line']} instead of "
            f"{_TRUE_LINE} -- a lookalike inside the truncated prefix was matched"
        )
        assert findings[0]["anchor_status"] == bl._ANCHOR_VERIFIED
        assert counts[bl._ANCHOR_CORRECTED] == 0
        assert counts[bl._ANCHOR_VERIFIED] == 1
        assert len(_sent(execute, "runReadFile")) > 1, (
            "the read never paginated -- the anchor pass is issuing one "
            "unbounded runReadFile and getting a silent prefix"
        )

    @pytest.mark.asyncio
    async def test_a_quote_beyond_the_first_page_is_not_reported_missing(
        self, bl_writer
    ):
        """The other half of the damage: a quote past the cut read as absent from the file.

        Such a quote is locatable once the file is read in full.
        """
        reader = _PaginatingReader({"handlers.go": _OVERSIZED})
        findings = [
            {
                "cwe": "CWE-862",
                "file": "handlers.go",
                # Only present past the cut, and nothing in the prefix resembles it.
                "code_excerpt": "func DeleteProjectHandler(ctx *Context) {",
                "new_line": 1,
            }
        ]

        with _patch_execute(side_effect=reader.execute):
            await _verify_anchors(bl_writer, findings)

        assert findings[0]["anchor_status"] != bl._ANCHOR_UNVERIFIED, (
            "a quote that IS in the file was reported absent -- the read was truncated"
        )
        assert findings[0]["new_line"] == _TRUE_LINE

    @pytest.mark.asyncio
    async def test_a_non_paginating_executor_is_unaffected(self, bl_writer):
        """`_read_file_fully` is a documented no-op against a server that returns whole files.

        This is what keeps every footer-less fake in this module honest.
        """
        findings = [
            {"file": "container.go", "new_line": 10, "code_excerpt": "upload.Commit()"}
        ]

        with _patch_execute(return_value=_TWO_FUNCS):
            counts = await _verify_anchors(bl_writer, findings)

        assert counts[bl._ANCHOR_VERIFIED] == 1
        assert findings[0]["new_line"] == 10


class TestFormatDisplayMessage:
    """The default DuoBaseTool.format_display_message dumps every arg's str() into the chat-log `content` field with no
    size cap -- unlike tool_info.tool_response, which IS capped at TOOL_RESPONSE_MAX_DISPLAY_MSG.

    `batches`/`batches2`/`findings` here can carry the full inline findings
    blob; this override must never let
    that reach `content`.
    """

    def test_write_report_reports_findings_count_not_content(self, bl_writer):
        args = bl.BlWriteSastReportInput(
            findings=[{"cwe": "CWE-284", "code_excerpt": "y" * 10_000}]
        )
        message = bl_writer.format_display_message(args, None)
        assert message == "Writing SAST report for 1 findings"
        assert "y" * 100 not in message


class TestPartialScanMarking:
    """Only a `target_files` scan is marked `partial_scan`, as with diff-based GitLab Advanced SAST.

    A capped run, or one that lost some units or findings, still ran over the whole repository: it stays a full scan,
    and its coverage records are disclosed in `scan.messages` instead.
    """

    @staticmethod
    async def _report(writer, **kwargs):
        with _patch_execute(return_value="ok") as execute:
            await writer._execute([], **kwargs)
        (write,) = _sent(execute, "runWriteFile")
        return json.loads(write.contents)

    @staticmethod
    def _coverage(emitted, dispatched):
        return {"emitted": emitted, "dispatched": dispatched, "completed": dispatched}

    @pytest.mark.asyncio
    async def test_a_target_files_scan_is_partial(self, bl_writer):
        report = await self._report(
            bl_writer,
            target_files="app/a.rb, app/b.rb",
            review_coverage=self._coverage(2, 2),
        )
        assert report["scan"]["partial_scan"] == {"mode": "differential"}

    @pytest.mark.asyncio
    async def test_a_capped_scan_is_full(self, bl_writer):
        report = await self._report(
            bl_writer,
            review_coverage=self._coverage(200, 150),
            sibling_coverage=json.dumps(self._coverage(200, 150)),
            triage_coverage=self._coverage(80, 50),
        )
        assert "partial_scan" not in report["scan"]

    @pytest.mark.asyncio
    async def test_a_scan_that_lost_units_is_full_and_says_so(self, bl_writer):
        loss = "2 of 10 review units are missing from the results (2 failed)."
        lossy = {"completed": 8, "errored": 2, "unit_noun": "review units"}
        report = await self._report(
            bl_writer, review_coverage={**self._coverage(10, 10), **lossy}
        )
        assert "partial_scan" not in report["scan"]
        assert {"level": "warn", "value": loss} in report["scan"]["messages"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("target_files", [None, "", " , ;"])
    async def test_a_full_uncapped_scan_is_not_partial(self, bl_writer, target_files):
        report = await self._report(
            bl_writer,
            target_files=target_files,
            review_coverage=self._coverage(120, 120),
            sibling_coverage=self._coverage(None, 120),
            triage_coverage=self._coverage(50, 50),
        )
        assert "partial_scan" not in report["scan"]


class TestTrackingSignature:
    SOURCE = """import x

@login_required
@bp.route("/a")
def get_order(order_id):
    row = db.get(order_id)
    return row


def refund(order_id):
    db.update(order_id)
    db.delete(order_id)

TOP = load()
"""
    # The source form of `vulnerabilities[].tracking`, abridged from the SAST report schema 15.2.2:
    # https://gitlab.com/gitlab-org/security-products/security-report-schemas/-/blob/v15.2.2/dist/sast-report-format.json
    TRACKING_SCHEMA = {
        "type": "object",
        "required": ["items"],
        "properties": {
            "type": {"const": "source"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["signatures"],
                    "properties": {
                        "file": {"type": "string"},
                        "start_line": {"type": "number"},
                        "end_line": {"type": "number"},
                        "signatures": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "required": ["algorithm", "value"],
                                "properties": {
                                    "algorithm": {"type": "string"},
                                    "value": {"type": "string"},
                                },
                            },
                        },
                    },
                },
            },
        },
    }

    def _vulns(self, writer, lines, sources=None, status=bl._ANCHOR_VERIFIED):
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/orders.py",
                "new_line": n,
                "body": "b",
                "anchor_status": status,
            }
            for n in lines
        ]
        if sources is None:
            sources = {"app/orders.py": self.SOURCE}
        return _build_report(writer, findings, sources=sources)["vulnerabilities"]

    def _signature(self, vuln):
        return vuln["tracking"]["items"][0]["signatures"][0]["value"]

    @pytest.mark.parametrize("line", [3, 4, 5, 6])
    def test_decorator_def_and_body_quotes_share_one_signature(self, bl_writer, line):
        (vuln,) = self._vulns(bl_writer, [line])
        assert self._signature(vuln) == "app/orders.py|get_order[0]:639"

    def test_same_cwe_bugs_in_one_function_are_numbered_by_line(self, bl_writer):
        vulns = self._vulns(bl_writer, [12, 11])
        assert [self._signature(v) for v in vulns] == [
            "app/orders.py|refund[1]:639",
            "app/orders.py|refund[0]:639",
        ]

    def test_different_functions_differ(self, bl_writer):
        a, b = self._vulns(bl_writer, [6, 11])
        assert self._signature(a) != self._signature(b)

    @pytest.mark.parametrize("line", [14, 99])
    def test_code_outside_any_function_is_module_scope(self, bl_writer, line):
        (vuln,) = self._vulns(bl_writer, [line])
        assert self._signature(vuln) == "app/orders.py|<module>[0]:639"

    @pytest.mark.parametrize("sources", [{}, {"app/orders.py": None}])
    def test_an_unread_file_gets_no_tracking(self, bl_writer, sources):
        (vuln,) = self._vulns(bl_writer, [6], sources)
        assert "tracking" not in vuln

    def test_an_unlocated_quote_gets_no_tracking_and_no_slot(self, bl_writer):
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/orders.py",
                "new_line": n,
                "anchor_status": status,
            }
            for n, status in (
                (11, bl._ANCHOR_UNVERIFIED),
                (12, bl._ANCHOR_VERIFIED),
            )
        ]
        sources = {"app/orders.py": self.SOURCE}
        first, second = _build_report(bl_writer, findings, sources=sources)[
            "vulnerabilities"
        ]
        assert "tracking" not in first
        assert self._signature(second) == "app/orders.py|refund[0]:639"

    def test_findings_on_one_line_are_numbered_by_quote_not_input_order(
        self, bl_writer
    ):
        def _run(order):
            findings = [
                {
                    "cwe": "CWE-639",
                    "file": "app/orders.py",
                    "new_line": 11,
                    "code_excerpt": quote,
                    "anchor_status": bl._ANCHOR_VERIFIED,
                }
                for quote in order
            ]
            vulns = _build_report(
                bl_writer, findings, sources={"app/orders.py": self.SOURCE}
            )["vulnerabilities"]
            return {v["id"]: self._signature(v) for v in vulns}

        quotes = ["db.update(order_id)", "update(order_id)"]
        assert _run(quotes) == _run(list(reversed(quotes)))

    @pytest.mark.asyncio
    async def test_the_written_report_carries_tracking(self, bl_writer):
        def _fake(metadata, action):
            return self.SOURCE if action.HasField("runReadFile") else "ok"

        finding = {
            "cwe": "CWE-639",
            "file": "app/orders.py",
            "new_line": 11,
            "code_excerpt": "db.update(order_id)",
            "body": "b",
        }
        with _patch_execute(side_effect=_fake) as execute:
            await bl_writer._execute(json.dumps([finding]))
        (write,) = _sent(execute, "runWriteFile")
        (vuln,) = json.loads(write.contents)["vulnerabilities"]
        assert self._signature(vuln) == "app/orders.py|refund[0]:639"

    def test_tracking_matches_the_schema(self, bl_writer):
        jsonschema = pytest.importorskip("jsonschema")
        (vuln,) = self._vulns(bl_writer, [6])
        jsonschema.validate(vuln["tracking"], self.TRACKING_SCHEMA)
        assert vuln["tracking"]["items"][0]["signatures"][0]["algorithm"] == (
            "scope_offset"
        )

    @pytest.mark.parametrize(
        "source,line,name",
        [
            ("func (s *Server) Get(w http.ResponseWriter) {\n\tx := 1\n}", 2, "Get"),
            ("export const handler = async (req, res) => {\n  x();\n};", 2, "handler"),
            ("function show($id) {\n  x();\n}", 2, "show"),
            ("  public ResponseEntity<Order> get(Long id) {\n    x();\n  }", 2, "get"),
            ("[Authorize]\npublic IActionResult Get(int id)\n{\n  x();\n}", 1, "Get"),
            ("fun update(id: Long): Order {\n    x()\n}", 2, "update"),
            ("  def destroy\n    x\n  end", 2, "destroy"),
            ("  defp load(id) do\n    x\n  end", 2, "load"),
            ("class C {\n  async remove(req) {\n    x();\n  }\n}", 3, "remove"),
            ("def f():\n    if x(y):\n        return g(y)", 3, "f"),
            ("def f(p):\n    with open(p) as fh:\n        x", 3, "f"),
            ("def f():\n    try:\n        x\n    except Error(y):\n        z", 5, "f"),
            ("func F() {\n\tgo handle(c)\n}", 2, "F"),
            ("function f($a) {\n  foreach ($a as $b) {\n    x();\n  }\n}", 3, "f"),
            ("void f() {\n  synchronized (m) {\n    x();\n  }\n}", 3, "f"),
            ("void F() {\n  lock (m) {\n    x();\n  }\n}", 3, "F"),
            (
                "export const h = async (req: Request, res: Response): Promise<void> => {\n  x();\n};",
                2,
                "h",
            ),
            ("export const h = async (\n  req: Request,\n) => {\n  x();\n};", 4, "h"),
        ],
    )
    def test_the_enclosing_function_per_language(self, source, line, name):
        assert bl._enclosing_function(source, line) == name


class TestPathRepair:
    REAL = "netbox/vpn/graphql/schema.py"
    SOURCE = "class Query:\n    def tunnel(self, info, id):\n        return Tunnel.objects.get(pk=id)\n"
    QUOTE = "return Tunnel.objects.get(pk=id)"

    async def _run(self, writer, listing, files, line=3):
        def _fake(metadata, action):
            if action.HasField("findFiles"):
                return "\n".join(listing)
            return self.SOURCE if action.runReadFile.filepath == self.REAL else ""

        findings = [
            {
                "cwe": "CWE-639",
                "file": file,
                "new_line": line,
                "code_excerpt": self.QUOTE,
            }
            for file in files
        ]
        verifier = bl._AnchorVerifier(writer)
        with _patch_execute(side_effect=_fake) as execute:
            await _verify_anchors(writer, findings, verifier)
        calls = [f.name_pattern for f in _sent(execute, "findFiles")]
        return findings, _collapse_after_reanchor(findings, verifier.cache), calls

    @pytest.mark.asyncio
    async def test_a_dropped_prefix_is_repaired_and_merges_with_its_twin(
        self, bl_writer
    ):
        findings, out, calls = await self._run(
            bl_writer,
            [self.REAL, "netbox/vpn/models.py"],
            [self.REAL, "vpn/graphql/schema.py", "vpn/graphql/schema.py"],
        )
        assert findings[1]["file"] == self.REAL
        assert findings[1]["claimed_file"] == "vpn/graphql/schema.py"
        assert findings[1]["anchor_status"] == bl._ANCHOR_VERIFIED
        assert len(out) == 1
        assert calls == ["schema.py"]

    @pytest.mark.asyncio
    async def test_an_ambiguous_basename_is_left_alone(self, bl_writer):
        other = "netbox/other/vpn/graphql/schema.py"
        findings, _, _ = await self._run(
            bl_writer, [self.REAL, other], ["vpn/graphql/schema.py"]
        )
        assert findings[0]["file"] == "vpn/graphql/schema.py"
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED

    @pytest.mark.asyncio
    async def test_no_match_is_left_alone(self, bl_writer):
        findings, _, _ = await self._run(
            bl_writer, ["netbox/vpn/models.py"], ["vpn/x.py"]
        )
        assert findings[0]["file"] == "vpn/x.py"
        assert "claimed_file" not in findings[0]
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED

    @pytest.mark.asyncio
    async def test_a_failed_lookup_is_left_alone(self, bl_writer):
        def _fake(metadata, action):
            if action.HasField("findFiles"):
                raise RuntimeError("no listing")
            return ""

        findings = [{"cwe": "CWE-639", "file": "vpn/x.py", "code_excerpt": "x()"}]
        with _patch_execute(side_effect=_fake):
            await _verify_anchors(bl_writer, findings)
        assert findings[0]["file"] == "vpn/x.py"
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "listing",
        [
            ["[... output truncated: 60000 bytes ...]", "x/vpn/graphql/schema.py"],
            [
                "Maximum allowed size exceeded. Showing a sample.",
                "/vpn/graphql/schema.py",
            ],
        ],
    )
    async def test_a_truncated_listing_is_left_alone(self, bl_writer, listing):
        findings, _, _ = await self._run(bl_writer, listing, ["vpn/graphql/schema.py"])
        assert findings[0]["file"] == "vpn/graphql/schema.py"
        assert findings[0]["anchor_status"] == bl._ANCHOR_UNVERIFIED

    @pytest.mark.asyncio
    async def test_an_exit_code_header_is_ignored(self, bl_writer):
        findings, _, _ = await self._run(
            bl_writer, ["Exit code: 0", self.REAL], ["vpn/graphql/schema.py"]
        )
        assert findings[0]["file"] == self.REAL

    @pytest.mark.asyncio
    async def test_an_unreadable_match_is_not_used(self, bl_writer):
        other = "netbox/old/vpn/graphql/schema.py"
        findings, _, _ = await self._run(bl_writer, [other], ["vpn/graphql/schema.py"])
        assert findings[0]["file"] == "vpn/graphql/schema.py"
        assert "claimed_file" not in findings[0]

    @pytest.mark.asyncio
    async def test_lookups_stop_at_the_cap(self, bl_writer):
        with patch.object(bl, "_MAX_PATH_LOOKUPS", 0):
            findings, _, calls = await self._run(
                bl_writer, [self.REAL], ["vpn/graphql/schema.py"]
            )
        assert calls == []
        assert findings[0]["file"] == "vpn/graphql/schema.py"

    @pytest.mark.asyncio
    async def test_the_report_records_the_claimed_path(self, bl_writer):
        _, out, _ = await self._run(bl_writer, [self.REAL], ["vpn/graphql/schema.py"])
        (vuln,) = _build_report(bl_writer, out)["vulnerabilities"]
        (audit,) = _audit(bl_writer, out)
        assert audit[bl._ANCHOR_CLAIMED_FILE_DETAIL_KEY] == "vpn/graphql/schema.py"
        assert vuln["location"]["file"] == self.REAL

    @pytest.mark.asyncio
    async def test_a_repaired_path_keeps_its_line_correction(self, bl_writer):
        """A finding that needs both a path repair and a line correction keeps both."""
        _, out, _ = await self._run(
            bl_writer, [self.REAL], ["vpn/graphql/schema.py"], line=1
        )
        (vuln,) = _build_report(bl_writer, out)["vulnerabilities"]
        (audit,) = _audit(bl_writer, out)
        assert vuln["location"]["file"] == self.REAL
        assert vuln["location"]["start_line"] == 3
        assert audit[bl._ANCHOR_DETAIL_KEY] == bl._ANCHOR_CORRECTED
        assert audit[bl._ANCHOR_CLAIMED_DETAIL_KEY] == "1"
        assert audit[bl._ANCHOR_CLAIMED_FILE_DETAIL_KEY] == "vpn/graphql/schema.py"


class TestExecuteOwnsTheAnchorCache:
    @pytest.mark.asyncio
    async def test_files_read_before_a_raise_still_reach_the_collapse(self, bl_writer):
        """``_execute`` hands the files read before the pass raised to ``_collapse_after_reanchor``."""
        findings = [
            {"file": "a.rb", "new_line": 1, "code_excerpt": "Record.find"},
            {"file": "b.rb", "new_line": 1, "code_excerpt": "Record.find"},
        ]
        real_mark = bl._mark_anchor
        marks: list = []

        def _mark_then_boom(f, *args):
            # The first finding is marked; the second raises past ``check``'s guard.
            marks.append(f.file)
            if f.file == "b.rb":
                raise RuntimeError("boom")
            return real_mark(f, *args)

        async def _fake(metadata, action):
            if action.HasField("runReadFile"):
                return "Record.find(params[:id])"
            return "ok"

        with (
            _patch_execute(side_effect=_fake),
            patch.object(bl, "_mark_anchor", side_effect=_mark_then_boom),
            patch.object(
                bl, "_collapse_after_reanchor", wraps=bl._collapse_after_reanchor
            ) as collapse,
        ):
            out = await bl_writer._execute(findings)
        assert "Wrote 2 vulnerabilities" in out
        assert marks[0] == "a.rb" and "b.rb" in marks
        assert collapse.call_args.args[1] == {
            "a.rb": "Record.find(params[:id])",
            "b.rb": "Record.find(params[:id])",
        }

    @pytest.mark.asyncio
    async def test_a_malformed_project_rule_does_not_fail_the_report(self):
        """A bad exclusion rule fails the verifier's construction: the report is still written, anchors stay claims."""
        writer = BlWriteSastReport(
            metadata={"outbox": object(), "project": {"exclusion_rules": [None]}}
        )
        findings = [
            {"file": "a.rb", "new_line": 1, "code_excerpt": "Record.find"},
        ]

        written: dict = {}

        async def _fake(metadata, action):
            if action.HasField("runWriteFile"):
                written["contents"] = action.runWriteFile.contents
            return "ok"

        with _patch_execute(side_effect=_fake):
            out = await writer._execute(findings)
        assert "Wrote 1 vulnerabilities" in out
        (vuln,) = json.loads(written["contents"])["vulnerabilities"]
        assert vuln["description"].endswith(bl.UNVERIFIED_LINE_NOTE)


class TestCodeFlowMerge:
    """Two reports of one missing check, one anchored on the route and one in the handler, end at one sink."""

    pytestmark = pytest.mark.asyncio

    ROUTES = 'router.post("/orders/:id/refund", refund)\n'
    ORDERS = """function refund(req) {
    const order = Order.find(req.params.id)
    order.refund()
}
"""
    # The code_flows detail as the SAST report schema 15.2.2 defines it, abridged:
    # https://gitlab.com/gitlab-org/security-products/security-report-schemas/-/blob/v15.2.2/dist/sast-report-format.json
    NODE_SCHEMA = {
        "type": "object",
        "required": ["file_location", "node_type"],
        "properties": {
            "type": {"const": "code-flow-node"},
            "node_type": {"enum": ["source", "sink", "propagation"]},
            "file_location": {
                "type": "object",
                "required": ["type", "file_name", "line_start"],
                "properties": {
                    "type": {"const": "file-location"},
                    "file_name": {"type": "string", "minLength": 1},
                    "line_start": {"type": "integer", "minimum": 1},
                },
            },
        },
    }
    DETAILS_SCHEMA = {
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "required": ["name", "type", "items"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "type": {"const": "code-flows"},
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 10,
                    "items": {"type": "array", "minItems": 1, "items": NODE_SCHEMA},
                },
            },
        },
    }

    QUERIES = "db.query(order.id)\n"

    @pytest.fixture(autouse=True)
    def _bind_fixture(self, bl_writer):
        self.writer = bl_writer

    async def _write(self, monkeypatch, findings, **extra_files):
        files = {
            "routes.js": self.ROUTES,
            "orders.js": self.ORDERS,
            "queries.js": self.QUERIES,
            **extra_files,
        }
        writes = {}

        async def _fake(metadata, action):
            if action.HasField("runReadFile"):
                return files.get(action.runReadFile.filepath, "")
            if action.HasField("runWriteFile"):
                writes["contents"] = action.runWriteFile.contents
            return "ok"

        monkeypatch.setattr(bl, "_execute_action", _fake)
        await self.writer._execute(json.dumps(findings))
        return json.loads(writes["contents"])["vulnerabilities"]

    def _findings(self, sink="order.refund()", fix="order.refund()"):
        route = {"file": "routes.js", "line": 1, "code_excerpt": self.ROUTES.strip()}
        handler = {
            "file": "orders.js",
            "line": 1,
            "code_excerpt": "function refund(req) {",
        }
        sink_step = {"file": "orders.js", "line": 3, "code_excerpt": sink}
        fix_line = {"file": "orders.js", "line": 3, "code_excerpt": fix}
        findings = [
            {
                "cwe": "CWE-639",
                "file": "routes.js",
                "new_line": 1,
                "code_excerpt": self.ROUTES.strip(),
                "body": "The refund route has no authorization.",
                "severity": "High",
                "flow": [route, sink_step],
            },
            {
                "cwe": "CWE-862",
                "file": "orders.js",
                "new_line": 2,
                "code_excerpt": "const order = Order.find(req.params.id)",
                "body": "Any user can refund another user's order.",
                "severity": "Critical",
                "flow": [handler, sink_step],
            },
        ]
        for f in findings:
            f["fix_line"] = fix_line
            f["verdict"] = "KEEP"
        return findings

    async def test_one_vulnerability_carries_both_flows(self, monkeypatch):
        (vuln,) = await self._write(monkeypatch, self._findings())

        assert vuln["severity"] == "Critical"
        flows = vuln["details"]["code_flows"]
        assert [
            [n["file_location"]["file_name"] for n in f] for f in flows["items"]
        ] == [
            ["orders.js", "orders.js"],
            ["routes.js", "orders.js"],
        ]
        jsonschema = pytest.importorskip("jsonschema")
        jsonschema.validate(vuln["details"], self.DETAILS_SCHEMA)

    async def test_the_tracking_signature_is_taken_at_the_sink(self, monkeypatch):
        (vuln,) = await self._write(monkeypatch, self._findings())

        (item,) = vuln["tracking"]["items"]
        assert item["signatures"][0]["value"] == "orders.js|refund[0]:862"
        assert (item["file"], item["start_line"]) == ("orders.js", 3)
        assert vuln["location"] == {"file": "orders.js", "start_line": 2}

    async def test_the_higher_severity_survives_whatever_its_place(self, monkeypatch):
        findings = self._findings()
        findings[0]["severity"], findings[1]["severity"] = "CRITICAL", "low"

        (vuln,) = await self._write(monkeypatch, findings)

        assert vuln["severity"] == "Critical"
        assert vuln["location"] == {"file": "routes.js", "start_line": 1}

    async def test_a_folded_report_is_tracked_at_the_sink_whichever_severity_wins(
        self, monkeypatch
    ):
        tracked = []
        for flowless_severity, flow_severity in (("Critical", "Low"), ("Low", "High")):
            route, handler = self._findings()
            handler["flow"][0] = route["flow"][0]
            handler["severity"] = flow_severity
            flowless = {k: v for k, v in route.items() if k != "flow"}
            flowless["severity"] = flowless_severity

            (vuln,) = await self._write(monkeypatch, [handler, flowless])

            (item,) = vuln["tracking"]["items"]
            tracked.append((item["file"], item["start_line"]))
        assert tracked == [("orders.js", 3)] * 2

    async def test_a_flowless_report_of_the_route_folds_into_the_flow_from_it(
        self, monkeypatch
    ):
        route, handler = self._findings()
        handler["flow"][0] = route["flow"][0]
        flowless = {k: v for k, v in route.items() if k != "flow"}
        flowless["cwe"] = "CWE-285"

        (vuln,) = await self._write(monkeypatch, [handler, flowless])

        assert vuln["severity"] == "Critical"
        assert vuln["location"] == {"file": "orders.js", "start_line": 2}
        (flow,) = vuln["details"]["code_flows"]["items"]
        assert [n["file_location"]["file_name"] for n in flow] == [
            "routes.js",
            "orders.js",
        ]

    async def test_a_higher_severity_flowless_report_survives_and_keeps_the_flow(
        self, monkeypatch
    ):
        route, handler = self._findings()
        handler["flow"][0] = route["flow"][0]
        handler["severity"] = "low"
        flowless = {k: v for k, v in route.items() if k != "flow"}
        flowless["cwe"] = "CWE-285"
        flowless["severity"] = "CRITICAL"

        (vuln,) = await self._write(monkeypatch, [handler, flowless])

        assert vuln["severity"] == "Critical"
        assert vuln["location"] == {"file": "routes.js", "start_line": 1}
        (flow,) = vuln["details"]["code_flows"]["items"]
        assert len(flow) == 2

    @pytest.mark.parametrize("reverse", [False, True])
    async def test_unmerged_findings_at_one_sink_are_numbered_by_anchor_line(
        self, monkeypatch, reverse
    ):
        """Same sink, function, CWE and anchor quote: only the anchor line tells them apart, not the output order."""
        handler = (
            "function refund(req) {\n  audit(req)\n  const order = Order.find(req.id)\n  order.refund()\n"
            "  a = 1\n  b = 2\n  c = 3\n  audit(req)\n}\n"
        )
        sink = {"file": "audit.js", "line": 4, "code_excerpt": "order.refund()"}
        findings = [
            {
                "cwe": "CWE-862",
                "file": "audit.js",
                "new_line": line,
                "code_excerpt": "audit(req)",
                "body": f"Missing check {line}.",
                "flow": [sink],
            }
            for line in (2, 8)
        ]

        vulns = await self._write(
            monkeypatch,
            findings[::-1] if reverse else findings,
            **{"audit.js": handler},
        )

        assert {
            v["location"]["start_line"]: v["tracking"]["items"][0]["signatures"][0][
                "value"
            ]
            for v in vulns
        } == {2: "audit.js|refund[0]:862", 8: "audit.js|refund[1]:862"}

    async def test_a_fix_line_off_one_flow_merges_when_other_has_it(self, monkeypatch):
        """The query line is the handler's anchor, off the route's flow: the handler vouches for it."""
        (vuln,) = await self._write(
            monkeypatch, self._findings(fix="Order.find(req.params.id)")
        )

        assert len(vuln["details"]["code_flows"]["items"]) == 2

    @pytest.mark.parametrize("reverse", [False, True])
    async def test_a_fix_line_in_a_file_only_the_other_flow_reads_merges_in_either_order(
        self, monkeypatch, reverse
    ):
        """The route's finding cites a query file neither its anchor nor its flow reads; the handler's flow has it."""
        findings = self._findings(fix="db.query(order.id)")
        step = {"file": "queries.js", "line": 1, "code_excerpt": "db.query(order.id)"}
        findings[1]["flow"].insert(1, step)
        for f in findings:
            f["fix_line"] = {**step}

        (vuln,) = await self._write(
            monkeypatch, findings[::-1] if reverse else findings
        )

        assert len(vuln["details"]["code_flows"]["items"]) == 2

    @pytest.mark.parametrize(
        ("fix", "spoil"),
        [
            ("order.refund()", lambda f, i: i == 1 and f.pop("fix_line")),
            ("order.refund()", lambda f, i: i == 1 and f.pop("verdict")),
            ("order.destroy()", lambda f, i: None),
            ("order.destroy()", lambda f, i: f.update(fix_line_located={"line": 3})),
        ],
        ids=["no-fix-line", "skipped-triage", "unconfirmed", "model-written-located"],
    )
    async def test_a_fix_line_that_is_missing_untriaged_or_unconfirmed_keeps_both(
        self, monkeypatch, fix, spoil
    ):
        findings = self._findings(fix=fix)
        for i, f in enumerate(findings):
            spoil(f, i)

        assert len(await self._write(monkeypatch, findings)) == 2

    async def test_an_unlocated_sink_keeps_both_and_emits_no_flow(self, monkeypatch):
        vulns = await self._write(monkeypatch, self._findings(sink="order.destroy()"))

        assert len(vulns) == 2
        assert all("details" not in v for v in vulns)


class TestCollapseAfterReanchorLogging:
    """Every merge the post-reanchor collapse makes logs who survived, who it absorbed, and why."""

    ORDERS_PY = TestOverlappingSpanMerge.ORDERS_PY

    @staticmethod
    def _groups(logs):
        return [e for e in logs if e["event"] == "bl_collapse_after_reanchor group"]

    @pytest.fixture(autouse=True)
    def _bind_fixture(self, bl_writer):
        self.writer = bl_writer

    async def _verified(self, findings, content):
        verifier = bl._AnchorVerifier(self.writer)
        with _patch_execute(return_value=content):
            await _verify_anchors(self.writer, findings, verifier)
        return verifier.cache

    @pytest.mark.asyncio
    async def test_an_exact_key_merge_names_both_findings(self):
        content = "a\nb\nc\ntoken = params[:token]\n"
        findings = [
            {
                "cwe": "CWE-862",
                "file": "oauth.rb",
                "new_line": claimed,
                "code_excerpt": "token = params[:token]",
                "title": f"Revoke without client auth {claimed}",
            }
            for claimed in (196, 379)
        ]
        contents = await self._verified(findings, content)
        with capture_logs() as logs:
            out = _collapse_after_reanchor(findings, contents)
        assert len(out) == 1
        [group] = self._groups(logs)
        assert group["reason"] == "exact_key"
        assert group["survivor_title"] == "Revoke without client auth 196"
        assert group["survivor_cwe"] == "862"
        assert group["survivor_site"] == "oauth.rb:4"
        assert group["merged_titles"] == ["Revoke without client auth 379"]
        assert group["merged_cwes"] == ["862"]
        assert group["merged_sites"] == ["oauth.rb:4"]

    @staticmethod
    def _report(title, line, excerpt, **extra):
        return {
            "cwe": "CWE-862",
            "file": "oauth.rb",
            "new_line": line,
            "code_excerpt": excerpt,
            "title": title,
            **extra,
        }

    def test_an_exact_key_merge_led_by_a_known_finding_names_what_it_absorbed(self):
        plain = self._report("plain copy", 4, "a(x)")
        known = self._report("known copy", 5, "a(x)", _known={"id": "K1"})
        later = self._report("later copy", 6, "a(x)")
        with capture_logs() as logs:
            out = _collapse_after_reanchor([plain, known, later])
        assert [f["title"] for f in out] == ["known copy"]
        [group] = self._groups(logs)
        assert group["reason"] == "exact_key"
        assert group["survivor_title"] == "known copy"
        assert group["survivor_site"] == "oauth.rb:5"
        assert group["merged_titles"] == ["plain copy", "later copy"]
        assert group["merged_cwes"] == ["862", "862"]
        assert group["merged_sites"] == ["oauth.rb:4", "oauth.rb:6"]

    def test_a_contained_merge_led_by_a_known_finding_names_its_host_and_later_quote(
        self,
    ):
        host = self._report("host quote", 4, "a\nb\nc")
        known = self._report("known quote", 5, "a", _known={"id": "K1"})
        later = self._report("later quote", 6, "b")
        with capture_logs() as logs:
            out = _collapse_after_reanchor([host, known, later])
        assert [f["title"] for f in out] == ["known quote"]
        [group] = self._groups(logs)
        assert group["reason"] == "contained_excerpt"
        assert group["survivor_title"] == "known quote"
        assert group["survivor_site"] == "oauth.rb:5"
        assert group["merged_titles"] == ["host quote", "later quote"]
        assert group["merged_cwes"] == ["862", "862"]
        assert group["merged_sites"] == ["oauth.rb:4", "oauth.rb:6"]

    @pytest.mark.asyncio
    async def test_a_contained_excerpt_merge_names_the_fuller_quote_as_survivor(self):
        content = 'def revoke(conn, params) do\n  token = params["token"]\nend\n'
        findings = [
            {
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 120,
                "code_excerpt": 'def revoke(conn, params) do\n  token = params["token"]',
                "title": "short quote",
            },
            {
                "cwe": "CWE-862",
                "file": "oauth.ex",
                "new_line": 260,
                "code_excerpt": 'def revoke(conn, params) do\n  token = params["token"]\nend',
                "title": "full quote",
            },
        ]
        contents = await self._verified(findings, content)
        with capture_logs() as logs:
            out = _collapse_after_reanchor(findings, contents)
        assert len(out) == 1
        [group] = self._groups(logs)
        assert group["reason"] == "contained_excerpt"
        assert group["survivor_title"] == "full quote"
        assert group["merged_titles"] == ["short quote"]
        assert group["merged_sites"] == ["oauth.ex:1"]

    @pytest.mark.asyncio
    async def test_an_overlapping_span_merge_names_both_quotes(self):
        lines = self.ORDERS_PY.splitlines()
        findings = [
            {
                "cwe": "CWE-639",
                "file": "app/orders.py",
                "new_line": start,
                "code_excerpt": "\n".join(lines[start - 1 : end]),
                "title": f"refund at {start}",
            }
            for start, end in ((17, 20), (20, 20))
        ]
        contents = await self._verified(findings, self.ORDERS_PY)
        with capture_logs() as logs:
            out = _collapse_after_reanchor(findings, contents)
        assert len(out) == 1
        [group] = self._groups(logs)
        assert group["reason"] == "overlapping_span"
        assert group["survivor_title"] == "refund at 17"
        assert group["survivor_site"] == "app/orders.py:17"
        assert group["merged_titles"] == ["refund at 20"]
        assert group["merged_cwes"] == ["639"]
        assert group["merged_sites"] == ["app/orders.py:20"]

    @pytest.mark.asyncio
    async def test_no_merge_logs_no_group_and_no_line_carries_source(self):
        content = "activate(user)\ndeactivate(user)\n"
        findings = [
            {
                "cwe": "CWE-862",
                "file": "admin.ex",
                "new_line": 1,
                "code_excerpt": "activate(user)",
                "title": "a",
            },
            {
                "cwe": "CWE-862",
                "file": "admin.ex",
                "new_line": 2,
                "code_excerpt": "deactivate(user)",
                "title": "b",
            },
        ]
        contents = await self._verified(findings, content)
        with capture_logs() as logs:
            out = _collapse_after_reanchor(findings, contents)
        assert len(out) == 2
        assert not self._groups(logs)
        assert "activate(user)" not in repr(logs)
