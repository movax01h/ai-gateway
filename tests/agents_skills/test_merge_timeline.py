"""Tests for .agents/skills/dws-session-logs/scripts/merge_timeline.py."""

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).parents[2]
    / ".agents/skills/dws-session-logs/scripts/merge_timeline.py"
)
_spec = importlib.util.spec_from_file_location("merge_timeline", SCRIPT)
assert _spec and _spec.loader
merge_timeline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = merge_timeline  # dataclasses resolves the module by name
_spec.loader.exec_module(merge_timeline)


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


class TestParseTs:
    def test_iso_with_zone(self):
        ts = merge_timeline.parse_ts("2026-10-06T02:11:39.403634Z")
        assert ts == datetime(2026, 10, 6, 2, 11, 39, 403634, tzinfo=timezone.utc)

    def test_nanoseconds_are_truncated(self):
        ts = merge_timeline.parse_ts("2026-10-06T02:11:39.403634789Z")
        assert ts == datetime(2026, 10, 6, 2, 11, 39, 403634, tzinfo=timezone.utc)

    def test_zone_less_time_is_utc(self):
        ts = merge_timeline.parse_ts("2026-10-06T02:11:49.742")
        assert ts == datetime(2026, 10, 6, 2, 11, 49, 742000, tzinfo=timezone.utc)

    def test_console_csv_quote_prefix_is_stripped(self):
        ts = merge_timeline.parse_ts("'2026-10-06T02:11:39.403634Z")
        assert ts == datetime(2026, 10, 6, 2, 11, 39, 403634, tzinfo=timezone.utc)

    def test_kibana_display_format_is_utc(self):
        ts = merge_timeline.parse_ts("Oct 6, 2026 @ 02:11:49.746")
        assert ts == datetime(2026, 10, 6, 2, 11, 49, 746000, tzinfo=timezone.utc)

    @pytest.mark.parametrize("value", [None, "", "-", "not a time", 123])
    def test_invalid_returns_none(self, value):
        assert merge_timeline.parse_ts(value) is None


class TestFirst:
    def test_skips_empty_and_dash(self):
        doc = {"a": "", "b": "-", "c": "value"}
        assert merge_timeline.first(doc, "a", "b", "c") == "value"

    def test_reads_flat_dotted_keys_and_nested_dicts(self):
        assert merge_timeline.first({"json.time": "x"}, "json.time") == "x"
        assert merge_timeline.first({"json": {"time": "y"}}, "json.time") == "y"

    def test_missing_returns_none(self):
        assert merge_timeline.first({}, "a", "b") is None


class TestLoadJsonDocs:
    def test_json_array(self, tmp_path):
        path = tmp_path / "docs.json"
        path.write_text(json.dumps([{"a": 1}, {"a": 2}]))
        assert merge_timeline.load_json_docs(path) == [{"a": 1}, {"a": 2}]

    def test_ndjson(self, tmp_path):
        path = tmp_path / "docs.ndjson"
        path.write_text('{"a": 1}\n{"a": 2}\n')
        assert merge_timeline.load_json_docs(path) == [{"a": 1}, {"a": 2}]

    def test_search_response_unwraps_source(self, tmp_path):
        path = tmp_path / "search.json"
        path.write_text(json.dumps({"hits": {"hits": [{"_source": {"a": 1}}]}}))
        assert merge_timeline.load_json_docs(path) == [{"a": 1}]

    def test_csv_drops_empty_cells_and_strips_identifier_quotes(self, tmp_path):
        path = _write_csv(
            tmp_path / "export.csv",
            ["timestamp", "json.correlation_id", "json.message", "json.error"],
            [["'2026-10-06T02:11:39Z", "'abc-YYZ", "'quoted message", ""]],
        )
        assert merge_timeline.load_json_docs(path) == [
            {
                "timestamp": "2026-10-06T02:11:39Z",
                "json.correlation_id": "abc-YYZ",
                "json.message": "'quoted message",
            }
        ]

    def test_empty_csv(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("")
        assert merge_timeline.load_json_docs(path) == []

    def test_invalid_ndjson_line_names_file_and_line(self, tmp_path):
        path = tmp_path / "rails.ndjson"
        path.write_text('{"a": 1}\nwarning: secret-ish text\n')
        with pytest.raises(merge_timeline.InputError) as error:
            merge_timeline.load_json_docs(path)
        assert str(error.value).startswith(f"{path}:2: not valid JSON")
        assert "secret-ish" not in str(error.value)

    def test_missing_file(self, tmp_path):
        with pytest.raises(merge_timeline.InputError, match="missing.json"):
            merge_timeline.load_json_docs(tmp_path / "missing.json")


class TestDwsEvents:
    def test_parses_gcloud_entry(self, tmp_path):
        path = tmp_path / "dws.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "timestamp": "2026-10-06T02:11:39.4Z",
                        "jsonPayload": {
                            "event": "Starting",
                            "level": "warning",
                            "correlation_id": "abc-YYZ",
                        },
                    }
                ]
            )
        )
        (event,) = merge_timeline.dws_events(path)
        assert (event.source, event.level, event.message) == (
            "dws",
            "warning",
            "Starting",
        )
        assert event.correlation_id == "abc-YYZ"

    def test_appends_exception_and_skips_missing_timestamp(self, tmp_path):
        path = tmp_path / "dws.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "timestamp": "2026-10-06T02:11:39Z",
                        "jsonPayload": {"message": "boom", "exception": "Trace"},
                    },
                    {"jsonPayload": {"message": "no time"}},
                ]
            )
        )
        events = list(merge_timeline.dws_events(path))
        assert [event.message for event in events] == ["boom\nTrace"]

    def test_message_and_exception_are_redacted_without_cap(self, tmp_path):
        path = tmp_path / "dws.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "timestamp": "2026-10-06T02:11:39Z",
                        "jsonPayload": {
                            "message": "user a@b.com",
                            "exception": "Trace " + "x " * 200 + "glpat-abc123",
                        },
                    }
                ]
            )
        )
        (event,) = merge_timeline.dws_events(path)
        assert "a@b.com" not in event.message and "glpat-" not in event.message
        assert event.message.endswith("<token>")


class TestKibanaEvents:
    def test_rails_csv_row(self, tmp_path):
        path = _write_csv(
            tmp_path / "rails.csv",
            [
                "json.time",
                "json.severity",
                "json.method",
                "json.path",
                "json.status",
                "json.correlation_id",
            ],
            [["2026-10-06T02:11:49.742", "INFO", "POST", "/api/v4/mcp", "200", "abc"]],
        )
        (event,) = merge_timeline.kibana_events("rails", path)
        assert event.source == "rails"
        assert event.level == "info"
        assert event.message == "POST /api/v4/mcp 200"
        assert event.timestamp.tzinfo is not None

    def test_workhorse_row_falls_back_to_msg(self, tmp_path):
        path = _write_csv(
            tmp_path / "workhorse.csv",
            ["json.time", "json.level", "json.method", "json.uri", "json.msg"],
            [["Oct 6, 2026 @ 02:11:49.746", "info", "GET", "/ws", "closed"]],
        )
        (event,) = merge_timeline.kibana_events("workhorse", path)
        assert event.message == "GET /ws closed"

    def test_dash_placeholders_are_ignored(self, tmp_path):
        path = _write_csv(
            tmp_path / "rails.csv",
            ["json.time", "json.severity", "json.method", "json.path"],
            [["2026-10-06T02:11:49.742", "-", "-", "/x"]],
        )
        (event,) = merge_timeline.kibana_events("rails", path)
        assert event.level == "info"
        assert event.message == "/x"

    def test_row_without_timestamp_is_skipped(self, tmp_path):
        path = _write_csv(tmp_path / "rails.csv", ["json.method"], [["GET"]])
        assert not list(merge_timeline.kibana_events("rails", path))


class TestKibanaLevels:
    def _event(self, tmp_path, header, row):
        path = _write_csv(tmp_path / "k.csv", header, [row])
        (event,) = merge_timeline.kibana_events("rails", path)
        return event

    @pytest.mark.parametrize("severity", ["INFO", ""], ids=["info", "missing"])
    def test_rails_5xx_is_error(self, tmp_path, severity):
        event = self._event(
            tmp_path,
            ["json.time", "json.severity", "json.method", "json.status"],
            ["2026-10-06T02:11:49.742", severity, "PATCH", "500"],
        )
        assert event.level == "error"

    def test_4xx_is_warning_and_keeps_higher_severity(self, tmp_path):
        warn = self._event(
            tmp_path,
            ["json.time", "json.level", "json.status"],
            ["2026-10-06T02:11:49.742", "info", "499"],
        )
        err = self._event(
            tmp_path,
            ["json.time", "json.level", "json.status"],
            ["2026-10-06T02:11:49.742", "error", "404"],
        )
        assert (warn.level, err.level) == ("warning", "error")

    def test_status_code_field_and_timing(self, tmp_path):
        event = self._event(
            tmp_path,
            [
                "json.time",
                "json.msg",
                "json.status_code",
                "json.duration_s",
                "json.action_error",
            ],
            [
                "2026-10-06T02:11:49.742",
                "Handled action",
                "499",
                "60.1",
                "dispatch: EOF",
            ],
        )
        assert event.level == "warning"
        assert (
            event.message
            == "499 duration_s=60.1 action_error=dispatch: EOF Handled action"
        )

    def test_blank_placeholder_is_ignored(self, tmp_path):
        event = self._event(
            tmp_path,
            ["json.time", "json.method", "json.uri", "json.msg"],
            ["2026-10-06T02:11:49.742", "PATCH", "(blank)", "badgateway"],
        )
        assert event.message == "PATCH badgateway"


class TestRender:
    def test_continuation_lines_are_indented(self):
        event = merge_timeline.Event(
            timestamp=merge_timeline.parse_ts("2026-10-06T02:11:49Z"),
            source="dws",
            level="error",
            message="boom\nTraceback\nValueError",
        )
        lines = list(merge_timeline.render([event], "text"))
        assert len(lines) == 1
        assert lines[0].splitlines()[1:] == ["    Traceback", "    ValueError"]


class TestRedact:
    def test_strips_query_string(self):
        assert (
            merge_timeline.redact("GET /api/v4/x?private_token=abc&a=1 200")
            == "GET /api/v4/x?<query> 200"
        )

    def test_masks_email_ip_token(self):
        out = merge_timeline.redact("a@b.com from 10.1.2.3 glpat-abcDEF123 ok")
        assert out == "<email> from <ip> <token> ok"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Authorization: Bearer abc.def123", "Authorization: Bearer <token>"),
            ("Basic dXNlcjpwYXNz=", "Basic <token>"),
            ("password=hunter2 next", "password=<redacted> next"),
            ("GITLAB_TOKEN=abc", "GITLAB_TOKEN=<redacted>"),
            ('{"client_secret": "s3"}', '{"client_secret": "<redacted>"}'),
            ("jwt eyJhbGciOi.eyJzdWIi.sig_x-y ok", "jwt <token> ok"),
            ("listen [::1]:8080 via fe80::1", "listen [<ip>]:8080 via <ip>"),
            (
                "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----\nend",
                "<private-key>\nend",
            ),
        ],
    )
    def test_masks_secret_shapes(self, text, expected):
        assert merge_timeline.redact(text, limit=None) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "max_tokens=4096 input_tokens: 12",
            "Ai::DuoWorkflows::Workflow std::string",
            "at 13:25:00",
            "token limit exceeded",
            "Token has expired",
            "Basic authentication failed",
            "basic auth failed",
        ],
    )
    def test_keeps_lookalikes(self, text):
        assert merge_timeline.redact(text, limit=None) == text

    def test_caps_length(self):
        assert (
            len(merge_timeline.redact("x " * 500)) == merge_timeline.MAX_KIBANA_TEXT + 3
        )

    def test_kibana_events_are_redacted(self, tmp_path):
        path = _write_csv(
            tmp_path / "r.csv",
            ["json.time", "json.severity", "json.path", "json.message"],
            [
                [
                    "2026-10-06T02:11:49.742",
                    "INFO",
                    "/p?u=bob",
                    "user bob@x.org at 10.0.0.1",
                ]
            ],
        )
        (event,) = merge_timeline.kibana_events("rails", path)
        assert "bob" not in event.message and "10.0.0.1" not in event.message


class TestJobTraceEvents:
    def test_parses_levels_and_strips_noise(self, tmp_path):
        path = tmp_path / "job-1.log"
        path.write_text(
            "2026-10-06T02:11:39.1Z 00O \x1b[32mall good\x1b[0m\n"
            "2026-10-06T02:11:40.1Z 00E ERROR: Job failed\n"
            "2026-10-06T02:11:41.1Z 00O WARNING: slow\n"
            "2026-10-06T02:11:42.1Z 00O section_start:1:step\n"
            "plain line without timestamp\n"
        )
        events = list(merge_timeline.job_trace_events(path))
        assert [(event.level, event.message) for event in events] == [
            ("info", "all good"),
            ("error", "ERROR: Job failed"),
            ("warning", "WARNING: slow"),
        ]
        assert events[0].source == "ci:job-1"

    def test_parses_continuation_lines(self, tmp_path):
        path = tmp_path / "job-1.log"
        path.write_text(
            '2026-10-06T02:11:39.1Z 00O+Preparing the "docker" executor\n'
            "2026-10-06T02:11:40.1Z 00E+ERROR: Job failed\n"
        )
        events = list(merge_timeline.job_trace_events(path))
        assert [(event.level, event.message) for event in events] == [
            ("info", 'Preparing the "docker" executor'),
            ("error", "ERROR: Job failed"),
        ]

    def test_keeps_text_after_carriage_return(self, tmp_path):
        path = tmp_path / "job-1.log"
        path.write_text(
            "2026-10-06T02:11:39.1Z 00O section_start:1:step\r"
            "\x1b[0K\x1b[32;1m$ make test\x1b[0;m\n"
            "2026-10-06T02:11:40.1Z 00O Downloading 10%\rDownloading 100%\r\n"
        )
        events = list(merge_timeline.job_trace_events(path))
        assert [event.message for event in events] == [
            "$ make test",
            "Downloading 100%",
        ]

    def test_multiline_private_key_becomes_one_event(self, tmp_path):
        path = tmp_path / "job-1.log"
        path.write_text(
            "2026-10-06T02:11:39.1Z 00O -----BEGIN OPENSSH PRIVATE KEY-----\n"
            "2026-10-06T02:11:39.2Z 00O b3BlbnNzaC1rZXktdjEAAAA\n"
            "2026-10-06T02:11:39.3Z 00O -----END OPENSSH PRIVATE KEY-----\n"
            "2026-10-06T02:11:40.1Z 00O after\n"
        )
        events = list(merge_timeline.job_trace_events(path))
        assert [event.message for event in events] == ["<private-key>", "after"]

    def test_lines_are_redacted(self, tmp_path):
        path = tmp_path / "job-1.log"
        path.write_text(
            "2026-10-06T02:11:39.1Z 00O clone https://x.com/r.git?token=abc from 10.0.0.1\n"
        )
        (event,) = merge_timeline.job_trace_events(path)
        assert event.message == "clone https://x.com/r.git?<query> from <ip>"

    def test_missing_file(self, tmp_path):
        with pytest.raises(merge_timeline.InputError, match="job-9.log"):
            list(merge_timeline.job_trace_events(tmp_path / "job-9.log"))


class TestMain:
    def _inputs(self, tmp_path):
        dws = tmp_path / "dws.json"
        dws.write_text(
            json.dumps(
                [
                    {
                        "timestamp": "2026-10-06T02:11:41Z",
                        "jsonPayload": {"message": "dws late", "level": "info"},
                    },
                    {
                        "timestamp": "2026-10-06T02:11:39Z",
                        "jsonPayload": {"message": "dws early", "level": "error"},
                    },
                ]
            )
        )
        rails = _write_csv(
            tmp_path / "rails.csv",
            ["json.time", "json.severity", "json.path"],
            [["2026-10-06T02:11:40", "INFO", "/api"]],
        )
        return dws, rails

    def test_merges_sources_in_timestamp_order(self, tmp_path, capsys):
        dws, rails = self._inputs(tmp_path)
        code = merge_timeline.main(["--dws", str(dws), "--kibana", f"rails={rails}"])
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert [line.split()[1] for line in lines] == ["dws", "rails", "dws"]

    def test_min_level_filters(self, tmp_path, capsys):
        dws, rails = self._inputs(tmp_path)
        merge_timeline.main(
            ["--dws", str(dws), "--kibana", f"rails={rails}", "--min-level", "error"]
        )
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert "dws early" in lines[0]

    def test_jsonl_format(self, tmp_path, capsys):
        dws, _ = self._inputs(tmp_path)
        merge_timeline.main(["--dws", str(dws), "--format", "jsonl"])
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [record["message"] for record in records] == ["dws early", "dws late"]

    def test_no_events_returns_error(self, tmp_path, capsys):
        empty = tmp_path / "empty.json"
        empty.write_text("[]")
        assert merge_timeline.main(["--dws", str(empty)]) == 1
        assert "No timestamped events" in capsys.readouterr().err

    def test_unreadable_input_returns_2(self, tmp_path, capsys):
        bad = tmp_path / "rails.ndjson"
        bad.write_text("not json\n")
        assert merge_timeline.main(["--kibana", f"rails={bad}"]) == 2
        assert capsys.readouterr().err.startswith(f"error: {bad}:1: not valid JSON")

    def test_kibana_arg_requires_label(self):
        with pytest.raises(SystemExit):
            merge_timeline.main(["--kibana", "no-label.json"])
