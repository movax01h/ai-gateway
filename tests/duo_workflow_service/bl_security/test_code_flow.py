from itertools import permutations

import pytest
from structlog.testing import capture_logs

from duo_workflow_service.bl_security.code_flow import (
    CODE_FLOWS_KEY,
    FIX_LINE_KEY,
    FIX_LINE_OFF_FLOW_KEY,
    FIX_LINE_STATUS_KEY,
    FLOW_SINK_KEY,
    FLOW_STEPS_KEY,
    MAX_CODE_FLOWS,
    _pinning_lines,
    code_flows_detail,
    cwe_family,
    merge_by_sink,
    verify_fix_line,
    verify_flow,
)
from duo_workflow_service.bl_security.model_text import TITLE_MAX
from duo_workflow_service.tools.bl_write_sast_report import _find_excerpt_line

ROUTES = 'router.post("/orders/:id/refund", refund)\n'
ORDERS = """def refund(req):
    order = Order.find(req.params.id)
    order.refund()
    order.save()
"""
FILES = {"routes.js": ROUTES, "orders.js": ORDERS}
# A handler with lines a vague quote such as ``}`` or ``order`` would match.
HANDLER = "function refund(order) {\n  order.refund(order)\n}\n"
# A route config whose guard is a ``key: value`` line, beside lines only a vague quote would match.
ROUTE_CONFIG = (
    "config: {\n  auth: false\n  policies: []\n  handler: order.destroy()\n},\n"
)


def _step(file, line, excerpt):
    return {"file": file, "line": line, "code_excerpt": excerpt}


FIND = _step("orders.js", 2, "Order.find(req.params.id)")


def _verified(flow, **finding):
    f = {"cwe": "CWE-862", "file": "orders.js", "new_line": 3, **finding, "flow": flow}
    verify_flow(f, FILES.get, _find_excerpt_line)
    return f


def _sunk(cwe="CWE-862", sink_line=3, fix_line=None, **finding):
    """A finding whose flow was verified and ends at ``orders.js:<sink_line>``.

    Triage's verified fix line is ``routes.js:<fix_line>`` when given, else the sink; ``fix_line=0`` records none.
    """
    finding = {
        "cwe": cwe,
        "file": "orders.js",
        "new_line": 2,
        "anchor_status": "verified",
        **finding,
    }
    finding[FLOW_STEPS_KEY] = [
        {"file": "routes.js", "line": 1, "status": "verified"},
        {"file": "orders.js", "line": sink_line, "status": "verified"},
    ]
    finding[FLOW_SINK_KEY] = {"file": "orders.js", "line": sink_line}
    if fix_line is None:
        finding[FIX_LINE_KEY] = {"file": "orders.js", "line": sink_line}
    elif fix_line:
        finding[FIX_LINE_KEY] = {"file": "routes.js", "line": fix_line}
    return finding


def _survivors(group, field):
    """The survivor's ``field`` over every input order of ``group``."""
    return {
        merge_by_sink([dict(f) for f in order])[0][field]
        for order in permutations(group)
    }


class TestVerifyFlow:
    def test_each_step_is_located_and_the_located_last_step_is_the_sink(self):
        f = _verified(
            [
                _step("routes.js", 1, ROUTES.strip()),
                _step("orders.js", 9, "order.refund()"),
            ]
        )

        assert [(s["line"], s["status"]) for s in f[FLOW_STEPS_KEY]] == [
            (1, "verified"),
            (3, "corrected"),
        ]
        assert f[FLOW_SINK_KEY] == {"file": "orders.js", "line": 3}

    def test_an_unlocated_sink_records_no_sink(self):
        f = _verified(
            [
                _step("routes.js", 1, ROUTES.strip()),
                _step("orders.js", 3, "order.destroy()"),
            ]
        )

        assert f[FLOW_STEPS_KEY][-1]["status"] == "unverified"
        assert FLOW_SINK_KEY not in f

    @pytest.mark.parametrize("sink", ["}", ")", "order", "  order)"])
    def test_a_vague_sink_quote_is_never_located(self, sink):
        f = {"flow": [_step("routes.js", 1, ROUTES.strip()), _step("h.js", 3, sink)]}
        verify_flow(f, {**FILES, "h.js": HANDLER}.get, _find_excerpt_line)

        assert f[FLOW_STEPS_KEY][-1]["status"] == "unverified"
        assert FLOW_SINK_KEY not in f

    def test_a_vague_line_beside_a_wrong_pinning_line_is_not_a_locating_key(self):
        guarded = "def run(order):\n    try:\n        order.refund()\n"
        quote = "try:\norder.destroy()"
        f = {"flow": [_step("routes.js", 1, ROUTES.strip()), _step("g.js", 3, quote)]}
        verify_flow(f, {**FILES, "g.js": guarded}.get, _find_excerpt_line)

        assert f[FLOW_STEPS_KEY][-1]["status"] == "unverified"
        assert FLOW_SINK_KEY not in f

    @pytest.mark.parametrize(
        ("sink", "line", "status"),
        [
            ("policies: []", 3, "verified"),
            ("auth: false", 2, "verified"),
            ("config: {", 1, "unverified"),
            ("}", 5, "unverified"),
            ("order", 4, "unverified"),
            ("destroy()", 4, "unverified"),
        ],
    )
    def test_a_key_value_config_line_is_a_quote_but_a_bare_word_is_not(
        self, sink, line, status
    ):
        f = {"flow": [_step("routes.js", 1, ROUTES.strip()), _step("r.js", line, sink)]}
        verify_flow(f, {**FILES, "r.js": ROUTE_CONFIG}.get, _find_excerpt_line)

        assert f[FLOW_STEPS_KEY][-1]["status"] == status

    @pytest.mark.parametrize(
        ("quote", "pins"),
        [
            ("policies: []", True),
            ("auth: false", True),
            ("policies: ['admin::isAuthenticatedAdmin']", True),
            ("a: b", False),
            ("x: {}", False),
            ("id: 1", False),
            ("http://x", False),
            ("config: {", False),
            ("DB::table('users')->find($id)", True),
            ("fs::remove_file(path)", True),
            ("Foo::bar()", True),
        ],
    )
    def test_only_a_named_setting_pins_a_key_value_step(self, quote, pins):
        assert bool(_pinning_lines(quote)) is pins

    def test_an_unreadable_file_leaves_its_step_unverified(self):
        f = _verified([_step("gone.js", 3, "order.refund()")])

        assert f[FLOW_STEPS_KEY] == [
            {"file": "gone.js", "line": 3, "status": "unverified"}
        ]
        assert FLOW_SINK_KEY not in f

    def test_a_step_on_the_mistyped_anchor_path_reads_the_repaired_file(self):
        f = _verified(
            [_step("js/orders.js", 3, "order.refund()")], claimed_file="js/orders.js"
        )

        assert f[FLOW_SINK_KEY] == {"file": "orders.js", "line": 3}

    def test_a_malformed_flow_records_nothing_and_clears_a_model_written_sink(self):
        f = {
            "flow": [{"file": "orders.js"}],
            FLOW_SINK_KEY: {"file": "orders.js", "line": 3},
            CODE_FLOWS_KEY: [[("x", 1)]],
            FIX_LINE_KEY: {"file": "orders.js", "line": 3},
        }
        verify_flow(f, FILES.get, _find_excerpt_line)

        assert FLOW_SINK_KEY not in f
        assert FLOW_STEPS_KEY not in f
        assert CODE_FLOWS_KEY not in f
        assert FIX_LINE_KEY not in f


def _fixed(fix_line, **finding):
    """A finding with a verified route-to-refund flow whose triage cited ``fix_line``."""
    f = _verified(
        [
            _step("routes.js", 1, ROUTES.strip()),
            _step("orders.js", 3, "order.refund()"),
        ],
        **finding,
    )
    f["fix_line"] = fix_line
    verify_fix_line(f, FILES.get, _find_excerpt_line)
    return f


class TestVerifyFixLine:
    @pytest.mark.parametrize(
        ("fix_line", "finding", "recorded", "status"),
        [
            (_step("orders.js", 9, "order.refund()"), {}, 3, "located"),
            (FIND, {"anchor_status": "verified", "new_line": 2}, 2, "located"),
            (FIND, {"new_line": 2}, None, "not_in_flow"),
        ],
        ids=["flow-step", "located-anchor", "unlocated-anchor"],
    )
    def test_a_cited_line_counts_on_the_flow_or_at_the_located_anchor(
        self, fix_line, finding, recorded, status
    ):
        f = _fixed(fix_line, **finding)

        assert f.get(FIX_LINE_KEY) == (
            {"file": "orders.js", "line": recorded} if recorded else None
        )
        assert f[FIX_LINE_STATUS_KEY] == status

    def test_a_line_outside_the_flow_and_anchor_is_not_recorded(self):
        f = _fixed(_step("orders.js", 4, "order.save()"), anchor_status="verified")

        assert FIX_LINE_KEY not in f
        assert f[FIX_LINE_STATUS_KEY] == "not_in_flow"
        assert f[FIX_LINE_OFF_FLOW_KEY] == {"file": "orders.js", "line": 4}

    @pytest.mark.parametrize(
        "fix_line",
        [
            _step("orders.js", 3, "order.destroy()"),
            _step("missing.js", 3, "order.refund()"),
            _step("orders.js", 3, "order"),
            {"file": "orders.js", "line": 3},
            None,
        ],
    )
    def test_a_quote_the_source_does_not_confirm_records_nothing(self, fix_line):
        f = _fixed(_step("orders.js", 3, "order.refund()"))
        f["fix_line"] = fix_line
        verify_fix_line(f, FILES.get, _find_excerpt_line)

        assert FIX_LINE_KEY not in f

    def test_a_fix_line_on_the_mistyped_anchor_path_reads_the_repaired_file(self):
        step = _step("src/orders.js", 3, "order.refund()")
        f = _verified([step], claimed_file="src/orders.js")
        f["fix_line"] = step
        verify_fix_line(f, FILES.get, _find_excerpt_line)

        assert f[FIX_LINE_KEY] == {"file": "orders.js", "line": 3}


class TestCweFamily:
    def test_access_control_cwes_share_one_family_and_every_other_is_its_own(self):
        assert {cwe_family(c) for c in ("284", "285", "639", "862", "863")} == {"authz"}
        assert {cwe_family(c) for c in ("269", "266", "306", "287", "425", "732")} == {
            "authz"
        }
        assert (cwe_family("915"), cwe_family("89")) == ("915", "89")


class TestMergeBySink:
    def test_authz_findings_on_one_sink_merge_into_one(self):
        a, b = _sunk("CWE-862"), _sunk("CWE-639", new_line=1)

        assert merge_by_sink([a, b]) == [b]

    @pytest.mark.parametrize(
        "a, b",
        [
            (_sunk("CWE-915"), _sunk("CWE-863")),
            (_sunk(sink_line=3), _sunk(sink_line=4)),
            (_sunk(), {**_sunk(), FLOW_SINK_KEY: None}),
            (_sunk(cwe=""), _sunk(cwe="")),
            (_sunk(), _sunk(fix_line=0)),
            (_sunk(fix_line=1), _sunk(fix_line=2)),
            (
                _sunk(known_finding_id="k1", severity="Low"),
                _sunk(known_finding_id="k2", severity="Critical"),
            ),
        ],
        ids=[
            "mass-assignment-vs-authz",
            "different-sinks",
            "unlocated-sink",
            "no-cwe",
            "no-fix-line",
            "different-fix-lines",
            "two-known",
        ],
    )
    def test_findings_that_differ_in_a_merge_key_stay_apart(self, a, b):
        assert merge_by_sink([a, b]) == [a, b]
        assert CODE_FLOWS_KEY not in a

    def test_the_survivor_keeps_its_own_fields(self):
        a = _sunk("CWE-862", severity="Medium", title="A")
        b = _sunk("CWE-639", severity="Critical", new_line=1, title="B")

        (kept,) = merge_by_sink([a, b])

        assert (kept["severity"], kept["cwe"], kept["title"]) == (
            "Critical",
            "CWE-639",
            "B",
        )

    def test_a_higher_severity_survives_over_the_finding_at_the_sink(self):
        critical = _sunk(new_line=1, severity="Critical")
        high_at_sink = _sunk(new_line=3, severity="High")

        assert _survivors([critical, high_at_sink], "severity") == {"Critical"}

    def test_equal_severity_falls_back_to_the_sink_then_cwe_then_line(self):
        route, sink = (
            _sunk(new_line=1, severity="High"),
            _sunk(new_line=3, severity="High"),
        )
        assert merge_by_sink([route, sink]) == [sink]

        group = [_sunk("CWE-862", severity="High"), _sunk("CWE-639", severity="high")]
        assert _survivors(group, "cwe") == {"CWE-639"}

    def test_a_known_finding_beats_a_higher_severity(self):
        known = _sunk(new_line=1, severity="Low", known_finding_id="k1")
        critical = _sunk(new_line=3, severity="Critical")

        assert _survivors([known, critical], "known_finding_id") == {"k1"}

    @pytest.mark.parametrize(
        "rating", [{}, {"severity": None}, *({"severity": s} for s in ("", "n/a", 3))]
    )
    def test_a_missing_or_unknown_severity_ranks_lowest(self, rating):
        unrated = _sunk(new_line=3, **rating)
        info = _sunk(new_line=1, severity="Info")

        assert _survivors([unrated, info], "severity") == {"Info"}

    @pytest.mark.parametrize("critical", ["CRITICAL", "critical", " Critical "])
    def test_severity_case_and_spacing_do_not_matter(self, critical):
        high = _sunk(new_line=3, severity="HIGH")
        top = _sunk(new_line=1, severity=critical)

        assert merge_by_sink([high, top]) == [top]

    def test_the_finding_anchored_at_the_sink_survives(self):
        route, sink = _sunk(new_line=1), _sunk(new_line=3)

        assert merge_by_sink([route, sink]) == [sink]

    def test_an_unlocated_anchor_on_the_sink_line_does_not_count_as_the_sink(self):
        route, sink = _sunk(new_line=1), _sunk(new_line=3, anchor_status="unverified")

        assert merge_by_sink([route, sink]) == [route]

    def test_a_known_finding_survives_over_the_one_anchored_at_the_sink(self):
        sink, known = _sunk(new_line=3), _sunk(new_line=1, known_finding_id="k1")

        assert merge_by_sink([sink, known]) == [known]

    def test_two_known_findings_never_merge_and_the_rest_join_the_first(self):
        k1 = _sunk(known_finding_id="k1")
        other = _sunk(new_line=3)
        k2 = _sunk(known_finding_id="k2")

        assert merge_by_sink([k1, other, k2]) == [k1, k2]

    def test_the_survivor_collects_each_distinct_located_flow_once(self):
        a, b, c = _sunk(), _sunk(), _sunk()
        b[FLOW_STEPS_KEY] = [
            {"file": "orders.js", "line": 1, "status": "verified"},
            {"file": "orders.js", "line": 2, "status": "unverified"},
            {"file": "orders.js", "line": 3, "status": "corrected"},
        ]

        (kept,) = merge_by_sink([a, b, c])

        assert kept[CODE_FLOWS_KEY] == [
            [("routes.js", 1), ("orders.js", 3)],
            [("orders.js", 1), ("orders.js", 3)],
        ]

    def test_collected_flows_are_capped(self):
        group = []
        for n in range(MAX_CODE_FLOWS + 3):
            f = _sunk()
            f[FLOW_STEPS_KEY] = [
                {"file": f"entry{n}.js", "line": 1, "status": "verified"},
                {"file": "orders.js", "line": 3, "status": "verified"},
            ]
            group.append(f)

        (kept,) = merge_by_sink(group)

        assert len(kept[CODE_FLOWS_KEY]) == MAX_CODE_FLOWS

    @pytest.mark.parametrize("sink", ["}", ")", "order"])
    def test_findings_on_one_vague_sink_quote_never_merge(self, sink):
        entries = [
            _step("routes.js", 1, ROUTES.strip()),
            _step("orders.js", 3, "order.refund()"),
        ]
        a, b = (
            {"cwe": "CWE-862", "flow": [e, _step("h.js", 3, sink)]} for e in entries
        )
        for f in (a, b):
            verify_flow(f, {**FILES, "h.js": HANDLER}.get, _find_excerpt_line)
            f[FIX_LINE_KEY] = {"file": "routes.js", "line": 1}

        assert merge_by_sink([a, b]) == [a, b]

    def test_two_bugs_feeding_one_query_split_by_their_fix_lines(self):
        """A wrong ``$or`` (X) and an ignored ``action`` (Y, Z) end at one query: Y and Z merge, X stays."""
        x = _sunk(fix_line=1, title="X")
        y, z = _sunk(fix_line=2, title="Y"), _sunk(fix_line=2, title="Z", new_line=1)

        kept = merge_by_sink([x, y, z])

        assert [f["title"] for f in kept] == ["X", "Z"]
        assert CODE_FLOWS_KEY not in x

    def test_a_known_finding_survives_its_confirmed_group(self):
        known = _sunk(fix_line=2, known_finding_id="k1", new_line=1)
        other, apart = _sunk(fix_line=2, new_line=3), _sunk(fix_line=1, new_line=3)

        assert merge_by_sink([other, known, apart]) == [known, apart]

    def test_the_survivor_cwe_does_not_depend_on_input_order(self):
        group = [_sunk("CWE-862"), _sunk("CWE-639"), _sunk("CWE-285")]

        assert _survivors(group, "cwe") == {"CWE-285"}

    def _on_flow(self, title="On"):
        """Cites ``orders.js:2``, its own located anchor."""
        return _fixed(FIND, anchor_status="verified", new_line=2, title=title)

    def _off_flow(self, fix_line=FIND, title="Off"):
        """Cites ``fix_line``, off its own flow and anchor."""
        return _fixed(fix_line, anchor_status="verified", title=title)

    def test_an_off_flow_citation_of_a_line_another_finding_has_on_its_flow_merges(
        self,
    ):
        on, off = self._on_flow(), self._off_flow()
        assert off[FIX_LINE_STATUS_KEY] == "not_in_flow"

        # The off-flow finding is anchored at the sink, so it survives.
        assert merge_by_sink([off, on]) == [off]

    def test_two_off_flow_citations_of_one_line_stay_apart(self):
        a, b = self._off_flow(title="A"), self._off_flow(title="B")

        assert merge_by_sink([a, b]) == [a, b]

    def test_an_off_flow_citation_of_another_line_stays_apart(self):
        on, off = self._on_flow(), self._off_flow(_step("orders.js", 4, "order.save()"))

        assert merge_by_sink([on, off]) == [on, off]

    def test_a_citation_the_source_does_not_have_stays_apart(self):
        on = self._on_flow()
        missing = self._off_flow(_step("orders.js", 2, "order.destroy()"))
        assert missing[FIX_LINE_STATUS_KEY] == "not_found"

        assert merge_by_sink([on, missing]) == [on, missing]

    def test_a_cwe_tie_goes_to_the_lowest_file_line(self):
        group = [_sunk(new_line=2), _sunk(new_line=1), _sunk(file="a.js")]

        assert _survivors(group, "file") == {"a.js"}
        assert _survivors(group, "new_line") == {2}

    def test_a_non_string_file_does_not_break_the_tie(self):
        assert len(merge_by_sink([_sunk(file=["a.js"]), _sunk(file="b.js")])) == 1


class TestCodeFlowsDetail:
    def test_steps_become_source_propagation_and_sink_nodes(self):
        f = _sunk()
        f[FLOW_STEPS_KEY].insert(
            1, {"file": "orders.js", "line": 1, "status": "verified"}
        )

        detail = code_flows_detail(f)

        assert detail["type"] == "code-flows"
        assert detail["name"]
        assert [n["node_type"] for n in detail["items"][0]] == [
            "source",
            "propagation",
            "sink",
        ]
        assert detail["items"][0][-1] == {
            "type": "code-flow-node",
            "node_type": "sink",
            "file_location": {
                "type": "file-location",
                "file_name": "orders.js",
                "line_start": 3,
            },
        }

    def test_a_one_step_flow_is_its_sink(self):
        f = _sunk()
        f[FLOW_STEPS_KEY] = f[FLOW_STEPS_KEY][1:]

        (flow,) = code_flows_detail(f)["items"]

        assert [n["node_type"] for n in flow] == ["sink"]

    def test_no_located_sink_means_no_detail(self):
        assert code_flows_detail({"cwe": "CWE-862"}) is None
        assert code_flows_detail({**_sunk(), FLOW_SINK_KEY: None}) is None

    def test_a_merge_survivor_renders_every_collected_flow(self):
        a, b = _sunk(), _sunk()
        b[FLOW_STEPS_KEY][0]["file"] = "admin.js"

        (kept,) = merge_by_sink([a, b])

        assert len(code_flows_detail(kept)["items"]) == 2


class TestMergeBySinkLogs:
    @staticmethod
    def _events(logs, event):
        return [entry for entry in logs if entry["event"] == event]

    def test_each_finding_is_logged_with_its_anchor_and_flow_outcome(self):
        a = _sunk(title="Refund skips the owner check", flow=[{}, {}])
        b = {"cwe": "CWE-89", "file": "db.js", "new_line": 7, "title": "SQL"}
        c = _fixed(_step("orders.js", 9, "order.destroy()"))

        with capture_logs() as logs:
            merge_by_sink([a, b, c])

        first, second, third = self._events(logs, "bl_merge_by_sink finding")
        assert first == {
            "event": "bl_merge_by_sink finding",
            "log_level": "info",
            "index": 0,
            "known_finding_id": None,
            "title": "Refund skips the owner check",
            "cwe": "862",
            "anchor": "orders.js:2",
            "anchor_status": "verified",
            "flow_steps_written": 2,
            "flow_step_statuses": ["verified", "verified"],
            "sink": "orders.js:3",
            "fix_line": None,
            "fix_line_status": "absent",
        }
        assert (third["fix_line"], third["fix_line_status"]) == (
            "orders.js:9",
            "not_found",
        )
        assert (second["flow_steps_written"], second["flow_step_statuses"]) == (0, [])
        assert (second["anchor_status"], second["sink"]) == ("unverified", None)

    def test_a_secret_in_a_title_is_redacted_before_the_title_is_truncated(self):
        token = "glpat-abcdefghijklmnopqrst12"
        cut = (
            "x" * (TITLE_MAX - 8) + token
        )  # truncating first would leave a token prefix
        pair = [_sunk(new_line=1, title=cut), _sunk(title=f"B {token}")]

        with capture_logs() as logs:
            merge_by_sink(pair)

        assert self._events(logs, "bl_merge_by_sink group")
        assert "glpat-" not in str(logs)

    def test_a_merge_group_names_its_survivor_merged_titles_and_key(self):
        route = _sunk("CWE-639", new_line=1, title="Route lets anyone refund")
        sink = _sunk(new_line=3, title="Refund has no owner check")

        with capture_logs() as logs:
            merge_by_sink([route, sink])

        (group,) = self._events(logs, "bl_merge_by_sink group")
        assert group == {
            "event": "bl_merge_by_sink group",
            "log_level": "info",
            "reason": "sink",
            "sink": "orders.js:3",
            "fix_line": "orders.js:3",
            "cwe_family": "authz",
            "survivor_index": 1,
            "survivor_title": "Refund has no owner check",
            "merged_indexes": [0],
            "merged_titles": ["Route lets anyone refund"],
            "flows_kept": 1,
            "accepted_via_group": [],
        }

    def test_a_merge_group_names_the_findings_accepted_through_another_s_flow(self):
        on = _fixed(FIND, anchor_status="verified", new_line=2)
        off = _fixed(FIND, anchor_status="verified")

        with capture_logs() as logs:
            merge_by_sink([off, on])

        (group,) = self._events(logs, "bl_merge_by_sink group")
        assert (group["fix_line"], group["merged_indexes"]) == ("orders.js:2", [1])
        assert group["accepted_via_group"] == [0]

    def test_the_summary_counts_findings_in_flows_sinks_merged_and_out(self):
        unlocated = {**_sunk(), FLOW_SINK_KEY: None}
        no_flow = {"cwe": "CWE-862", "file": "a.js", "new_line": 1}

        with capture_logs() as logs:
            merge_by_sink([_sunk(), _sunk(new_line=3), unlocated, no_flow])

        (summary,) = self._events(logs, "bl_merge_by_sink summary")
        assert {k: v for k, v in summary.items() if k != "log_level"} == {
            "event": "bl_merge_by_sink summary",
            "findings_in": 4,
            "with_flow": 3,
            "sink_located": 2,
            "merged": 1,
            "findings_out": 3,
        }
