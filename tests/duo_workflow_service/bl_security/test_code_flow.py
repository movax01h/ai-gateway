import pytest

from duo_workflow_service.bl_security.code_flow import (
    CODE_FLOWS_KEY,
    FLOW_SINK_KEY,
    FLOW_STEPS_KEY,
    _pinning_lines,
    code_flows_detail,
    verify_flow,
)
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


def _verified(flow, **finding):
    f = {"cwe": "CWE-862", "file": "orders.js", "new_line": 3, **finding, "flow": flow}
    verify_flow(f, FILES.get, _find_excerpt_line)
    return f


def _sunk(cwe="CWE-862", sink_line=3, **finding):
    """A finding whose flow was verified and ends at ``orders.js:<sink_line>``."""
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
    return finding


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
        }
        verify_flow(f, FILES.get, _find_excerpt_line)

        assert FLOW_SINK_KEY not in f
        assert FLOW_STEPS_KEY not in f
        assert CODE_FLOWS_KEY not in f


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
