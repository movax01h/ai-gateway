"""Guards for running ``standard_code_review/1.1.0-dev.yml`` on a merge request and on a local checkout.

``1.1.0-dev`` is ``1.0.0`` plus what a checkout needs. These tests hold the two versions together while both are served,
drive the shipped router table through the real ``FlowGraphBuilder._make_routers`` and ``_attach_routers`` over stub
steps, and resolve every step's inputs from a state that has no merge request.
"""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langgraph.graph import END, StateGraph

from duo_workflow_service.agent_platform.v1.components.base import BaseComponent
from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.graph_builder import (
    FlowGraphBuilder,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    get_vars_from_state,
)
from duo_workflow_service.entities.state import WorkflowStatusEnum

FLOW = "standard_code_review"
CHECKOUT_TARGET_INPUTS = ("mode", "base_ref")
CHECKOUT_INPUTS = ("surface", *CHECKOUT_TARGET_INPUTS)
LOCAL_HISTORY_TOOLS = ["list_local_commits", "get_local_commit_diff"]
STEPS = (
    "fetch_mr_data",
    "check_truncation",
    "fetch_existing_discussions",
    "review",
    "gate_findings",
    "summarize",
    "publish_review",
)
STEPS_WITH_MERGE_REQUEST = (
    "fetch_mr_data",
    "fetch_existing_discussions",
    "review",
    "publish_review",
)
STEPS_WITH_SURFACE = ("fetch_mr_data", "review", "publish_review")
FIRST_REVIEW = [
    "fetch_mr_data",
    "check_truncation",
    "review",
    "gate_findings",
    "summarize",
    "publish_review",
]


@pytest.fixture(name="discover_flow_configs", autouse=True)
def discover_flow_configs_fixture():
    with patch.dict(flow_config._FEATURE_FLOW_ROOTS):
        flow_config.discover_feature_flow_configs()
        yield


def _config(version: str = "1.1.0-dev") -> FlowConfig:
    return FlowConfig.from_yaml_config(FLOW, version)


def _components(version: str = "1.1.0-dev") -> dict[str, dict]:
    return {component["name"]: component for component in _config(version).components}


def _without_surface_handling(component: dict) -> dict:
    inputs = [
        {k: v for k, v in i.items() if k != "optional"}
        if i["as"] == "merge_request_iid"
        else i
        for i in component.get("inputs", [])
        if i["as"] not in CHECKOUT_INPUTS
    ]
    stripped = {**component, "inputs": inputs}
    if component["name"] == "review":
        stripped.pop("prompt_version")
        stripped["toolset"] = [
            tool for tool in component["toolset"] if tool not in LOCAL_HISTORY_TOOLS
        ]
    return stripped


@pytest.mark.parametrize("step", STEPS)
def test_a_step_differs_from_the_merge_request_only_flow_in_surface_handling_alone(
    step,
):
    assert _without_surface_handling(_components()[step]) == _without_surface_handling(
        _components("1.0.0")[step]
    )


def _stub(name: str) -> MagicMock:
    component = MagicMock(spec=BaseComponent)
    component.configure_mock(name=name)
    component.__entry_hook__ = MagicMock(return_value=name)
    component.inputs = ()
    component.graph_steps.side_effect = lambda added_nodes: added_nodes
    return component


def _run(
    code_review_context: dict[str, Any] | None = None, failing: str | None = None
) -> tuple[list[str], WorkflowStatusEnum]:
    """Run the shipped router table over steps that publish only their ``execution_result``."""
    config = _config()
    graph: StateGraph = StateGraph(FlowState)
    visited: list[str] = []
    components = {}
    for terminal, status in (
        ("end", WorkflowStatusEnum.COMPLETED),
        ("abort", WorkflowStatusEnum.ERROR),
    ):
        components[terminal] = _stub(terminal)
        graph.add_node(terminal, lambda _state, status=status: {"status": status})
        graph.add_edge(terminal, END)

    def step(name: str) -> MagicMock:
        result = "failed" if name == failing else "success"

        async def run(_state):
            visited.append(name)
            return {"context": {name: {"execution_result": result}}}

        def attach(graph, router):
            graph.add_node(name, run)
            graph.add_conditional_edges(name, router.route)

        component = _stub(name)
        component.attach = attach
        return component

    for component in config.components:
        components[component["name"]] = step(component["name"])

    builder = SimpleNamespace(
        _workflow_id="1",
        _workflow_type=None,
        _internal_event_client=None,
        _graph_steps=0,
    )
    # A stand-in builder and stub steps: only what the routers read.
    routers = FlowGraphBuilder._make_routers(builder, config, components)  # type: ignore[arg-type]
    FlowGraphBuilder._attach_routers(builder, routers, graph)  # type: ignore[arg-type]
    assert config.flow.entry_point
    graph.set_entry_point(config.flow.entry_point)

    inputs = {}
    if code_review_context is not None:
        inputs["code_review_context"] = code_review_context
    initial: FlowState = {
        "status": WorkflowStatusEnum.NOT_STARTED,
        "conversation_history": {},
        "ui_chat_log": [],
        "context": {"project_id": 1, "inputs": inputs},
        "agent_context_limits": {},
    }
    final = asyncio.run(graph.compile().ainvoke(initial))
    return visited, final["status"]


class TestRouting:
    @pytest.mark.parametrize(
        ("code_review_context", "expected"),
        [
            ({"surface": "checkout"}, FIRST_REVIEW),
            ({"last_reviewed_head_sha": "abc123"}, list(STEPS)),
        ],
        ids=["checkout", "merge_request_re_review"],
    )
    def test_the_existing_discussions_are_fetched_only_on_a_re_review(
        self, code_review_context, expected
    ):
        assert _run(code_review_context) == (expected, WorkflowStatusEnum.COMPLETED)

    def test_a_failed_fetch_ends_the_run_before_the_reviewer(self):
        assert _run({"surface": "checkout"}, failing="fetch_mr_data") == (
            ["fetch_mr_data"],
            WorkflowStatusEnum.ERROR,
        )


CHECKOUT_STATE: dict[str, Any] = {
    "context": {
        "project_id": 1,
        "inputs": {"code_review_context": {"surface": "checkout"}},
        "fetch_mr_data": {"tool_responses": "<input></input>"},
        "check_truncation": {"tool_responses": {"truncated": False}},
        "review": {"final_answer": {"findings": [], "checks": []}},
        "gate_findings": {"tool_responses": {"findings": []}},
        "summarize": {"final_answer": {"summary": "s"}},
    }
}


@pytest.mark.parametrize("step", STEPS)
def test_a_checkout_run_resolves_every_input_without_a_merge_request(step):
    component = _components()[step]

    resolved = get_vars_from_state(
        IOKey.parse_keys(component.get("inputs", [])),
        CHECKOUT_STATE,
    )

    assert set(resolved) == {i["as"] for i in component.get("inputs", [])}
    if step in STEPS_WITH_MERGE_REQUEST:
        assert resolved["merge_request_iid"] is None
    if step in STEPS_WITH_SURFACE:
        assert resolved["surface"] == "checkout"


@pytest.mark.parametrize(
    ("code_review_context", "expected"),
    [
        ({"surface": "checkout"}, {"mode": None, "base_ref": None}),
        (
            {"surface": "checkout", "mode": "branch", "base_ref": "origin/main"},
            {"mode": "branch", "base_ref": "origin/main"},
        ),
        ({"duo_code_review_bot_name": "GitLabDuo"}, {"mode": None, "base_ref": None}),
    ],
    ids=["checkout_defaults", "checkout_target", "merge_request"],
)
def test_the_fetch_receives_the_checkout_target_the_caller_sent(
    code_review_context, expected
):
    fetch = _components()["fetch_mr_data"]
    state: dict[str, Any] = {
        "context": {
            "project_id": 1,
            "inputs": {"code_review_context": code_review_context},
        }
    }

    resolved = get_vars_from_state(IOKey.parse_keys(fetch["inputs"]), state)

    assert {name: resolved[name] for name in CHECKOUT_TARGET_INPUTS} == expected
