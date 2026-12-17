# pylint: disable=file-naming-for-tests
"""Guards for the workplan flow's 2.0.0 config: 1.3.0 with the plan scored, and revised once, before it is published.

2.0.0 is a copy of 1.3.0 with these changes:

-   The planner returns the plan and its announcement in its final answer
    (``workplan_decision`` 2.0.0) and has no ``update_work_item``.
-   The supervisor, the coverage evaluator and the three cross-examiners are
    gone. A falsifier with no tools and one scorer with read-only repository
    tools review the plan.
-   The deterministic ``workplan_readiness_verdict`` tool computes the score
    and adds it to the announcement. It always runs, also for an unscored plan.
-   One ``update_work_item`` step writes the plan, the score and the feedback.
    The child work items and the announcement come after it.
-   The verdict routes on ``next_step``. A blocking point starts a second
    round, and a plan without one is published.
-   ``re_planner`` revises the plan. It is a second component, because an
    agent can't be routed back into, and it reads the planner's message
    history through ``conversation_history:planner``. It has its own prompt,
    with the planner's rules for the plan: a component must bind every
    variable of its prompt, so the planner's prompt can't be shared.
-   ``re_falsifier`` and ``re_scorer`` review the revised plan. They are the
    reviewers as second components, so they start with no history.
-   ``verdict`` is not doubled: it runs a second time and scores the revised
    plan. The plan does not pass through it, because a tool result is
    sanitised. So the write step is doubled: ``write_plan`` reads the
    planner's plan and ``re_write_plan`` the reviser's, and the verdict's
    ``next_step`` names the one to run.
-   ``publish_tracks`` is not doubled either: it gets the tracks of both
    plans, and its tool uses the revised ones when the revised plan has text.
-   There is one revision: the second verdict never asks for another.
-   No authored component has ``gitlab_graphql``, as in 1.3.0: any query can
    read internal notes, so the flow does not rely only on
    gitlab-org/gitlab!279033 hiding them from the session token. Workspace
    agents bring their own toolset, so this does not cover them.
-   The research and planner stages include the 1.1.0 ``resolving_ambiguity``
    and ``asking_a_question`` partials, which ask about any gap that changes
    what gets built instead of assuming it. Neither partial has stage
    conditionals, so each prompt ends with a "This stage" section naming its
    stage's terms.

The gates must match 1.3.0 exactly, and the research stage differs only by
the question partials and its "This stage" section.
"""

import copy
import json
from pathlib import Path
from typing import cast, get_args
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from ai.features.plan.workplan.components import workplan_readiness
from ai.features.plan.workplan.components.workplan_readiness import (
    WorkplanReadinessVerdict,
)
from ai.features.plan.workplan.components.workplan_tracks import WorkplanPublishTracks
from ai_gateway.config import ConfigModelLimits
from ai_gateway.prompts.base import jinja2_formatter
from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponentBase,
)
from duo_workflow_service.agent_platform.v1.components.base import BaseComponent
from duo_workflow_service.agent_platform.v1.components.deterministic_step.component import (
    DeterministicStepComponent,
)
from duo_workflow_service.agent_platform.v1.flows.base import Flow
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.routers.router import Router
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.agent_platform.v1.state.base import (
    IOKey,
    get_vars_from_state,
)
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tools.toolset import Toolset
from duo_workflow_service.tools.work_item import CreateWorkItemNote, UpdateWorkItem
from duo_workflow_service.tools.work_items.base_tool import WorkItemBaseTool
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient

FLOW_NAME = "workplan"
FLOW_VERSION = "2.0.0"
PREVIOUS_VERSION = "1.3.0"
PLANNER_PROMPT = "workplan_planner_prompt"
REVISER_PROMPT = "workplan_re_planner_prompt"

WORK_ITEM_URL = {
    "from": "context:inputs.agent_platform_resource_context.work_item_web_url",
    "as": "url",
    "optional": True,
}
READ_ONLY_REPOSITORY_TOOLS = [
    "get_repository_files",
    "list_repository_tree",
    "gitlab_blob_search",
]
WRITE_TOOLS = {"update_work_item", "create_work_item", "workplan_publish_tracks"}
GRAPHQL_TOOL = "gitlab_graphql"
# Each agent of the second round, and the agent of the first round that it copies.
SECOND_ROUND = {
    "re_planner": "planner",
    "re_falsifier": "falsifier",
    "re_scorer": "scorer",
}
# What a reviewer of the second round reads in place of the first round's result.
SECOND_ROUND_SOURCES = {
    "context:planner.": "context:re_planner.",
    "context:falsifier.": "context:re_falsifier.",
}
PUBLISH = ("verdict", "write_plan", "publish_tracks", "announce")
PUBLISH_REVISED = ("verdict", "re_write_plan", "publish_tracks", "announce")

URL = "https://gitlab.com/namespace/project/-/work_items/42"
EVIDENCE = "`app/models/user.rb` has no `archived_at` column"
REVISION_FEEDBACK = (
    f"1. **blocking** Add the test.\n    - **Evidence:** {EVIDENCE}\n"
    "2. **non-blocking** Name the file."
)
RATINGS = {
    "coverage": 20,
    "groundedness": 20,
    "specificity": 20,
    "feasibility": 20,
    "completeness": 20,
}
BLOCKED = {
    "dimensions": RATINGS,
    "items": [
        {"text": "Name the file.", "blocking": False, "evidence": ""},
        {"text": "Add the test.", "blocking": True, "evidence": EVIDENCE},
    ],
}
NOT_BLOCKED = {"dimensions": RATINGS, "items": []}
# A review with ratings below the maximum and one point that does not block.
SCORER_ANSWER = {
    "dimensions": {
        "coverage": 20,
        "groundedness": 15,
        "specificity": 15,
        "feasibility": 20,
        "completeness": 10,
    },
    "claim": {"ruling": "none", "evidence": "", "resolution": ""},
    "items": [{"text": "Add the migration test.", "blocking": False, "evidence": ""}],
    "rationale": "Tests are thin.",
}


def _config(version: str = FLOW_VERSION) -> FlowConfig:
    return FlowConfig.from_yaml_config(FLOW_NAME, version)


def _component(config: FlowConfig, name: str) -> dict:
    return next(c for c in config.components if c["name"] == name)


def _tool_names(component: dict) -> list[str]:
    # A toolset entry is a name, or a mapping of names to pinned args.
    return [
        name
        for entry in component.get("toolset") or []
        for name in ([entry] if isinstance(entry, str) else list(entry))
    ]


def _template(config: FlowConfig, prompt_id: str, part: str) -> str:
    prompt = next(p for p in config.prompts or [] if p.prompt_id == prompt_id)
    assert prompt.prompt_template is not None
    text = prompt.prompt_template[part]
    assert isinstance(text, str)
    return text


def _system(config: FlowConfig, prompt_id: str) -> str:
    return _template(config, prompt_id, "system")


def _schema(component: dict) -> dict:
    """The registered schema file a component's `response_schema_version` names."""
    version = component["response_schema_version"].removeprefix("^")
    definitions = Path(__file__).resolve().parents[1] / "schemas"
    path = definitions / component["response_schema_id"] / "base" / f"{version}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _result_model(component: dict):
    """The model the service builds for a component's final answer."""
    return ResponseSchemaRegistry().get(
        component["response_schema_id"], component["response_schema_version"]
    )


def _state(context: dict, history: dict | None = None) -> FlowState:
    return cast(
        FlowState,
        {
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": history or {},
            "ui_chat_log": [],
            "context": context,
        },
    )


def _stub(name: str) -> MagicMock:
    component = MagicMock(spec=BaseComponent)
    component.__entry_hook__ = MagicMock(return_value=name)
    component.configure_mock(name=name)
    # What the validation of `BaseComponent` reads when the router is built.
    component.inputs = []
    component.output = None
    return component


def _route(name: str, context: dict) -> str:
    """The component that the config's router for `name` picks for this context, with the real `Router`."""
    config = next(r for r in _config().routers if r["from"] == name)
    if "to" in config:
        return config["to"]

    condition = config["condition"]
    router = Router(
        from_component=_stub(name),
        input=condition["input"],
        to_component={key: _stub(to) for key, to in condition["routes"].items()},
    )
    return router.route(_state(context))


def _path(context: dict, start: str = "verdict", stop: str = "end") -> list[str]:
    steps = [start]
    while steps[-1] not in ("end", "abort", stop):
        steps.append(_route(steps[-1], context))
    return steps


def _succeeded(*names: str) -> dict:
    return {name: {"execution_result": "success"} for name in names}


def _failed(name: str) -> dict:
    return {name: {"execution_result": "failed"}}


def _reviewed(scorer_answer: dict) -> dict:
    """The answers of the first round's reviewers, with a falsifier that found no defect."""
    return {
        "scorer": {"final_answer": scorer_answer},
        "falsifier": {"final_answer": {"defect_class": "none"}},
    }


def _bound(kwargs: dict, step: str) -> dict:
    """The arguments the step binds, without the defaults the tool's schema adds."""
    names = [i["as"] for i in _component(_config(), step)["inputs"]]
    return {name: kwargs[name] for name in names}


def _track(key: str) -> dict:
    return {"key": key, "title": key, "workplan": "## Why"}


def _written(write: AsyncMock) -> dict:
    """The arguments that the write tool sends to GitLab, after it picked the plan."""
    assert write.await_args is not None
    return write.await_args.args[1]


def _keys(publish: AsyncMock) -> list[str]:
    """The keys of the tracks that reached the publish tool, which gets them as models."""
    assert publish.await_args is not None
    return [track.key for track in publish.await_args.kwargs["tracks"]]


def _widget_input(written: dict) -> dict | None:
    """The agentPlanWidget input `update_work_item` sends to GitLab for these arguments."""
    gates = "duo_workflow_service.tools.work_items.base_tool"
    with (
        patch(f"{gates}.supports_agent_plan_widget", return_value=True),
        patch(f"{gates}.supports_agent_plan_readiness", return_value=True),
    ):
        # pylint: disable-next=protected-access  # what reaches GitLab is the point of the test
        return WorkItemBaseTool._build_agent_plan_widget(written)


async def _run_steps(user, names: tuple[str, ...], context: dict):
    """Run these deterministic steps of the config in a real graph, with their real tools and argument schemas."""
    tools = {
        "workplan_readiness_verdict": WorkplanReadinessVerdict(metadata={}),
        "update_work_item": UpdateWorkItem(metadata={}),
        "workplan_publish_tracks": WorkplanPublishTracks(metadata={}),
        "create_work_item_note": CreateWorkItemNote(metadata={}),
    }
    toolset = Mock(spec=Toolset)
    toolset.__getitem__ = lambda _self, name: tools[name]
    toolset.__contains__ = lambda _self, name: name in tools
    # The flow sets no tool options, so the args reach the tool as they are.
    toolset.resolve_tool_args.side_effect = lambda _name, args, **_kwargs: args
    graph = StateGraph(FlowState)
    steps = [
        DeterministicStepComponent(
            **_component(_config(), name),
            flow_id="1",
            flow_type=GLReportingEventContext.from_workflow_definition(FLOW_NAME),
            user=user,
            toolset=toolset,
            internal_event_client=Mock(spec=InternalEventsClient),
        )
        for name in names
    ]
    for step, following in zip(steps, [*steps[1:], None]):
        router = Mock()
        router.route.return_value = following.__entry_hook__() if following else END
        step.attach(graph, router)
    graph.set_entry_point(steps[0].__entry_hook__())
    state = _state(
        {
            "inputs": {"agent_platform_resource_context": {"work_item_web_url": URL}},
            **context,
        }
    )

    with (
        # Below `_execute`: the tracks tool picks the tracks there.
        patch.object(UpdateWorkItem, "_resolve_work_item_data", AsyncMock()),
        patch.object(
            UpdateWorkItem, "_update_work_item", AsyncMock(return_value="{}")
        ) as write,
        patch.object(
            WorkplanPublishTracks, "_publish", AsyncMock(return_value="{}")
        ) as publish,
        patch.object(
            CreateWorkItemNote, "_execute", AsyncMock(return_value="{}")
        ) as announce,
    ):
        result = await graph.compile().ainvoke(state)

    return result["context"], write, publish, announce


# A first plan with no tracks, before its review.
UNREVIEWED = {
    "planner": {"final_answer": {"plan": "## Why", "announcement": "@dev ready"}}
}
FIRST_ROUND = {
    "planner": {
        "final_answer": {
            "plan": "## Draft",
            "announcement": "@dev draft",
            "tracks": [_track("draft")],
        }
    },
    "scorer": {"final_answer": BLOCKED},
    "falsifier": {"final_answer": {"defect_class": "none"}},
}
REVISED_TRACKS = [_track("revised")]
SECOND_ROUND_ANSWERS = {
    "re_planner": {
        "final_answer": {
            "decision": "plan_ready",
            "plan": "## Revised",
            "announcement": "@dev drafted",
            "tracks": REVISED_TRACKS,
        }
    },
    "re_scorer": {"final_answer": NOT_BLOCKED},
    "re_falsifier": {"final_answer": {"defect_class": "none"}},
}


class TestWorkplanV200Routes:
    def test_the_plan_is_scored_then_written_then_published(self):
        # A plan that the review does not block.
        context = {
            "planner": {"final_answer": {"decision": "plan_ready"}},
            "verdict": {"tool_responses": {"next_step": "publish"}},
            **_succeeded("score_fetch", "score_fetch_notes", "write_plan"),
        }

        assert _path(context, "planner") == [
            "planner",
            "score_fetch",
            "score_fetch_notes",
            "falsifier",
            "scorer",
            "verdict",
            "write_plan",
            "publish_tracks",
            "announce",
            "end",
        ]

    @pytest.mark.parametrize(
        ("step", "context", "to"),
        [
            pytest.param(
                "score_fetch", _failed("score_fetch"), "verdict", id="score_fetch"
            ),
            pytest.param(
                "score_fetch_notes",
                _failed("score_fetch_notes"),
                "verdict",
                id="score_fetch_notes",
            ),
            # The verdict fails only when the planner returned no plan. A failed step stores no result, so
            # `tool_responses` is None.
            pytest.param(
                "verdict", {"verdict": {"tool_responses": None}}, "abort", id="verdict"
            ),
            pytest.param("write_plan", _failed("write_plan"), "abort", id="write_plan"),
            pytest.param(
                "re_write_plan", _failed("re_write_plan"), "abort", id="re_write_plan"
            ),
        ],
    )
    def test_a_failed_fetch_reaches_the_verdict_and_a_run_that_cannot_write_aborts(
        self, step, context, to
    ):
        assert _route(step, context) == to

    def test_a_revised_plan_is_published_by_its_own_write_step(self):
        context = {
            "verdict": {"tool_responses": {"next_step": "publish_revised"}},
            **_succeeded("re_write_plan"),
        }

        assert _path(context) == [
            "verdict",
            "re_write_plan",
            "publish_tracks",
            "announce",
            "end",
        ]

    def test_a_blocking_point_starts_the_second_round_which_ends_at_the_verdict(self):
        context = {
            "verdict": {"tool_responses": {"next_step": "revise"}},
            "re_planner": {"final_answer": {"plan": "## Revised"}},
        }

        assert _path(context, stop="re_scorer") == [
            "verdict",
            "re_planner",
            "re_falsifier",
            "re_scorer",
        ]
        assert _route("re_scorer", context) == "verdict"

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param({"decision": "plan_ready"}, id="plan_ready"),
            pytest.param({"decision": "ask_question"}, id="ask_question"),
            pytest.param({"decision": "plan_ready", "plan": ""}, id="an_empty_plan"),
        ],
    )
    def test_an_answer_of_the_reviser_without_a_plan_goes_back_to_the_verdict(
        self, answer
    ):
        # Not to a write step: the verdict names the one to run. Not to the reviewers: they need a plan.
        assert _route("re_planner", {"re_planner": {"final_answer": answer}}) == (
            "verdict"
        )

    @pytest.mark.parametrize("decision", ["plan_ready", "ask_question"])
    def test_a_plan_of_the_reviser_is_reviewed_whatever_its_decision(self, decision):
        context = {
            **FIRST_ROUND,
            "score_fetch": {"tool_responses": "{}"},
            "score_fetch_notes": {"tool_responses": "[]"},
            "re_planner": {
                "final_answer": {"decision": decision, "plan": "## Revised"}
            },
        }

        assert _route("re_planner", context) == "re_falsifier"
        inputs = IOKey.parse_keys(_component(_config(), "re_falsifier")["inputs"])
        assert get_vars_from_state(inputs, _state(context))["plan"] == "## Revised"

    def test_only_the_verdict_starts_a_revision(self):
        into_the_reviser = [
            router["from"]
            for router in _config().routers
            if "re_planner"
            in (
                router.get("to"),
                *router.get("condition", {}).get("routes", {}).values(),
            )
        ]

        assert into_the_reviser == ["verdict"]


class TestWorkplanV200Planner:
    def test_the_planner_returns_the_plan_and_the_announcement(self):
        config = _config()
        planner = _component(config, "planner")

        assert planner["response_schema_id"] == "workplan_decision"
        assert planner["response_schema_version"] == "^2.0.0"
        assert list(_result_model(planner).model_fields) == [
            "decision",
            "plan",
            "announcement",
            "tracks",
        ]
        assert _schema(planner)["required"] == ["decision"]
        assert "update_work_item" not in _system(config, "workplan_planner_prompt")

    # The route of `re_planner` can't strip the plan, so a blank one would reach the reviewers.
    @pytest.mark.parametrize("name", ["planner", "re_planner"])
    @pytest.mark.parametrize("plan", ["", " ", " \n", "\n\n"])
    def test_a_blank_plan_is_not_an_answer(self, name, plan):
        result = _result_model(_component(_config(), name))

        with pytest.raises(ValidationError):
            result(decision="plan_ready", plan=plan)

        assert result(decision="plan_ready", plan=" ## Why\n").plan == " ## Why\n"
        assert result(decision="ask_question").plan is None

    def test_the_earlier_versions_keep_the_decision_without_a_plan(self):
        result = ResponseSchemaRegistry().get("workplan_decision", "^1.0.0")

        assert list(result.model_fields) == ["decision"]

    def test_the_planner_writes_the_sections_as_headings(self):
        flat = " ".join(_system(_config(), "workplan_planner_prompt").split())

        # The verdict tool finds the Assumptions section by its heading.
        assert (
            "Write each section as a `##` heading with exactly that name, "
            "such as `## Assumptions`" in flat
        )

    def test_the_planner_leaves_the_readiness_note_to_the_verdict(self):
        flat = " ".join(_system(_config(), "workplan_planner_prompt").split())

        assert "a later step reviews the plan and adds its readiness score" in flat
        assert "Say in one line that the plan is drafted" in flat
        assert "ready for review" not in flat


class TestWorkplanV200Reviewers:
    def test_the_reviewers_get_the_newest_comments_without_system_notes(self):
        fetch = _component(_config(), "score_fetch_notes")

        assert fetch["tool_name"] == "get_work_item_notes"
        assert fetch["inputs"] == [
            WORK_ITEM_URL,
            {"from": "100", "as": "page_size", "literal": True},
            {"from": "ONLY_COMMENTS", "as": "notes_filter", "literal": True},
            {"from": "desc", "as": "sort", "literal": True},
        ]

    def test_the_falsifier_reads_the_plan_from_flow_state_and_has_no_tools(self):
        falsifier = _component(_config(), "falsifier")

        assert falsifier["toolset"] == []
        assert {"from": "context:planner.final_answer.plan", "as": "plan"} in falsifier[
            "inputs"
        ]

    def test_the_scorer_has_only_read_only_repository_tools(self):
        scorer = _component(_config(), "scorer")

        assert scorer["toolset"] == READ_ONLY_REPOSITORY_TOOLS
        assert [i["as"] for i in scorer["inputs"]] == [
            "work_item",
            "notes",
            "plan",
            "tracks",
            "falsifier_result",
        ]

    def test_only_the_research_stage_can_have_subagents(self):
        for component in _config().components:
            has_subagents = "subagents" in component
            assert has_subagents == (component["name"] == "research"), component["name"]

    @pytest.mark.parametrize(
        "prompt_id", ["workplan_falsifier_prompt", "workplan_scorer_prompt"]
    )
    def test_reviewers_are_told_the_widget_holds_an_earlier_plan(self, prompt_id):
        flat = " ".join(_system(_config(), prompt_id).split())

        assert "ignore the work item's agentPlan widget" in flat

    def test_the_scorer_turns_a_failing_dimension_into_a_blocking_item(self):
        flat = " ".join(_system(_config(), "workplan_scorer_prompt").split())

        assert "Turn every dimension you rate 5 or below into a blocking item" in flat

    @pytest.mark.parametrize(
        ("tracks", "rendered"),
        [
            pytest.param(None, "[]", id="no_tracks"),
            pytest.param([], "[]", id="empty_list"),
            # Not as JSON: the template's `tojson` escapes quotes, `<` and `&`, and the scorer compares the tracks
            # with the plan's text.
            pytest.param(
                [{"workplan": "Don't run `a && b` on <Foo>"}],
                "[{'workplan': \"Don't run `a && b` on <Foo>\"}]",
                id="one_track_as_the_planner_wrote_it",
            ),
        ],
    )
    def test_the_scorer_reads_the_tracks_as_a_list(self, tracks, rendered):
        prompt = next(
            prompt
            for prompt in _config().prompts
            if prompt.prompt_id == "workplan_scorer_prompt"
        )
        assert prompt.prompt_template is not None

        # A plan with no tracks reaches the template as None, the value of a missing optional input.
        lines = jinja2_formatter(
            prompt.prompt_template["user"], tracks=tracks
        ).splitlines()

        heading = next(i for i, line in enumerate(lines) if "plan's tracks" in line)
        assert lines[heading + 1].strip() == rendered

    def test_the_reviewers_keep_each_part_of_a_blocking_point_short(self):
        config = _config()
        falsifier = " ".join(_system(config, "workplan_falsifier_prompt").split())
        scorer = " ".join(_system(config, "workplan_scorer_prompt").split())

        assert "state defect in at most 200 characters" in falsifier
        assert "falsification in at most 200 characters" in falsifier
        assert "fixes it in at most 200 characters" in scorer
        assert (
            "Evidence, for a ruling or for an item, is at most 200 characters" in scorer
        )
        assert "quote or name it exactly. Do not explain it" in scorer

    def test_the_falsifier_returns_only_what_the_flow_reads(self):
        falsifier = _component(_config(), "falsifier")
        result = _result_model(falsifier)
        # pylint: disable-next=protected-access  # the schema and the tool's model must agree
        read_by_the_tool = list(workplan_readiness._Falsifier.model_fields)

        assert falsifier["response_schema_id"] == "rs_falsifier_result"
        assert falsifier["response_schema_version"] == "^2.0.0"
        # `cons` is for the scorer, which gets the whole result.
        assert list(result.model_fields) == [*read_by_the_tool, "cons"]
        # No minimum: a falsifier that found no other weakness returns none.
        no_defect = result(defect_class="none", defect="", falsification="", cons=[])
        assert no_defect.cons == []

    def test_the_earlier_versions_keep_the_falsifier_result_of_the_ensemble(self):
        result = ResponseSchemaRegistry().get("rs_falsifier_result", "^1.0.0")

        assert {"evaluator", "confidence", "pros"} <= set(result.model_fields)

    def test_the_scorer_schema_matches_what_the_verdict_tool_reads(self):
        scorer = _component(_config(), "scorer")
        properties = _schema(scorer)["properties"]
        # pylint: disable=protected-access  # the schema and the tool's models must agree
        dimensions = workplan_readiness._Dimensions.model_fields
        rulings = get_args(workplan_readiness._Claim.model_fields["ruling"].annotation)
        item = workplan_readiness._Item.model_fields
        # pylint: enable=protected-access

        assert properties["dimensions"]["required"] == list(dimensions)
        assert properties["claim"]["properties"]["ruling"]["enum"] == list(rulings)
        assert properties["items"]["items"]["required"] == list(item)
        for rating in properties["dimensions"]["properties"].values():
            assert rating["enum"] == list(get_args(workplan_readiness.Rating))
        assert scorer["response_schema_id"] == "rs_scorer_result"
        assert scorer["response_schema_version"] == "^1.0.0"
        assert list(_result_model(scorer).model_fields) == list(properties)

    @pytest.mark.parametrize("name", ["re_falsifier", "re_scorer"])
    def test_a_reviewer_of_the_second_round_reads_the_second_round(self, name):
        config = _config()
        first = _component(config, SECOND_ROUND[name])

        def second(source: str) -> str:
            for prefix, replacement in SECOND_ROUND_SOURCES.items():
                if source.startswith(prefix):
                    return replacement + source.removeprefix(prefix)
            return source

        assert _component(config, name) == {
            **first,
            "name": name,
            "inputs": [{**i, "from": second(i["from"])} for i in first["inputs"]],
        }


class TestWorkplanV200Reviser:
    def test_it_is_the_planner_with_its_own_prompt_and_without_the_comment_tool(self):
        config = _config()
        planner = _component(config, "planner")
        reviser = _component(config, "re_planner")
        added = [
            # The draft is not bound: it is in the planner's history, in its final answer.
            {"from": "conversation_history:planner", "as": "planner_history"},
            {
                "from": "context:verdict.tool_responses.revision_feedback",
                "as": "review",
            },
        ]
        # Only the partials for asking a question read `stage`, and the reviser's prompt has none.
        stage = {"from": "planner", "as": "stage", "literal": True}
        # It can't pause, so it can't ask.
        comment_tool = {
            "create_work_item_note": {"internal": False, "start_discussion": True}
        }

        assert reviser == {
            **planner,
            "name": "re_planner",
            "prompt_id": REVISER_PROMPT,
            "inputs": [*(i for i in planner["inputs"] if i != stage), *added],
            "toolset": [tool for tool in planner["toolset"] if tool != comment_tool],
        }
        assert stage in planner["inputs"]
        assert comment_tool in planner["toolset"]

    def test_no_gate_answers_into_it(self):
        for component in _config().components:
            assert component.get("sends_response_to") != "re_planner"

    def test_its_prompt_shows_the_review_and_what_the_planner_did(self):
        config = _config()
        # As the planner leaves it: its tool calls and their results, then its answer as a call of the schema's tool.
        history = [
            AIMessage(
                content=[{"type": "text", "text": "Let me look around."}],
                tool_calls=[
                    {"id": "t1", "name": "list_repository_tree", "args": {"path": "."}}
                ],
            ),
            ToolMessage(content="app/\nREADME.md", tool_call_id="t1"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "t2",
                        "name": "workplan_decision_response",
                        "args": {
                            "decision": "plan_ready",
                            "plan": "## Why\n\nUse `a && b` on <Foo>.",
                            "announcement": "@dev Don't run `a && b` on <Foo>.",
                            "tracks": [
                                {
                                    "key": "api",
                                    "title": "API",
                                    "files": ["app/a.rb", "spec/"],
                                    "depends_on": ["db"],
                                    "workplan": "Don't run `a && b` on <Foo>.",
                                }
                            ],
                        },
                    }
                ],
            ),
            ToolMessage(content="", tool_call_id="t2"),
        ]
        state = _state(
            {
                "goal": "the goal",
                "research": {"final_answer": {"findings": "the findings"}},
                "verdict": {"tool_responses": {"revision_feedback": REVISION_FEEDBACK}},
            },
            {"planner": history},
        )
        variables: dict = {}
        for key in IOKey.parse_keys(_component(config, "re_planner")["inputs"]):
            variables.update(key.template_variable_from_state(state))

        user = jinja2_formatter(_template(config, REVISER_PROMPT, "user"), **variables)

        assert user == (
            "Here is my task - the goal. Research findings so far: the findings\n\n"
            "<planner_transcript>\n"
            '<message index="1" role="ai">\nLet me look around.\n'
            '<tool_call name="list_repository_tree">{"path": "."}</tool_call>\n'
            "</message>\n"
            '<message index="2" role="tool">\napp/\nREADME.md\n</message>\n'
            '<message index="3" role="ai">\n\n'
            '<tool_call name="workplan_decision_response">\n'
            "decision: plan_ready\n"
            # As the planner wrote them: not as escaped JSON strings.
            "<announcement>\n@dev Don't run `a && b` on <Foo>.\n</announcement>\n"
            "<track>\nkey: api\ntitle: API\nfiles: app/a.rb, spec/\ndepends_on: db\n"
            "<track_workplan>\nDon't run `a && b` on <Foo>.\n</track_workplan>\n"
            "</track>\n"
            "<draft_plan>\n## Why\n\nUse `a && b` on <Foo>.\n</draft_plan>\n"
            "</tool_call>\n"
            "</message>\n"
            '<message index="4" role="tool">\n\n</message>\n'
            "</planner_transcript>\n\n"
            # Last: after the draft it is about.
            f"<review>\n{REVISION_FEEDBACK}\n</review>"
        )

    def test_its_prompt_limits_the_revision_to_the_points_it_acts_on(self):
        flat = " ".join(_system(_config(), REVISER_PROMPT).split())

        assert "Deal with every **blocking** point in <review>" in flat
        assert "Change only what a point you act on requires" in flat
        assert "never widen the scope of the plan because the review asked" in flat
        assert "run its experiment with your read tools" in flat
        assert "Always finish with `decision: plan_ready`" in flat
        assert "do not say what changed, and do not mention the review" in flat
        assert "post a question" not in flat

    def test_its_prompt_lets_it_drop_a_point_that_does_not_block(self):
        flat = " ".join(_system(_config(), REVISER_PROMPT).split())

        assert (
            "Then take each **non-blocking** point. Apply it when it makes the plan better "
            "inside the scope of the work item."
        ) in flat
        assert (
            "a non-blocking point you do not apply gets no entry under **Assumptions**"
            in flat
        )

    def test_its_prompt_says_what_to_do_with_a_point_it_can_not_meet(self):
        flat = " ".join(_system(_config(), REVISER_PROMPT).split())

        assert (
            "When a blocking point can't be met without widening the scope of the work item, "
            "or without an answer that only a person can give, do not change the plan for it."
        ) in flat
        assert "state the decision and the reason under **Assumptions**" in flat
        # The Assumptions section is copied to the readiness feedback, so an entry is not written twice.
        assert (
            "add what is missing to that entry, and do not write a second one" in flat
        )
        assert "leave it as it is" in flat

    def test_its_prompt_has_the_rules_of_the_planner_for_the_plan(self):
        config = _config()
        planner = _system(config, PLANNER_PROMPT)
        reviser = _system(config, REVISER_PROMPT)
        # From the plan format to the last rule for the announcement. What follows in the planner's prompt says when
        # to announce a revision after answers, which the reviser never does.
        rules = planner[
            planner.index("## Plan format") : planner.index(
                "Return an announcement only on a run"
            )
        ]

        assert "## Tracks" in rules
        assert "## Notifying the author" in rules
        assert rules in reviser


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestWorkplanV200PromptVariables:
    """The check that an agent component runs when the flow starts: its inputs are the variables of its prompt."""

    @pytest.mark.parametrize(
        "name",
        ["planner", "re_planner", "falsifier", "re_falsifier", "scorer", "re_scorer"],
    )
    def test_an_agent_binds_the_variables_of_its_prompt(self, name):
        config = _config()
        flow = Flow(
            config=config,
            workflow_id="1",
            workflow_metadata={"git_url": "https://gitlab.com/a/b", "git_sha": "abc"},
            workflow_type=GLReportingEventContext.from_workflow_definition(FLOW_NAME),
            user=CloudConnectorUser(
                authenticated=True, claims=UserClaims(scopes=["duo_agent_platform"])
            ),
            prompt_registry=LocalPromptRegistry.from_local_yaml(
                prompt_template_factories={},
                model_factories={},
                internal_event_client=Mock(spec=InternalEventsClient),
                model_limits=ConfigModelLimits(),
                custom_models_enabled=False,
            ),
        )
        component = _component(config, name)
        inputs = IOKey.parse_keys(component["inputs"])
        optional = {key.template_variable_name for key in inputs if key.optional}
        bound = {key.template_variable_name for key in inputs} - optional
        # pylint: disable=protected-access  # the registry and the exemptions that the component's own check uses
        read = flow._flow_prompt_registry.get_required_variables(
            component["prompt_id"], None
        )
        read -= AgentComponentBase._RUNTIME_INJECTED_VARS | optional
        # pylint: enable=protected-access

        assert read == bound


class TestWorkplanV200Steps:
    def test_no_agent_can_write_the_plan_or_create_work_items(self):
        for component in _config().components:
            assert not WRITE_TOOLS & set(_tool_names(component)), component["name"]

    def test_no_component_has_the_generic_graphql_tool(self):
        for component in _config().components:
            assert GRAPHQL_TOOL not in _tool_names(component), component["name"]

    def test_the_verdict_is_computed_by_the_deterministic_tool(self):
        verdict = _component(_config(), "verdict")

        assert verdict["type"] == "DeterministicStepComponent"
        assert verdict["tool_name"] == "workplan_readiness_verdict"
        assert verdict["inputs"] == [
            {"from": "context:scorer.final_answer", "as": "scorer", "optional": True},
            {
                "from": "context:falsifier.final_answer",
                "as": "falsifier",
                "optional": True,
            },
            {"from": "context:planner.final_answer.plan", "as": "plan"},
            {
                "from": "context:planner.final_answer.announcement",
                "as": "announcement",
                "optional": True,
            },
            {
                "from": "context:inputs.agent_platform_resource_context.work_item_web_url",
                "as": "work_item_url",
                "optional": True,
            },
            # The second round. All three are missing on the first run.
            {
                "from": "context:re_planner.final_answer",
                "as": "revision",
                "optional": True,
            },
            {
                "from": "context:re_scorer.final_answer",
                "as": "revised_scorer",
                "optional": True,
            },
            {
                "from": "context:re_falsifier.final_answer",
                "as": "revised_falsifier",
                "optional": True,
            },
        ]

    def test_one_step_writes_the_plan_the_score_and_the_feedback(self):
        write_plan = _component(_config(), "write_plan")

        assert write_plan["type"] == "DeterministicStepComponent"
        assert write_plan["tool_name"] == "update_work_item"
        assert write_plan["inputs"] == [
            WORK_ITEM_URL,
            {"from": "context:planner.final_answer.plan", "as": "agent_plan"},
            {
                "from": "context:verdict.tool_responses.score",
                "as": "readiness_score",
                "optional": True,
            },
            {
                "from": "context:verdict.tool_responses.feedback",
                "as": "readiness_score_feedback",
                "optional": True,
            },
        ]

    def test_the_announcement_is_posted_as_a_plain_thread(self):
        announce = _component(_config(), "announce")

        assert announce["type"] == "DeterministicStepComponent"
        assert announce["tool_name"] == "create_work_item_note"
        assert announce["inputs"] == [
            WORK_ITEM_URL,
            {"from": "context:verdict.tool_responses.announcement", "as": "body"},
            {"from": "false", "as": "internal", "literal": True},
            {"from": "true", "as": "start_discussion", "literal": True},
        ]

    def test_the_second_write_step_is_the_first_one_with_the_revised_plan(self):
        config = _config()
        first = _component(config, "write_plan")
        sources = {
            "context:planner.final_answer.plan": "context:re_planner.final_answer.plan"
        }

        assert _component(config, "re_write_plan") == {
            **first,
            "name": "re_write_plan",
            "inputs": [
                {**i, "from": sources.get(i["from"], i["from"])}
                for i in first["inputs"]
            ],
        }


class TestWorkplanV200MatchesV130OutsideChanges:
    @pytest.mark.parametrize(
        "name",
        ["research", "research_gate", "plan_gate", "context_gate"],
    )
    def test_component_matches_1_3_0(self, name):
        assert _component(_config(), name) == _component(
            _config(PREVIOUS_VERSION), name
        )

    def test_the_publish_step_differs_only_by_the_revised_plan_and_its_tracks(self):
        publish = _component(_config(), "publish_tracks")
        previous = _component(_config(PREVIOUS_VERSION), "publish_tracks")
        # Next to the first plan's tracks, which still come from the planner: the tool picks.
        added = [
            {
                "from": "context:re_planner.final_answer.plan",
                "as": "revised_plan",
                "optional": True,
            },
            {
                "from": "context:re_planner.final_answer.tracks",
                "as": "revised_tracks",
                "optional": True,
            },
        ]

        assert publish == {**previous, "inputs": [*previous["inputs"], *added]}

    def test_the_planner_differs_only_by_its_schema_and_the_write_tool(self):
        planner = copy.deepcopy(_component(_config(), "planner"))
        previous = copy.deepcopy(_component(_config(PREVIOUS_VERSION), "planner"))
        previous["toolset"].remove("update_work_item")
        previous["response_schema_id"] = "workplan_decision"
        previous["response_schema_version"] = "^2.0.0"

        assert planner == previous

    def test_the_research_prompt_differs_only_by_the_question_partials(self):
        prompt_id = "workplan_research_prompt"
        previous = (
            _system(_config(PREVIOUS_VERSION), prompt_id)
            .replace(
                "4. Resolve as much ambiguity as you can yourself (see below), recording\n"
                "  every finding and decision in `findings` as you go - keep it current\n"
                "  on every turn, not just your last one.",
                "4. Settle what the work item, its comments and the codebase answer\n"
                "  (see below), recording every finding and decision in `findings` as\n"
                "  you go - keep it current on every turn, not just your last one.",
            )
            .replace(
                "resolving_ambiguity/1.0.0.jinja", "resolving_ambiguity/1.1.0.jinja"
            )
            .replace("asking_a_question/1.0.0.jinja", "asking_a_question/1.1.0.jinja")
        )
        system, closing = _system(_config(), prompt_id).split("\n## This stage\n")

        assert system.rstrip() == previous.rstrip()
        assert closing.count("\n- ") == 5

    @pytest.mark.parametrize(
        "prompt_id", ["workplan_research_prompt", "workplan_planner_prompt"]
    )
    def test_the_question_stages_include_the_1_1_0_partials(self, prompt_id):
        system = _system(_config(), prompt_id)

        assert "resolving_ambiguity/1.1.0.jinja" in system
        assert "asking_a_question/1.1.0.jinja" in system
        assert "resolving_ambiguity/1.0.0" not in system
        assert "asking_a_question/1.0.0" not in system

    @pytest.mark.parametrize(
        "partial_name", ["resolving_ambiguity", "asking_a_question"]
    )
    def test_the_question_partials_have_no_template_logic(self, partial_name):
        partial = (
            Path(__file__).resolve().parents[1]
            / f"prompts/partials/{partial_name}/1.1.0.jinja"
        )
        text = partial.read_text(encoding="utf-8")

        assert "{%" not in text
        assert "{{" not in text


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestWorkplanV200StepsRun:
    """The deterministic steps of the config, run in a real graph with the real verdict tool."""

    async def _first_round(self, user, context: dict | None = None) -> dict:
        """The flow state after the first run of the verdict step."""
        after, *_ = await _run_steps(user, ("verdict",), context or FIRST_ROUND)
        return after

    @pytest.mark.asyncio
    async def test_the_score_and_the_feedback_reach_the_write(self, dws_user):
        context, write, _, announce = await _run_steps(
            dws_user, PUBLISH, UNREVIEWED | _reviewed(SCORER_ANSWER)
        )

        written = _written(write)
        assert context["verdict"]["tool_responses"]["verdict"] == "plan is ready"
        assert _bound(written, "write_plan") == {
            "url": URL,
            "agent_plan": "## Why",
            "readiness_score": 80,
            "readiness_score_feedback": "1. **non-blocking** Add the migration test.",
        }
        assert _widget_input(written) == {
            "content": "## Why",
            "readinessScore": 80,
            "readinessScoreFeedback": "1. **non-blocking** Add the migration test.",
        }
        assert _bound(announce.await_args.kwargs, "announce") == {
            "url": URL,
            "body": "@dev ready\n\n**Readiness: High (plan is ready).** "
            "The review has 1 non-blocking point. To read them, open the "
            f"[readiness details panel]({URL}?show=readiness).",
            "internal": False,
            "start_discussion": True,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scorer_answer", "reason"),
        [
            pytest.param(
                {"dimensions": {}},
                "The review can't be scored. Invalid fields: dimensions.completeness, "
                "dimensions.coverage, dimensions.feasibility, dimensions.groundedness, "
                "dimensions.specificity",
                id="unreadable_review",
            ),
            pytest.param(
                None, "The plan was not reviewed.", id="reviewers_did_not_run"
            ),
        ],
    )
    async def test_an_unscored_plan_is_written_without_a_score_or_feedback(
        self, dws_user, scorer_answer, reason
    ):
        context, write, _, announce = await _run_steps(
            dws_user,
            PUBLISH,
            UNREVIEWED | (_reviewed(scorer_answer) if scorer_answer else {}),
        )

        assert context["verdict"]["execution_result"] == "success"
        assert context["verdict"]["tool_responses"]["unscored"] == reason
        assert _written(write)["url"] == URL
        assert _widget_input(_written(write)) == {"content": "## Why"}
        assert announce.await_args.kwargs["body"] == "@dev ready"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scorer_answer", "to"),
        [
            pytest.param(BLOCKED, "re_planner", id="a_blocking_point"),
            pytest.param(NOT_BLOCKED, "write_plan", id="no_blocking_point"),
            pytest.param(None, "write_plan", id="not_scored"),
        ],
    )
    async def test_the_verdict_step_picks_the_round(self, dws_user, scorer_answer, to):
        context = await self._first_round(
            dws_user,
            {
                "planner": {"final_answer": {"plan": "## Why"}},
                **(
                    {"scorer": {"final_answer": scorer_answer}} if scorer_answer else {}
                ),
            },
        )

        assert _route("verdict", context) == to

    @pytest.mark.asyncio
    async def test_a_verdict_step_without_a_plan_aborts(self, dws_user):
        context = await self._first_round(
            dws_user, {"planner": {"final_answer": {"plan": None}}}
        )

        assert context["verdict"]["execution_result"] == "failed"
        assert _route("verdict", context) == "abort"

    @pytest.mark.asyncio
    async def test_the_reviser_gets_the_blocking_points_of_the_first_round(
        self, dws_user
    ):
        context = await self._first_round(
            dws_user,
            {
                "planner": {
                    "final_answer": {"plan": "## Why\n\n## Assumptions\n\n- One."}
                },
                "scorer": {"final_answer": BLOCKED},
            },
        )
        review = next(
            key
            for key in IOKey.parse_keys(_component(_config(), "re_planner")["inputs"])
            if key.alias == "review"
        )

        assert review.value_from_state(_state(context)) == REVISION_FEEDBACK

    @pytest.mark.asyncio
    async def test_a_plan_without_a_blocking_point_is_published_as_it_is(
        self, dws_user
    ):
        context = FIRST_ROUND | {"scorer": {"final_answer": NOT_BLOCKED}}

        _, write, publish, announce = await _run_steps(dws_user, PUBLISH, context)

        assert _written(write)["agent_plan"] == "## Draft"
        assert _written(write)["readiness_score"] == 100
        assert _keys(publish) == ["draft"]
        assert announce.await_args.kwargs["body"] == (
            "@dev draft\n\n**Readiness: High (plan is ready).**"
        )

    @pytest.mark.asyncio
    async def test_the_second_run_publishes_the_revised_plan_with_its_own_score(
        self, dws_user
    ):
        first = await self._first_round(dws_user)
        assert first["verdict"]["tool_responses"]["score"] == 75
        assert _route("verdict", first) == "re_planner"

        context, write, publish, announce = await _run_steps(
            dws_user, PUBLISH_REVISED, first | SECOND_ROUND_ANSWERS
        )

        assert _route("verdict", context) == "re_write_plan"
        written = _written(write)
        assert written["agent_plan"] == "## Revised"
        assert written["readiness_score"] == 100
        assert written["readiness_score_feedback"] == ""
        assert _keys(publish) == ["revised"]
        assert announce.await_args.kwargs["body"] == (
            "@dev drafted\n\n**Readiness: High (plan is ready).**"
        )

    @pytest.mark.asyncio
    async def test_a_revised_plan_that_is_still_blocked_is_published(self, dws_user):
        first = await self._first_round(dws_user)

        context, write, _, _ = await _run_steps(
            dws_user,
            PUBLISH_REVISED,
            first | SECOND_ROUND_ANSWERS | {"re_scorer": {"final_answer": BLOCKED}},
        )

        # Not back to the reviser: there is one revision.
        assert _route("verdict", context) == "re_write_plan"
        assert _written(write)["agent_plan"] == "## Revised"
        assert _written(write)["readiness_score"] == 75
        assert _written(write)["readiness_score_feedback"] == REVISION_FEEDBACK

    @pytest.mark.asyncio
    # No route leads here: a plan of the reviser is always reviewed. The verdict still covers it.
    @pytest.mark.parametrize("decision", ["plan_ready", "ask_question"])
    async def test_a_revised_plan_without_a_review_keeps_nothing_of_the_first_score(
        self, dws_user, decision
    ):
        first = await self._first_round(dws_user)
        answer = SECOND_ROUND_ANSWERS["re_planner"]["final_answer"]
        second_round = {"re_planner": {"final_answer": answer | {"decision": decision}}}

        context, write, _, announce = await _run_steps(
            dws_user, PUBLISH_REVISED, first | second_round
        )

        # Flow state merges the second result into the first field by field.
        result = context["verdict"]["tool_responses"]
        assert result["unscored"] == "The plan was not reviewed."
        assert result["score"] is None
        assert result["feedback"] is None
        assert _route("verdict", context) == "re_write_plan"
        assert _written(write)["agent_plan"] == "## Revised"
        assert _written(write).get("readiness_score") is None
        assert _written(write).get("readiness_score_feedback") is None
        assert announce.await_args.kwargs["body"] == "@dev drafted"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("decision", ["plan_ready", "ask_question"])
    async def test_a_second_round_without_a_plan_publishes_the_first_plan(
        self, dws_user, decision
    ):
        first = await self._first_round(dws_user)
        no_plan = {"re_planner": {"final_answer": {"decision": decision}}}

        context, write, publish, _ = await _run_steps(
            dws_user, PUBLISH, first | no_plan
        )

        assert _route("verdict", context) == "write_plan"
        assert _written(write)["agent_plan"] == "## Draft"
        assert _written(write)["readiness_score"] == 75
        assert _keys(publish) == ["draft"]
