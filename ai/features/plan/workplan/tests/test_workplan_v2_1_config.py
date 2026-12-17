# pylint: disable=file-naming-for-tests
"""Guards for the workplan flow's 2.1.0 config: 2.0.0 with a reviser that can ask.

2.1.0 is a copy of 2.0.0 with these changes:

-   ``re_planner`` has the planner's pinned ``create_work_item_note`` and the
    1.1.0 question partials. It asks about a point of the review, blocking or
    not, that it can't settle from the work item, its comments or the code,
    or whose answer changes what gets built. It then returns ``ask_question``
    and no plan. It still runs only when a point blocks. The partials have
    no stage conditionals, so its prompt ends with the planner's "This
    stage" section, and it binds no ``stage``.
-   The reviser's router is unchanged: an answer without a plan goes to the
    verdict. The verdict binds ``reviser_can_ask`` and answers ``ask`` for such
    an answer, which routes to the new ``revise_gate``. The gate sends the
    reply to the reviser.
-   Nothing is written before the pause: the write steps come after the second
    review, as in 2.0.0.
-   ``re_score_fetch`` and ``re_score_fetch_notes`` read the work item and its
    comments again before the second review, because the answers given during
    the pause are comments. ``re_falsifier`` and ``re_scorer`` read these.

Everything else must match 2.0.0 exactly, so the two versions differ only by
the pause.
"""

from typing import cast
from unittest.mock import MagicMock, Mock

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.features.plan.workplan.components.workplan_readiness import (
    WorkplanReadinessVerdict,
)
from ai_gateway.config import Config, ConfigModelLimits
from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import InMemoryPromptRegistry
from ai_gateway.prompts.base import Prompt, jinja2_formatter
from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas.inline_registry import InlineResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.catalog import CatalogItems
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponentBase,
)
from duo_workflow_service.agent_platform.v1.components.base import BaseComponent
from duo_workflow_service.agent_platform.v1.components.deterministic_step.component import (
    DeterministicStepComponent,
)
from duo_workflow_service.agent_platform.v1.flows.base import Flow
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.graph_builder import (
    FlowGraphBuilder,
)
from duo_workflow_service.agent_platform.v1.routers.router import Router
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.agent_platform.v1.state.base import IOKey
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tools.toolset import Toolset
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient

FLOW_NAME = "workplan"
FLOW_VERSION = "2.1.0"
PREVIOUS_VERSION = "2.0.0"
REVISER_PROMPT = "workplan_re_planner_prompt"

COMMENT_TOOL = {"create_work_item_note": {"internal": False, "start_discussion": True}}
STAGE = {"from": "planner", "as": "stage", "literal": True}
CAN_ASK = {"from": "true", "as": "reviser_can_ask", "literal": True}
# The first round's fetch, and the step that runs it again for the second round.
SECOND_FETCH = {
    "score_fetch": "re_score_fetch",
    "score_fetch_notes": "re_score_fetch_notes",
}
ADDED = {"revise_gate", *SECOND_FETCH.values()}
CHANGED = {"re_planner", "re_falsifier", "re_scorer", "verdict"}
PARTIALS = (
    "{% include 'workplan/partials/resolving_ambiguity/1.1.0.jinja' %}",
    "{% include 'workplan/partials/asking_a_question/1.1.0.jinja' %}",
)

BLOCKED = {
    "dimensions": dict.fromkeys(
        ("coverage", "groundedness", "specificity", "feasibility", "completeness"), 20
    ),
    "items": [{"text": "Add the test.", "blocking": True, "evidence": "`a.rb`"}],
}
FIRST_ROUND = {
    "planner": {"final_answer": {"plan": "## Draft", "announcement": "@dev draft"}},
    "scorer": {"final_answer": BLOCKED},
    "falsifier": {"final_answer": {"defect_class": "none"}},
}
ASKED = {"re_planner": {"final_answer": {"decision": "ask_question"}}}
REVISED = {
    "re_planner": {"final_answer": {"decision": "plan_ready", "plan": "## Revised"}}
}


def _config(version: str = FLOW_VERSION) -> FlowConfig:
    return FlowConfig.from_yaml_config(FLOW_NAME, version)


def _components(version: str = FLOW_VERSION) -> dict[str, dict]:
    return {c["name"]: c for c in _config(version).components}


def _routers(version: str = FLOW_VERSION) -> dict[str, dict]:
    return {r["from"]: r for r in _config(version).routers}


def _system(prompt_id: str, version: str = FLOW_VERSION) -> str:
    prompt = next(p for p in _config(version).prompts or [] if p.prompt_id == prompt_id)
    assert prompt.prompt_template is not None
    text = prompt.prompt_template["system"]
    assert isinstance(text, str)
    return text


def _state(context: dict) -> FlowState:
    return cast(
        FlowState,
        {
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": {},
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
    config = _routers()[name]
    if "to" in config:
        return config["to"]

    condition = config["condition"]
    router = Router(
        from_component=_stub(name),
        input=condition["input"],
        to_component={key: _stub(to) for key, to in condition["routes"].items()},
    )
    return router.route(_state(context))


def _path(context: dict, start: str, stop: str) -> list[str]:
    steps = [start]
    while steps[-1] not in ("end", "abort", stop):
        steps.append(_route(steps[-1], context))
    return steps


def _succeeded(*names: str) -> dict:
    return {name: {"execution_result": "success"} for name in names}


async def _run_verdict(user, context: dict) -> dict:
    """Run the config's verdict step in a real graph, with the real tool and its argument schema."""
    tools = {"workplan_readiness_verdict": WorkplanReadinessVerdict(metadata={})}
    toolset = Mock(spec=Toolset)
    toolset.__getitem__ = lambda _self, name: tools[name]
    toolset.__contains__ = lambda _self, name: name in tools
    toolset.resolve_tool_args.side_effect = lambda _name, args, **_kwargs: args
    step = DeterministicStepComponent(
        **_components()["verdict"],
        flow_id="1",
        flow_type=GLReportingEventContext.from_workflow_definition(FLOW_NAME),
        user=user,
        toolset=toolset,
        internal_event_client=Mock(spec=InternalEventsClient),
    )
    router = Mock()
    router.route.return_value = END
    graph = StateGraph(FlowState)
    step.attach(graph, router)
    graph.set_entry_point(step.__entry_hook__())

    result = await graph.compile().ainvoke(_state(context))
    return result["context"]


class TestWorkplanV210DiffersOnlyByThePause:
    def test_it_adds_the_gate_and_the_second_fetch(self):
        assert set(_components()) - set(_components(PREVIOUS_VERSION)) == ADDED
        assert set(_components(PREVIOUS_VERSION)) <= set(_components())

    def test_every_other_component_matches_2_0_0(self):
        previous = _components(PREVIOUS_VERSION)
        current = _components()

        for name in set(previous) - CHANGED:
            assert current[name] == previous[name], name

    def test_every_other_router_matches_2_0_0(self):
        previous = _routers(PREVIOUS_VERSION)
        current = _routers()

        assert set(current) - set(previous) == ADDED
        for name in set(previous) - {"verdict", "re_planner"}:
            assert current[name] == previous[name], name

    def test_every_other_prompt_matches_2_0_0(self):
        previous = {p.prompt_id: p for p in _config(PREVIOUS_VERSION).prompts or []}
        current = {p.prompt_id: p for p in _config().prompts or []}

        assert set(current) == set(previous)
        for prompt_id in set(previous) - {REVISER_PROMPT}:
            assert current[prompt_id] == previous[prompt_id], prompt_id
        # The reviser's user message, which shows the planner's history and the review, is the same too.
        reviser, before = current[REVISER_PROMPT], previous[REVISER_PROMPT]
        assert reviser.prompt_template is not None
        assert before.prompt_template is not None
        assert reviser.prompt_template["user"] == before.prompt_template["user"]

    def test_the_flow_inputs_and_the_entry_point_match_2_0_0(self):
        assert _config().flow == _config(PREVIOUS_VERSION).flow
        assert _config().include == _config(PREVIOUS_VERSION).include


class TestWorkplanV210Reviser:
    def test_it_is_the_reviser_of_2_0_0_that_can_post_a_question(self):
        before = _components(PREVIOUS_VERSION)["re_planner"]

        assert _components()["re_planner"] == {
            **before,
            "toolset": [*before["toolset"], COMMENT_TOOL],
        }

    def test_it_asks_with_the_tools_of_the_planner_but_binds_no_stage(self):
        components = _components()

        assert components["re_planner"]["toolset"] == components["planner"]["toolset"]
        # Only `requesting_context` reads the stage, and the reviser does not include it.
        assert STAGE in components["planner"]["inputs"]
        assert STAGE not in components["re_planner"]["inputs"]

    def test_it_returns_the_planners_schema_which_has_the_question_decision(self):
        components = _components()

        for key in ("response_schema_id", "response_schema_version"):
            assert components["re_planner"][key] == components["planner"][key]

    def test_its_prompt_includes_the_question_partials_of_the_planner(self):
        system = _system(REVISER_PROMPT)

        for partial in PARTIALS:
            assert system.count(partial) == 1
            assert partial in _system("workplan_planner_prompt")
        # A request for more context sends the run back to research, which the reviser has no route to.
        assert "requesting_context" not in system

    def test_its_prompt_no_longer_says_that_it_can_not_pause(self):
        system = _system(REVISER_PROMPT)

        assert "can't pause" in _system(REVISER_PROMPT, PREVIOUS_VERSION)
        assert "can't pause" not in system
        assert "Always finish with `decision: plan_ready`" not in system

    def test_its_prompt_asks_about_any_point_that_needs_a_person(self):
        system = " ".join(_system(REVISER_PROMPT).split())

        assert (
            "Ask about a point of <review>, blocking or not, in these two cases:"
            in system
        )
        # What the reviser can't settle is asked about, also when it does not change what gets built.
        assert "**You can't settle it.**" in system
        assert (
            "the work item, its comments and the code do not give you, so only "
            "a person has it. This holds whether or not the answer changes what "
            "gets built." in system
        )
        assert "**The answer changes what gets built.**" in system
        assert (
            "When a blocking point can't be met without an answer that only a "
            "person can give, ask" in system
        )
        # A point that does not block is asked about on the same conditions.
        assert (
            "When you can't settle it from the work item, its comments or the "
            "code, or its answer changes what gets built and the work item and "
            "its comments do not state it, ask, as for a blocking point." in system
        )
        assert "you never ask about one" not in system

    def test_its_prompt_keeps_the_other_decisions_with_the_reviser(self):
        system = " ".join(_system(REVISER_PROMPT).split())

        # Widening the scope is not a question, and neither is the wording of the plan.
        assert "do not change the plan for it and do not ask" in system
        assert (
            "Settle every other point yourself: one that the code answers, one "
            "with a standard engineering convention, and one that only changes "
            "how the plan is worded." in system
        )
        # Only the verdict starts the second round, so a review with no blocking point asks nothing.
        assert _routers()["verdict"]["condition"]["routes"]["revise"] == "re_planner"

    def test_its_scope_rule_overrides_the_scope_entry_of_the_partial(self):
        system = " ".join(_system(REVISER_PROMPT).split())
        rendered = " ".join(
            jinja2_formatter(
                _system(REVISER_PROMPT),
                workspace_agent_skills=None,
                has_workspace_agents=False,
            ).split()
        )

        # The partial tells every stage to ask about scope, and the procedure tells the reviser not to.
        assert "**Scope** - whether a related change or edge case is part" in rendered
        assert "do not change the plan for it and do not ask" in rendered
        # So the prompt says which one wins, and when a scope question is still asked.
        assert (
            "The scope rule of the procedure overrides the **Scope** entry of "
            '"Resolving ambiguity".' in system
        )
        assert (
            "A point that asks for work the work item and its comments do not "
            "mention is outside the scope" in system
        )
        assert (
            "Ask about scope only when the work item or a comment names the "
            "thing and leaves open whether it is part of this work." in system
        )

    def test_its_cant_settle_case_overrides_two_rules_of_the_partials(self):
        system = " ".join(_system(REVISER_PROMPT).split())
        rendered = " ".join(
            jinja2_formatter(
                _system(REVISER_PROMPT),
                workspace_agent_skills=None,
                has_workspace_agents=False,
            ).split()
        )

        # The partials tell every stage to ask only about what changes what gets built, and the reviser's first
        # case says to ask whether or not it does.
        assert "Only post about gaps that both (a) change what gets built" in rendered
        assert "Interpretations that differ only in how the work is done" in rendered
        assert (
            "This holds whether or not the answer changes what gets built." in rendered
        )
        # So the prompt says which one wins, and that a point the reviser can settle stays with it.
        assert (
            "The first case above overrides two rules of the sections below: the "
            "condition that a question is posted only about a gap that changes "
            'what gets built, and the entry of "Resolving ambiguity" that tells '
            "you to decide what differs only in how the work is done." in system
        )
        assert (
            "Ask about a point you can't settle even when its answer only "
            "changes how the work is done. A point you can settle is still "
            "yours to decide." in system
        )

    def test_its_prompt_keeps_the_draft_and_the_review_out_of_a_question(self):
        system = " ".join(_system(REVISER_PROMPT).split())

        assert (
            "never mention the draft, the plan, the review or a point of it" in system
        )

    def test_its_prompt_turns_a_skipped_question_into_an_assumption(self):
        system = " ".join(_system(REVISER_PROMPT).split())

        assert "A question that was skipped is answered" in system
        assert "Do not ask it again" in system
        assert "Take the option you recommended" in system

    def test_its_prompt_renders_the_question_format_for_the_planning_stage(self):
        rendered = jinja2_formatter(
            _system(REVISER_PROMPT),
            workspace_agent_skills=None,
            has_workspace_agents=False,
        )

        assert "json:duo-question" in rendered
        assert "decision: ask_question" in rendered
        # The research stage's decision.
        assert "needs_input" not in rendered

    def test_its_prompt_ends_with_the_terms_of_the_planning_stage(self):
        # The question partials have no stage conditionals: they point at this section. The reviser asks as the
        # planner does, so it names the planner's terms.
        _, closing = _system(REVISER_PROMPT).split("\n## This stage\n")
        _, planner_closing = _system("workplan_planner_prompt").split(
            "\n## This stage\n"
        )

        assert closing == planner_closing

    def test_its_prompt_still_has_the_rules_of_the_planner_for_the_plan(self):
        planner = _system("workplan_planner_prompt")
        rules = planner[
            planner.index("## Plan format") : planner.index(
                "Return an announcement only on a run"
            )
        ]

        assert rules in _system(REVISER_PROMPT)

    @pytest.mark.usefixtures("mock_duo_workflow_service_container")
    def test_it_binds_the_variables_of_its_prompt(self):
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
        inputs = IOKey.parse_keys(_components()["re_planner"]["inputs"])
        optional = {key.template_variable_name for key in inputs if key.optional}
        bound = {key.template_variable_name for key in inputs} - optional
        # pylint: disable=protected-access  # the registry and the exemptions that the component's own check uses
        read = flow._flow_prompt_registry.get_required_variables(REVISER_PROMPT, None)
        read -= AgentComponentBase._RUNTIME_INJECTED_VARS | optional
        # pylint: enable=protected-access

        assert "stage" not in bound
        assert read == bound


class TestWorkplanV210Gate:
    def test_it_is_the_plan_gate_that_answers_into_the_reviser(self):
        components = _components()
        gate = components["revise_gate"]

        assert gate == {
            **components["plan_gate"],
            "name": "revise_gate",
            "sends_response_to": "re_planner",
            "message_template": gate["message_template"],
        }
        # GitLab resumes this gate with the answers. `context_gate` is the one it resumes with the goal.
        assert gate["name"] != "context_gate"

    def test_its_message_says_why_the_questions_come_after_the_draft(self):
        message = " ".join(_components()["revise_gate"]["message_template"].split())

        assert "The review of the drafted plan raised" in message
        assert "reply and resolve each one" in message

    def test_only_the_verdict_and_the_gate_route_into_the_reviser(self):
        into_the_reviser = sorted(
            name
            for name, router in _routers().items()
            if "re_planner"
            in (
                router.get("to"),
                *router.get("condition", {}).get("routes", {}).values(),
            )
        )

        assert into_the_reviser == ["revise_gate", "verdict"]

    def test_only_the_verdict_pauses_the_revision(self):
        into_the_gate = [
            name
            for name, router in _routers().items()
            if "revise_gate" in router.get("condition", {}).get("routes", {}).values()
            or router.get("to") == "revise_gate"
        ]

        assert into_the_gate == ["verdict"]


class TestWorkplanV210SecondFetch:
    @pytest.mark.parametrize(("first", "second"), SECOND_FETCH.items())
    def test_it_is_the_fetch_of_the_first_round(self, first, second):
        components = _components()

        assert components[second] == {**components[first], "name": second}

    @pytest.mark.parametrize("name", ["re_falsifier", "re_scorer"])
    def test_a_reviewer_of_the_second_round_reads_it(self, name):
        before = _components(PREVIOUS_VERSION)[name]

        def second(source: str) -> str:
            for first, again in SECOND_FETCH.items():
                if source == f"context:{first}.tool_responses":
                    return f"context:{again}.tool_responses"
            return source

        expected = [{**i, "from": second(i["from"])} for i in before["inputs"]]
        assert _components()[name] == {**before, "inputs": expected}
        assert expected != before["inputs"]


class TestWorkplanV210Routes:
    def test_the_verdict_adds_the_route_to_the_gate(self):
        before = _routers(PREVIOUS_VERSION)["verdict"]["condition"]
        routes = _routers()["verdict"]["condition"]["routes"]

        assert _routers()["verdict"]["condition"]["input"] == before["input"]
        assert routes == {**before["routes"], "ask": "revise_gate"}

    def test_the_reviser_still_routes_on_its_plan(self):
        before = _routers(PREVIOUS_VERSION)["re_planner"]["condition"]
        condition = _routers()["re_planner"]["condition"]

        assert condition == {
            **before,
            "routes": {**before["routes"], "default_route": "re_score_fetch"},
        }

    def test_a_question_pauses_the_run_before_anything_is_written(self):
        # Without a plan the reviser's answer reaches the verdict, which names the next step.
        assert _route("re_planner", ASKED) == "verdict"

        paused = {**ASKED, "verdict": {"tool_responses": {"next_step": "ask"}}}
        assert _path(paused, "verdict", "re_planner") == [
            "verdict",
            "revise_gate",
            "re_planner",
        ]

    def test_the_plan_after_the_answers_is_reviewed_against_a_new_fetch(self):
        context = {
            **REVISED,
            **_succeeded(*SECOND_FETCH.values()),
            "verdict": {"tool_responses": {"next_step": "publish_revised"}},
        }

        assert _path(context, "re_planner", "re_write_plan") == [
            "re_planner",
            "re_score_fetch",
            "re_score_fetch_notes",
            "re_falsifier",
            "re_scorer",
            "verdict",
            "re_write_plan",
        ]

    @pytest.mark.parametrize(
        ("fetched", "failed", "path"),
        [
            pytest.param(
                (),
                "re_score_fetch",
                ["re_planner", "re_score_fetch", "verdict"],
                id="the_work_item",
            ),
            pytest.param(
                ("re_score_fetch",),
                "re_score_fetch_notes",
                ["re_planner", "re_score_fetch", "re_score_fetch_notes", "verdict"],
                id="the_notes",
            ),
        ],
    )
    def test_a_failed_second_fetch_reaches_the_verdict(self, fetched, failed, path):
        # As in the first round: the verdict then publishes the revised plan unscored.
        context = {
            **REVISED,
            **_succeeded(*fetched),
            failed: {"execution_result": "failed"},
        }

        assert _path(context, "re_planner", "verdict") == path


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestWorkplanV210VerdictStep:
    """The verdict step of the config, run in a real graph with the real tool."""

    def test_it_tells_the_tool_that_the_reviser_can_ask(self):
        before = _components(PREVIOUS_VERSION)["verdict"]

        assert _components()["verdict"] == {
            **before,
            "inputs": [*before["inputs"], CAN_ASK],
        }

    @pytest.mark.asyncio
    async def test_a_question_of_the_reviser_routes_to_the_gate(self, dws_user):
        context = await _run_verdict(dws_user, FIRST_ROUND | ASKED)

        assert context["verdict"]["execution_result"] == "success"
        assert context["verdict"]["tool_responses"]["next_step"] == "ask"
        assert _route("verdict", context) == "revise_gate"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("second_round", "to"),
        [
            pytest.param({}, "re_planner", id="the_first_run"),
            pytest.param(REVISED, "re_write_plan", id="a_revised_plan"),
            pytest.param(
                {"re_planner": {"final_answer": {"decision": "plan_ready"}}},
                "write_plan",
                id="no_plan_and_no_question",
            ),
        ],
    )
    async def test_any_other_answer_is_routed_as_in_2_0_0(
        self, dws_user, second_round, to
    ):
        context = await _run_verdict(dws_user, FIRST_ROUND | second_round)

        assert _route("verdict", context) == to


class TestWorkplanV210Graph:
    @pytest.fixture(name="builder")
    def builder_fixture(self, dws_user, tool_metadata):
        container = ContainerApplication()
        container.config.from_dict(
            Config(_env_file=None, _env_prefix="AIGW_TEST").model_dump()
        )
        # The prompts of a flow are registered from its config, as `Flow` does. Building one is stubbed out: it
        # needs the model metadata of a request, and this test is about the graph.
        registry = InMemoryPromptRegistry(container.pkg_prompts.prompt_registry())
        for prompt_config in _config().prompts or []:
            registry.register_prompt(
                prompt_id=prompt_config.prompt_id,
                prompt_data=prompt_config.to_prompt_data(),
            )
        registry.get_on_behalf = MagicMock(
            return_value=Mock(spec=Prompt, binds_web_search=False, message_tpl=None)
        )
        return FlowGraphBuilder(
            tools_registry=ToolsRegistry(
                enabled_tools=["read_write_gitlab"],
                preapproved_tools=[],
                tool_metadata=tool_metadata,
                registry_flow_id=FLOW_NAME,
            ),
            prompt_registry=registry,
            schema_registry=InlineResponseSchemaRegistry(
                container.pkg_schemas.schema_registry()
            ),
            workflow_id="test-workflow-workplan-2-1-0",
            workflow_type=GLReportingEventContext.from_workflow_definition(FLOW_NAME),
            user=dws_user,
            internal_event_client=container.internal_event.client(),
            catalog_items=CatalogItems(),
        )

    def test_the_graph_compiles_with_the_gate_and_the_second_fetch(self, builder):
        compiled = builder.build(_config()).compile()

        assert isinstance(compiled, CompiledStateGraph)
        assert {
            "revise_gate#request",
            "revise_gate#fetch",
            "re_score_fetch#deterministic_step",
            "re_score_fetch_notes#deterministic_step",
        } <= set(compiled.nodes)
