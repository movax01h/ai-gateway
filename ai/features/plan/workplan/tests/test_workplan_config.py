# pylint: disable=file-naming-for-tests
"""Guards for the shipped workplan flow config.

These tests assert on the content of the shipped ``workplan/*.yml`` configs
(pinned tool options) rather than on ``FlowConfig`` machinery — generic ``FlowConfig``
behavior is covered in ``test_flow_config.py``.
"""

import json
from pathlib import Path

import pytest

from ai_gateway.prompts.base import jinja2_formatter
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.tools.work_item import CreateWorkItemNoteInput
from lib.version import resolve_version

# The flow's two AgentComponents. Shared by the classes below so a rename or a
# third stage can't leave one list behind.
AGENT_COMPONENT_NAMES = ["research", "planner"]


def shipped_versions() -> list[str]:
    """Every version shipped for the flow, taken from the config filenames."""
    config_dir = Path(__file__).resolve().parents[1] / "config"
    return sorted(path.stem for path in config_dir.glob("*.yml"))


# Every shipped version shares the same prompt partials, so each one must pin the
# same tool options.
WORKPLAN_VERSIONS = shipped_versions()


def test_shipped_versions_are_discovered():
    """A bad glob would silently parametrize the guards below into nothing."""
    assert WORKPLAN_VERSIONS, "no shipped configs found for workplan"


class TestWorkplanToolOptions:
    """Guard the workplan flow's pinned create_work_item_note tool options.

    Pinned at the flow level rather than left to the LLM, so every note either stage posts is visible to humans and
    opens a thread they can resolve, which is how the gates read "answered".
    """

    EXPECTED_OPTIONS = {"internal": False, "start_discussion": True}

    @staticmethod
    def _create_work_item_note_options(config: FlowConfig, component_name: str) -> dict:
        component = next(
            c for c in config.components if c.get("name") == component_name
        )
        for entry in component["toolset"]:
            if isinstance(entry, dict) and "create_work_item_note" in entry:
                return entry["create_work_item_note"]
        raise AssertionError(
            "create_work_item_note is not declared with pinned tool options "
            f"in {component_name}"
        )

    @pytest.mark.parametrize("version", WORKPLAN_VERSIONS)
    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_create_work_item_note_args_are_pinned(self, version, component_name):
        config = FlowConfig.from_yaml_config("workplan", version)
        assert (
            self._create_work_item_note_options(config, component_name)
            == self.EXPECTED_OPTIONS
        )

    @pytest.mark.parametrize("version", WORKPLAN_VERSIONS)
    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_pinned_option_keys_are_valid_tool_parameters(
        self, version, component_name
    ):
        # Mirrors Toolset._validate_tool_options: every pinned key must be a real
        # parameter on the tool's input schema, so a typo/rename fails fast here.
        config = FlowConfig.from_yaml_config("workplan", version)
        options = self._create_work_item_note_options(config, component_name)
        valid_fields = set(CreateWorkItemNoteInput.model_fields.keys())
        assert set(options).issubset(valid_fields)


class TestWorkplanRouterWiring:
    """Guard the workplan flow's router table.

    A typo'd route key (e.g. ``readyy`` instead of ``ready``) wouldn't be
    caught by schema validation - it would just silently fall through to
    default_route, degrading every research/planner turn to "always ask a
    human" with nothing in CI to catch it. These tests pin down the exact
    routing table instead of only spot-checking it by hand.
    """

    @staticmethod
    def _router_for(config: FlowConfig, from_component: str) -> dict:
        return next(r for r in config.routers if r["from"] == from_component)

    def test_research_router(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        router = self._router_for(config, "research")

        assert router["condition"]["input"] == "context:research.final_answer.decision"
        assert router["condition"]["routes"] == {
            "ready": "planner",
            "needs_input": "research_gate",
            "needs_context": "context_gate",
            "default_route": "research_gate",
        }

    def test_planner_router(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        router = self._router_for(config, "planner")

        assert router["condition"]["input"] == "context:planner.final_answer.decision"
        assert router["condition"]["routes"] == {
            "ask_question": "plan_gate",
            "needs_context": "context_gate",
            "plan_ready": "end",
            "default_route": "plan_gate",
        }

    @pytest.mark.parametrize(
        "gate_name,target",
        [("research_gate", "research"), ("plan_gate", "planner")],
    )
    def test_gate_resumes_into_its_own_agent(self, gate_name, target):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        router = self._router_for(config, gate_name)

        assert router["to"] == target

    # The resume after a context request carries the original goal, so it has
    # to land in research's conversation, not the planner's.
    def test_context_gate_resumes_into_research(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        router = self._router_for(config, "context_gate")
        gate = _component(config, "context_gate")

        assert router["to"] == "research"
        assert gate["sends_response_to"] == "research"

    def test_entry_point_is_research(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")

        assert config.flow.entry_point == "research"


class TestWorkplanGatesAreAnsweredExternally:
    """Replies come from the work item, so the session page must not render approval buttons for any gate."""

    @pytest.mark.parametrize("version", WORKPLAN_VERSIONS)
    @pytest.mark.parametrize(
        "gate_name", ["research_gate", "plan_gate", "context_gate"]
    )
    def test_gate_interaction_type_is_external(self, version, gate_name):
        config = FlowConfig.from_yaml_config("workplan", version)

        assert _component(config, gate_name)["interaction_type"] == "external"


class TestWorkplanQuestionToolingIsAvailable:
    """Guard the tools both stages' prompts depend on to ask a question well.

    The prompts require two things of every question comment: that it isn't a
    duplicate of one already on the work item (checked by reading the notes,
    since a run can resume days later or restart with no memory), and that it
    @mentions someone who can answer it (looked up at runtime, not templated).
    Both are prompt-only behaviors - dropping either tool from a toolset
    wouldn't fail schema validation, it would just turn the instruction into a
    hallucinated no-op, so the coupling is pinned here.
    """

    REQUIRED_TOOLS = {"get_work_item_notes", "get_current_user"}

    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_component_can_read_notes_and_identify_the_current_user(
        self, component_name
    ):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        component = next(
            c for c in config.components if c.get("name") == component_name
        )

        # Entries are either plain strings or single-key {tool: options} maps,
        # matching FlowGraphBuilder._parse_toolset.
        declared = {
            next(iter(entry)) if isinstance(entry, dict) else entry
            for entry in component["toolset"]
        }

        assert self.REQUIRED_TOOLS <= declared


SCHEMA_DEFINITIONS = Path(__file__).resolve().parents[1] / "schemas"


def _component(config: FlowConfig, component_name: str) -> dict:
    return next(c for c in config.components if c.get("name") == component_name)


def _declared_decisions(component: dict) -> list[str]:
    """Read the ``decision`` enum straight out of the component's schema."""
    schema_dir = SCHEMA_DEFINITIONS / component["response_schema_id"] / "base"
    version = resolve_version(
        [f.stem for f in schema_dir.glob("*.json")],
        component["response_schema_version"],
    )
    schema = json.loads((schema_dir / f"{version}.json").read_text())

    return schema["properties"]["decision"]["enum"]


def _rendered_system_prompt(config: FlowConfig, component: dict) -> str:
    # The stage literal the flow actually passes, not the component name -
    # a config declaring the wrong one renders the other stage's branch.
    stage = next(
        inp["from"]
        for inp in component["inputs"]
        if inp.get("as") == "stage" and inp.get("literal")
    )
    assert config.prompts is not None
    prompt = next(p for p in config.prompts if p.prompt_id == component["prompt_id"])
    system = prompt.legacy_prompt_template["system"]
    assert isinstance(system, str)

    return jinja2_formatter(
        system,
        stage=stage,
        goal="",
        research_findings="",
    )


class TestDuplicateQuestionStopDecision:
    """Guard the stage-conditional decision literal in the duplicate-question stop.

    ``asking_a_question`` is one partial rendered twice, and the keyword it
    tells the agent to stop with differs per stage. Nothing else fails if the
    two branches are swapped or a keyword is renamed: the agent would emit a
    value its response schema doesn't accept, the router would fall through to
    ``default_route``, and the flow would keep working - just always gated on a
    human. So both halves are pinned here, against the schema rather than a
    hardcoded string.
    """

    EXPECTED_DECISION = {"research": "needs_input", "planner": "ask_question"}

    # 2.0.0 names the decision in the prompt's "This stage" section instead.
    @pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_stop_names_this_stage_decision_and_the_schema_accepts_it(
        self, component_name, version
    ):
        config = FlowConfig.from_yaml_config("workplan", version)
        component = _component(config, component_name)
        expected = self.EXPECTED_DECISION[component_name]

        rendered = _rendered_system_prompt(config, component)

        assert f"`decision: {expected}`" in rendered
        assert expected in _declared_decisions(component)

        # And the other stage's keyword must not leak in: both branches of the
        # conditional rendering would look fine in isolation.
        (other,) = set(self.EXPECTED_DECISION.values()) - {expected}
        assert other not in rendered


class TestQuestionEndOfTurn:
    """The 2.0.0 planner has no ``update_work_item``, so after posting questions it must not return a plan."""

    EXPECTED = {
        "research": "You finish this stage with `decision: ready`",
        "planner": "You finish this stage by returning the plan with\n  `decision: plan_ready`",
    }

    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_2_0_0_names_how_this_stage_finishes(self, component_name):
        config = FlowConfig.from_yaml_config("workplan", "2.0.0")
        rendered = _rendered_system_prompt(config, _component(config, component_name))

        assert "do not finish this stage" in rendered
        assert self.EXPECTED[component_name] in rendered


class TestContextRequestStopDecision:
    """Guard the decision each stage stops with after requesting more context.

    GitLab tells a context request apart from a question by the gate the run
    paused at, and only ``context_gate`` resumes with the original goal. Both
    stages reach it with ``needs_context``; a wrong keyword would pause at the
    question gate instead, and the resume would carry replies, not the goal.
    """

    @pytest.mark.parametrize("component_name", AGENT_COMPONENT_NAMES)
    def test_request_stops_with_needs_context_and_routes_to_context_gate(
        self, component_name
    ):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        component = _component(config, component_name)
        rendered = _rendered_system_prompt(config, component)
        router = next(r for r in config.routers if r["from"] == component_name)

        assert "## Requesting more context" in rendered
        assert "`decision: needs_context`" in rendered
        assert "needs_context" in _declared_decisions(component)
        assert router["condition"]["routes"]["needs_context"] == "context_gate"

    # Research hands back to the planner without appending a message, so the
    # prompt is the only thing telling it that a context request was acted on.
    def test_planner_is_told_research_ran_again_after_a_context_request(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        rendered = _rendered_system_prompt(config, _component(config, "planner"))

        assert "research\nhas since run again on an updated description" in rendered

    # The planner's request lands back in research's own conversation, right
    # after its earlier `ready`, so only the prompt tells it not to repeat it.
    def test_research_is_told_to_rerun_after_a_planner_context_request(self):
        config = FlowConfig.from_yaml_config("workplan", "1.0.0")
        rendered = _rendered_system_prompt(config, _component(config, "research"))

        assert "the planner found\nthe description too thin" in rendered


class TestReadinessScoreFeedback:
    """Both scoring versions write the same feedback, so a re-score never shows stale feedback.

    `update_work_item` only sends the fields it is given, so omitting
    `readiness_score_feedback` would leave the previous run's feedback beside
    the new score.
    """

    SUPERVISOR_PROMPT_ID = "workplan_readiness_supervisor_prompt"

    @classmethod
    def _supervisor_system(cls, version: str) -> str:
        config = FlowConfig.from_yaml_config("workplan", version)
        prompt = next(
            p for p in config.prompts or [] if p.prompt_id == cls.SUPERVISOR_PROMPT_ID
        )
        system = prompt.legacy_prompt_template["system"]
        assert isinstance(system, str)
        return system

    @pytest.mark.parametrize(
        "expected",
        [
            "Always pass the `readiness_score_feedback` argument",
            'pass an empty string (`""`)',
            "up to three items",
            "up to 3 numbered",
            "list blocking items first",
            "Blocking items are the gate's amendment",
            "drop\nnon-blocking items first",
            "skipping cons prefixed `(minor)`",
        ],
    )
    @pytest.mark.parametrize("version", ["1.1.0", "1.2.0"])
    def test_prompt_carries_the_rule(self, version, expected):
        assert expected in self._supervisor_system(version)

    @pytest.mark.parametrize(
        "removed",
        [
            "write the score alone",
            "exactly three items",
            "the blocking amendment (when a gate fired) is item 1",
        ],
    )
    @pytest.mark.parametrize("version", ["1.1.0", "1.2.0"])
    def test_prompt_drops_the_old_rule(self, version, removed):
        assert removed not in self._supervisor_system(version)
