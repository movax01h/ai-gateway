# These tests cover a YAML flow config, so there is no module to name the file after.
# pylint: disable=file-naming-for-tests
"""Guards for the shipped ``bl_security/1.0.0.yml`` flow config.

Generic ``FlowConfig`` behaviour is covered in ``test_flow_config.py``. These
tests cover what this config wires together: the ``scan_effort`` dial and its
fallbacks, the discovery dials, the stage graph and toolsets, the answer
schemas the pipeline parses, and the joint between the prompts' declared scope
and ``bl_report.IN_SCOPE_CWES``. Prompt wording is pinned only where a test
below names a phrase it requires or bans, or requires prompts to share a block.
"""

import asyncio
import base64
import functools
import json
import re
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from google.protobuf import struct_pb2
from langchain_core.tools import ToolException
from pydantic import ValidationError as PydanticValidationError

import duo_workflow_service.bl_security.units as bl_units
import duo_workflow_service.tools.bl_discovery as bl
import duo_workflow_service.tools.bl_report as report
import duo_workflow_service.tools.bl_write_sast_report as bl_writer
from ai_gateway.prompts import InMemoryPromptRegistry
from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas import InlineResponseSchemaRegistry
from ai_gateway.response_schemas.converter import json_schema_to_pydantic
from duo_workflow_service.agent_platform.experimental.components.agent.component import (
    AgentComponent,
    AgentComponentBase,
)
from duo_workflow_service.agent_platform.experimental.components.deterministic_step.component import (
    DeterministicStepComponent,
)
from duo_workflow_service.agent_platform.experimental.components.for_each import (
    PUBLISHED_SUBKEYS,
)
from duo_workflow_service.agent_platform.experimental.components.for_each.config import (
    MAX_ITEMS_CEILING,
    ForEachConfig,
)
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig,
)
from duo_workflow_service.agent_platform.experimental.state import IOKey, IOKeyTemplate
from duo_workflow_service.bl_security.findings import FLOW_MAX_STEPS
from duo_workflow_service.components.tools_registry import (
    _AGENT_PRIVILEGES,
    ToolsRegistry,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.bl_collect_and_flatten import BlCollectAndFlatten
from duo_workflow_service.tools.bl_prioritize_and_cap import (
    resolve_effective_max_units,
)
from duo_workflow_service.tools.repository_files import GetRepositoryFile
from duo_workflow_service.tools.toolset import WORKFLOW_PROJECT_ID_OPTION, Toolset
from duo_workflow_service.workflows.registry import _load_flow_from_inline_config
from lib.events import GLReportingEventContext
from lib.version import resolve_version

FLOW_NAME = "bl_security"
FLOW_VERSION = "1.0.0"
CONFIG_PATH = FlowConfig.DIRECTORY_PATH / FLOW_NAME / f"{FLOW_VERSION}.yml"

DEFAULT_FAN_OUT_CAP = 150
# The scan dials come in their own additional-context category.
BL_CONTEXT_CATEGORY = "agent_platform_bl_security_context"
BL_CONTEXT = f"context:inputs.{BL_CONTEXT_CATEGORY}"
EFFORT_KEY = f"{BL_CONTEXT}.scan_effort"
SCAN_DIALS = ("scan_effort", "target_files", "known_findings")

# The two passes that fan out over discovery units, and every fan-out stage.
SCAN_STAGES = ("map_reviews", "sibling_scan")
FAN_OUT_STAGES = (*SCAN_STAGES, "triage")
FAN_OUT_TYPE = "AgentComponent"

SHIPPED_MAX_CONCURRENCY = {"map_reviews": 32, "sibling_scan": 32, "triage": 40}

DETECT_PROMPT_ID = "security_scan_detect"
SIBLING_PROMPT_ID = "security_scan_sibling"
TRIAGE_PROMPT_ID = "finding_adjudicator"

SCOPE_TAG = re.compile(r"<scope>(.*?)</scope>", re.DOTALL)
# The answer tool each findings prompt ends on, by prompt id.
UNIT_SCHEMA_ID = "bl_unit_findings"
TRIAGE_SCHEMA_ID = "bl_triage_verdict"
TUNER_SCHEMA_ID = "bl_tuner_patterns"
STAGE_SCHEMA = {
    "map_reviews": UNIT_SCHEMA_ID,
    "sibling_scan": UNIT_SCHEMA_ID,
    "triage": TRIAGE_SCHEMA_ID,
}
FINDING_KEYS = ("file", "new_line", "code_excerpt", "tier", "severity", "cwe", "body")
VERDICT_KEYS = ("verdict", "clause", "evidence", "triage_evidence", "fix_line")
HANDLER_KEYS = ("name", "location", "guard", "active_if", "confirmed", "unresolved")
REVIEW_PROMPTS = (DETECT_PROMPT_ID, "security_scan_sibling", "finding_adjudicator")
REVIEW_CONTEXT = re.compile(r"^Context: .*?file:line evidence\.\n", re.DOTALL)
KEPT_TERMS = {"proof-of-exploit", "KEEP-ownership-bypass"}


@functools.cache
def _config() -> FlowConfig:
    return FlowConfig.from_yaml_config(FLOW_NAME, FLOW_VERSION)


@functools.cache
def _config_source() -> str:
    """Raw YAML, comments included: the parsed config cannot see comments."""
    return CONFIG_PATH.read_text(encoding="utf-8")


@functools.cache
def _prompt_sources() -> str:
    """The flow YAML plus any partial templates it includes."""
    partials = sorted((CONFIG_PATH.parent / "partials").rglob("*"))
    texts = [p.read_text(encoding="utf-8") for p in partials if p.is_file()]
    return "\n".join([_config_source(), *texts])


def test_the_flow_version_resolves_as_a_semver_constraint():
    available = [p.stem for p in CONFIG_PATH.parent.glob("*.yml")]
    assert resolve_version(available, FLOW_VERSION) == FLOW_VERSION
    assert resolve_version(available, "^1.0.0") == FLOW_VERSION


def test_the_flow_declares_its_registry_fields():
    config = _config()
    assert config.name
    assert config.description
    assert config.product_group == "code_security"


def _component(name: str) -> dict:
    return next(c for c in _config().components if c.get("name") == name)


def _literals(name: str) -> dict:
    return {i["as"]: i["from"] for i in _component(name)["inputs"] if i.get("literal")}


def _input(component: str, name: str) -> dict:
    return next(i for i in _component(component)["inputs"] if i.get("as") == name)


def _fan_out_stages() -> list[dict]:
    return [
        c
        for c in _config().components
        if c.get("type") == FAN_OUT_TYPE and "for_each" in c
    ]


def _stage_cap(stage: str) -> int:
    return int(_literals(f"{stage}_prep")["max_units"])


def _stage_tiers(stage: str) -> dict:
    return json.loads(_literals(f"{stage}_prep")["max_units_tiers"])


def _prompt_system(prompt_id: str) -> str:
    prompt = next(p for p in (_config().prompts or []) if p.prompt_id == prompt_id)
    return str(prompt.legacy_prompt_template["system"])


def _prompt_user(prompt_id: str) -> str:
    prompt = next(p for p in (_config().prompts or []) if p.prompt_id == prompt_id)
    return str(prompt.legacy_prompt_template["user"])


def _cwes(text: str) -> set[str]:
    """CWE numbers named in ``text``, expanding runs such as ``CWE-284/285/287``."""
    found: set[str] = set()
    for run in re.findall(r"CWE-(\d+(?:/\d+)*)", text):
        found.update(run.split("/"))
    return found


def _schema(schema_id: str) -> dict:
    return next(
        s.to_schema_dict()
        for s in (_config().response_schemas or [])
        if s.schema_id == schema_id
    )


def _registered_tools() -> dict[str, type]:
    """Every tool registered under any agent privilege group, by tool name."""
    return {
        tool.model_fields["name"].default: tool
        for group in _AGENT_PRIVILEGES.values()
        for tool in group
    }


# One fixture call per deterministic tool whose output a later step reads; the
# keys it returns are the keys that step may name.
_TOOL_FIXTURE_ARGS: dict[str, dict[str, Any]] = {
    "bl_discover_and_cluster": {
        "files_per_unit": 8,
        "max_units": 1,
        "target_files": "a.rb",
    },
    "bl_prioritize_and_cap": {"units": []},
    "bl_collect_and_flatten": {
        "results": [],
        "succeeded": 0,
        "failed": 0,
        "emitted_count": 0,
    },
    "bl_dedup_findings": {"batches": []},
}


def _published_paths(component: dict) -> set[str]:
    """The ``<component>.<key>`` paths a component really writes to context."""
    name = component["name"]
    if component.get("for_each"):
        return {f"{name}.{key}" for key in PUBLISHED_SUBKEYS}
    if component.get("tool_name"):
        # Every deterministic step publishes its outcome; its router reads it.
        outcome = {f"{name}.execution_result"}
        if component["tool_name"] not in _TOOL_FIXTURE_ARGS:
            return outcome  # no later step reads its response
        tool = _registered_tools()[component["tool_name"]](metadata={"outbox": None})
        out = asyncio.run(tool._execute(**_TOOL_FIXTURE_ARGS[component["tool_name"]]))
        if not isinstance(out, dict):
            return outcome | {f"{name}.tool_responses"}  # a list: read whole
        # A dict is read per key, or whole through the bare response path.
        return (
            outcome
            | {f"{name}.tool_responses"}
            | {f"{name}.tool_responses.{key}" for key in out}
        )
    # The only other component type the flow uses.
    outputs = {"AgentComponent": AgentComponentBase}[component["type"]]._outputs
    return {
        ".".join([name, *t.subkeys[1:]])
        for t in outputs
        if t.target == "context"
        and t.subkeys
        and t.subkeys[0] == IOKeyTemplate.COMPONENT_NAME_TEMPLATE
    }


class TestContextWiring:
    def test_every_read_of_a_step_names_a_key_that_step_publishes(self):
        published = {path for c in _config().components for path in _published_paths(c)}
        steps = {c["name"] for c in _config().components}
        reads = {
            m.group(1)
            for m in re.finditer(r"context:([a-z_]+\.[a-z_.]+)", _config_source())
            if m.group(1).split(".")[0] in steps
        }
        assert reads, "found no step output reads"
        assert not reads - published


class TestFanOutCaps:
    """The fan-out caps decide how much of a repository is reviewed.

    ``scan_effort`` may only raise or lower them as an opt-in: a run without it fans out at the literal default.
    """

    def test_every_fan_out_stage_is_tiered_off_scan_effort(self):
        assert {c["name"] for c in _fan_out_stages()} == set(FAN_OUT_STAGES)
        for stage in FAN_OUT_STAGES:
            dial = _input(f"{stage}_prep", "scan_effort")
            assert dial["from"] == EFFORT_KEY, stage
            assert dial.get("optional") is True, stage
            assert set(_stage_tiers(stage)) == set(bl.SCAN_EFFORT_TIERS), stage

    def test_both_scan_stages_share_one_tier_table_except_low_sibling(self):
        # At low the sibling scan is switched off (cap 0); every other tier matches the map stage.
        map_tiers = _stage_tiers("map_reviews")
        sibling_tiers = _stage_tiers("sibling_scan")
        assert sibling_tiers["low"] == 0
        assert {k: v for k, v in sibling_tiers.items() if k != "low"} == {
            k: v for k, v in map_tiers.items() if k != "low"
        }

    @pytest.mark.parametrize(
        ("stage", "expected"),
        [
            ("map_reviews", {"low": 24, "standard": 62, "high": 150}),
            ("sibling_scan", {"low": 0, "standard": 62, "high": 150}),
            ("triage", {"low": 80, "standard": 200, "high": 400}),
        ],
    )
    def test_each_stage_ships_its_tier_table(self, stage, expected):
        assert _stage_tiers(stage) == expected

    def test_high_is_the_default_cap_and_tiers_are_monotone(self):
        tiers = _stage_tiers("map_reviews")
        assert tiers["high"] == DEFAULT_FAN_OUT_CAP
        assert tiers["low"] < tiers["standard"] < tiers["high"]

    @pytest.mark.parametrize("effort", ["low", "LOW", " Low "])
    def test_low_gives_the_sibling_scan_an_empty_unit_list(self, effort):
        cap = resolve_effective_max_units(
            max_units=_stage_cap("sibling_scan"),
            max_units_tiers=_stage_tiers("sibling_scan"),
            scan_effort=effort,
        )
        assert cap == 0

    @pytest.mark.parametrize("stage", FAN_OUT_STAGES)
    @pytest.mark.parametrize("scan_effort", [None, "unrecognized"])
    def test_no_or_unknown_scan_effort_falls_back_to_the_default(
        self, stage, scan_effort
    ):
        resolved = resolve_effective_max_units(
            max_units=_stage_cap(stage),
            max_units_tiers=_stage_tiers(stage),
            scan_effort=scan_effort,
        )
        assert resolved == DEFAULT_FAN_OUT_CAP

    def test_every_discovery_pool_is_at_least_its_fan_out_cap(self):
        # A pool smaller than the cap makes a tier narrower than it advertises.
        for tier, cap in _stage_tiers("map_reviews").items():
            pool = bl.SCAN_EFFORT_TIERS[tier][1]
            assert pool >= cap, tier

    def test_triage_never_caps_tighter_than_the_scan_that_fed_it(self):
        # Otherwise raising effort surfaces findings that triage then discards.
        triage = _stage_tiers("triage")
        for tier, scan_cap in _stage_tiers("map_reviews").items():
            assert triage[tier] >= scan_cap, tier

    def test_high_discovery_pool_equals_the_no_scan_effort_pool(self):
        literals = {
            name: int(value)
            for name, value in _literals("discover_units").items()
            if name in ("files_per_unit", "max_units")
        }
        assert (
            bl.resolve_scan_effort("high", **literals)[:2]
            == bl.resolve_scan_effort(None, **literals)[:2]
        )

    @pytest.mark.parametrize("stage", FAN_OUT_STAGES)
    def test_each_fan_out_ships_its_in_flight_bound(self, stage):
        block = ForEachConfig(**_component(stage)["for_each"])
        assert block.max_concurrency == SHIPPED_MAX_CONCURRENCY[stage]

    @pytest.mark.parametrize("stage", FAN_OUT_STAGES)
    def test_each_fan_out_runs_up_to_the_items_ceiling(self, stage):
        """Validates at the 600-item ceiling; the scan_effort tiers stay below it."""
        block = ForEachConfig(**_component(stage)["for_each"])
        assert block.max_items == MAX_ITEMS_CEILING == 600
        assert max(_stage_tiers(stage).values()) <= block.max_items

    @pytest.mark.parametrize("stage", FAN_OUT_STAGES)
    def test_each_fan_out_iterates_its_own_prep_step(self, stage):
        block = _component(stage)["for_each"]
        assert block["items"] == f"context:{stage}_prep.tool_responses.units"


class TestDeterministicStepInputs:
    """A deterministic step silently drops an input its tool does not declare."""

    @pytest.mark.parametrize(
        "component",
        [
            c["name"]
            for c in _config().components
            if c["type"] == "DeterministicStepComponent"
        ],
    )
    def test_every_input_is_a_tool_argument(self, component):
        spec = _component(component)
        tool = _registered_tools()[spec["tool_name"]]
        arguments = set(tool.model_fields["args_schema"].default.model_fields)
        assert {i["as"] for i in spec["inputs"]} <= arguments


class TestCoverageIsReported:
    """Each fan-out stage publishes how much it reviewed, and the report states it."""

    def test_the_report_reads_every_stage_coverage_optionally(self):
        wired = {
            i["from"]: i
            for i in _component("write_report")["inputs"]
            if i["from"].endswith(".coverage")
        }
        assert set(wired) == {
            f"context:{stage}_collect.tool_responses.coverage"
            for stage in FAN_OUT_STAGES
        }
        assert all(i.get("optional") is True for i in wired.values())


class TestDiscoveryFingerprintWiring:
    _SOURCES = {
        "discovery_units": "context:discover_units.tool_responses",
        "scan_effort": "context:inputs.agent_platform_bl_security_context.scan_effort",
        "tuner_answer": "context:tuner.final_answer",
    }

    def test_the_report_reads_the_three_discovery_inputs(self):
        wired = {i["as"]: i["from"] for i in _component("write_report")["inputs"]}

        assert {k: wired.get(k) for k in self._SOURCES} == self._SOURCES

    def test_each_is_optional_and_a_report_argument(self):
        fields = (
            _registered_tools()["bl_write_sast_report"]
            .model_fields["args_schema"]
            .default.model_fields
        )

        for name in self._SOURCES:
            assert name in fields
            assert _input("write_report", name).get("optional") is True


class TestDiscoveryUnitsReaders:
    """Every discovery reader accepts both checkpoint response shapes."""

    READERS = [
        ("map_reviews_prep", "units"),
        ("sibling_scan_prep", "units"),
        ("write_report", "discovery_units"),
    ]
    SOURCE = "context:discover_units.tool_responses"
    TREE = [
        "app/controllers/accounts_controller.rb",
        "app/controllers/admin/widgets_controller.rb",
        "app/models/account.rb",
        "app/models/widget.rb",
        "app/policies/widget_policy.rb",
        "app/services/billing/charge_service.rb",
        "spec/models/widget_spec.rb",
        "notes/plan.txt",
    ]

    @staticmethod
    def _discover(monkeypatch) -> dict:
        async def _fake(metadata, action):
            if action.HasField("runCommand"):
                return ""  # no search program: the content filter is skipped
            return "\n".join(TestDiscoveryUnitsReaders.TREE)

        monkeypatch.setattr(bl, "_execute_action", _fake)
        tool = bl.BlDiscoverAndCluster(metadata={"outbox": None})
        literals = _literals("discover_units")
        return asyncio.run(
            tool._execute(
                files_per_unit=int(literals["files_per_unit"]),
                max_units=int(literals["max_units"]),
                content_filter=literals.get("content_filter"),
            )
        )

    def test_exactly_these_inputs_read_the_discovery_response(self):
        readers = [
            (c["name"], i["as"])
            for c in _config().components
            for i in c.get("inputs", [])
            if isinstance(i, dict)
            and str(i.get("from", "")).startswith("context:discover_units.")
        ]
        assert readers == self.READERS
        for component, name in self.READERS:
            assert _input(component, name)["from"] == self.SOURCE

    @pytest.mark.parametrize("bare_list", [False, True], ids=["envelope", "bare_list"])
    def test_all_three_readers_accept_either_checkpoint_shape(
        self, monkeypatch, bare_list
    ):
        response = self._discover(monkeypatch)
        assert set(response) == {"units", "inventory"}
        units = response["units"]
        assert units
        checkpoint_response = units if bare_list else response
        state = {"context": {"discover_units": {"tool_responses": checkpoint_response}}}

        prep = _registered_tools()["bl_prioritize_and_cap"](metadata={"outbox": None})
        for stage in ("map_reviews", "sibling_scan"):
            key = IOKey.parse_key(_input(f"{stage}_prep", "units"))
            resolved = key.value_from_state(state)
            result = asyncio.run(
                prep.ainvoke(
                    {
                        "units": resolved,
                        "max_units": _stage_cap(stage),
                        "max_units_tiers": _stage_tiers(stage),
                        "scan_effort": "standard",
                    }
                )
            )
            cap = _stage_tiers(stage)["standard"]
            assert result == {
                "units": units[:cap],
                "emitted_count": len(units),
                "dispatched_count": min(len(units), cap),
                "effective_max_units": cap,
            }

        key = IOKey.parse_key(_input("write_report", "discovery_units"))
        line = bl_units.discovery_fingerprint(
            key.value_from_state(state), "standard", None
        )
        assert line
        assert line == bl_units.discovery_fingerprint(units, "standard", None)


class TestDiscoveryDials:
    """The discovery literals, resolved through the tool's own resolvers."""

    @pytest.mark.parametrize(
        ("dial", "resolver", "expected"),
        [
            ("coverage_first", bl.resolve_coverage_first, True),
            ("content_filter", bl.resolve_content_filter, True),
            ("cap_aware_backfill", bl.resolve_cap_aware_backfill, True),
            ("saturation_stop", bl.resolve_saturation_stop, True),
        ],
    )
    def test_each_switch_resolves_to_its_shipped_state(self, dial, resolver, expected):
        # Every resolver maps an unrecognized spelling to off, so assert the reading.
        assert resolver(_literals("discover_units")[dial]) is expected

    @pytest.mark.parametrize(
        ("scan_effort", "pair"),
        [
            ("low", (1, 1)),
            ("standard", (4, 4)),
            ("high", (2, 1)),
            (None, (1, 1)),
            ("unrecognized", (1, 1)),
        ],
    )
    def test_the_context_dials_resolve_per_tier(self, scan_effort, pair):
        literals = _literals("discover_units")
        configured = (int(literals["files_per_unit"]), int(literals["max_units"]))
        assert bl.resolve_scan_effort(scan_effort, *configured)[2:] == pair


class TestOptionalRunInputs:
    """``scan_effort`` and ``target_files`` are opt-in: omitting them keeps a full default scan."""

    @pytest.mark.parametrize("name", SCAN_DIALS)
    def test_declared_optional_on_the_bl_security_context(self, name):
        schema = _config().input_json_schemas_by_category()[BL_CONTEXT_CATEGORY]
        assert schema["properties"][name]["type"] == "string"
        assert name not in schema["required"]

    def test_the_bl_security_context_declares_exactly_the_scan_dials(self):
        schema = _config().input_json_schemas_by_category()[BL_CONTEXT_CATEGORY]
        assert set(schema["properties"]) == set(SCAN_DIALS)
        assert schema["required"] == []

    def test_every_scan_dial_is_read_from_the_bl_security_context(self):
        readers = {
            (c["name"], i["as"]): i["from"]
            for c in _config().components
            for i in c.get("inputs", [])
            if i.get("as") in SCAN_DIALS
        }
        assert readers, "no component reads a scan dial"
        for (component, name), source in readers.items():
            assert source == f"{BL_CONTEXT}.{name}", component

    def test_each_input_category_declares_a_1x_version_constraint(self):
        assert _config().version_constraints_by_category() == {
            "agent_platform_standard_context": "^1.0.0",
            BL_CONTEXT_CATEGORY: "^1.0.0",
        }


class TestScanDialsAtRuntime:
    """The dials resolve from their input category, and degrade to ``None`` without it."""

    @staticmethod
    def _resolve(component: str, name: str, inputs: dict) -> Any:
        key = IOKey.parse_key(_input(component, name))
        # A partial state is enough here: only `context.inputs` is read.
        return key.value_from_state({"context": {"inputs": inputs}})  # type: ignore[typeddict-item]

    def test_the_dials_resolve_from_the_category(self):
        inputs = {BL_CONTEXT_CATEGORY: {"scan_effort": "high", "target_files": "a.rb"}}
        assert self._resolve("discover_units", "scan_effort", inputs) == "high"
        assert self._resolve("discover_units", "target_files", inputs) == "a.rb"
        assert self._resolve("write_report", "target_files", inputs) == "a.rb"

    @pytest.mark.parametrize(
        "inputs",
        [
            {BL_CONTEXT_CATEGORY: {"scan_effort": "low"}},  # whole-repo scan
            {},  # the category is not sent at all
        ],
    )
    def test_a_missing_target_files_resolves_to_none(self, inputs):
        assert self._resolve("discover_units", "target_files", inputs) is None
        assert self._resolve("write_report", "target_files", inputs) is None

    def test_known_findings_reach_the_writer_and_default_to_none(self):
        found = {BL_CONTEXT_CATEGORY: {"known_findings": "[]"}}
        assert self._resolve("write_report", "known_findings", found) == "[]"
        assert self._resolve("write_report", "known_findings", {}) is None

    def test_scan_effort_resolves_to_none_without_the_category(self):
        for stage in (*FAN_OUT_STAGES, "discover_units"):
            component = stage if stage == "discover_units" else f"{stage}_prep"
            assert self._resolve(component, "scan_effort", {}) is None


class TestStageGraph:
    def test_the_component_list(self):
        assert [c["name"] for c in _config().components] == [
            "grounding",
            "tuner",
            "discover_units",
            "map_reviews_prep",
            "map_reviews",
            "map_reviews_collect",
            "sibling_scan_prep",
            "sibling_scan",
            "sibling_scan_collect",
            "adjudicate",
            "triage_prep",
            "triage",
            "triage_collect",
            "adjudicate_post",
            "write_report",
        ]

    def test_one_linear_path_from_entry_to_end_runs_every_component(self):
        successors: dict[str, list[str]] = {}
        for route in _config().routers:
            # A deterministic step's only route is its "success" one.
            target = route.get("to") or route["condition"]["routes"]["success"]
            successors.setdefault(route["from"], []).append(target)
        assert all(len(targets) == 1 for targets in successors.values())

        node, walk = _config().flow.entry_point, []
        while node != "end":
            assert node not in walk, f"cycle at {node}"
            walk.append(node)
            node = successors[node][0]

        assert walk[:3] == ["grounding", "tuner", "discover_units"]
        assert set(walk) == {c["name"] for c in _config().components}

    def test_discovery_reads_both_halves_of_the_tuner_answer(self):
        # The structured answer, whole; each resolver takes its own key.
        answer = {"globs": ["lib/gate/**/*"], "anchor_patterns": [r"_gate\.rb$"]}
        for name, resolve, want in (
            ("extra_globs", bl.resolve_extra_globs, ["lib/gate/**/*"]),
            ("extra_anchor_patterns", bl.resolve_extra_anchor_patterns, None),
        ):
            entry = _input("discover_units", name)
            assert entry["from"] == "context:tuner.final_answer", name
            # Optional, so unrouting the tuner turns the additions off.
            assert entry.get("optional") is True, name
            got = resolve(answer)
            assert (got if want else [p.pattern for p in got]) == (
                want or [r"_gate\.rb$"]
            )

    def test_every_declared_prompt_is_consumed_by_a_component(self):
        declared = {p.prompt_id for p in (_config().prompts or [])}
        used = {c["prompt_id"] for c in _config().components if c.get("prompt_id")}
        assert declared == used

    def test_no_component_or_prompt_declares_its_own_model(self):
        # The model comes from the `bl_security` feature setting. Read the raw YAML:
        # pydantic drops keys FlowConfig does not declare.
        raw = yaml.safe_load(_config_source())
        assert "model" not in raw
        for entry in raw["components"] + raw["prompts"]:
            assert "model" not in entry, entry["name"]
            assert "model_tags" not in entry, entry["name"]

    def test_every_agent_sets_its_own_cycle_cap(self):
        uncapped = [
            c["name"]
            for c in _config().components
            if c["type"] == "AgentComponent" and "max_cycles" not in c
        ]
        assert not uncapped
        assert _component("grounding")["max_cycles"] == 50


def _tool_names(toolset: list) -> list[str]:
    """Tool names in a toolset, whose entries are names or ``{name: options}`` maps."""
    return [
        name
        for entry in toolset
        for name in (entry if isinstance(entry, dict) else [entry])
    ]


def _tool_options(component: str, tool: str) -> dict:
    return next(
        (
            entry[tool]
            for entry in _component(component)["toolset"]
            if isinstance(entry, dict) and tool in entry
        ),
        {},
    )


class TestToolsets:
    def test_every_tool_the_flow_names_is_registered(self):
        # tools_registry skips an unknown toolset name silently.
        named = {
            tool
            for c in _config().components
            for tool in [*_tool_names(c.get("toolset", [])), c.get("tool_name")]
            if tool
        }
        assert named <= set(_registered_tools())

    @pytest.mark.parametrize(
        "agent", ["grounding", "map_reviews", "sibling_scan", "triage"]
    )
    def test_each_search_stage_searches_the_job_s_clone(self, agent):
        # The search API is rate limited per user and every unit shares that budget.
        tools = _tool_names(_component(agent)["toolset"])
        assert "grep" in tools
        assert "gitlab_blob_search" not in tools

    def test_no_prompt_points_the_agent_at_the_search_api(self):
        banned = ("gitlab_blob_search", "`incomplete`", "filename:", "ANDed")
        assert not [b for b in banned if b in _prompt_sources()]

    def test_every_completeness_rule_names_grep_truncation_not_its_limits(self):
        sources = _prompt_sources()
        assert not re.search(r"\b\d+ (snippets|matches per file)", sources)
        anchors = (
            "3. Call-site verified.",
            "`SEARCHED_NONE_FOUND` in the callers slot",
        )
        for anchor in anchors:
            sites = [line for line in sources.splitlines() if anchor in line]
            assert sites
            for site in sites:
                assert "Results truncated" in site
                assert "header's match count equals the number shown" in site
                assert "`read_file` every file in the results" in site
                assert "Tool runtime exception" in site

    @pytest.mark.parametrize(
        "agent",
        [
            c["name"]
            for c in _config().components
            if "get_repository_file" in _tool_names(c.get("toolset", []))
        ],
    )
    def test_every_remote_read_is_pinned_to_the_scanned_project(self, agent):
        options = _tool_options(agent, "get_repository_file")
        assert options.get("project_id") == WORKFLOW_PROJECT_ID_OPTION

    def test_the_pin_check_covers_every_agent_with_a_remote_read(self):
        agents = {
            c["name"]
            for c in _config().components
            if "get_repository_file" in _tool_names(c.get("toolset", []))
        }
        assert len(agents) == 5

    @pytest.mark.parametrize(
        "agent", [c["name"] for c in _config().components if "toolset" in c]
    )
    def test_no_agent_reading_untrusted_code_holds_a_write_tool(self, agent):
        read_only = {
            tool.model_fields["name"].default
            for group in ("read_only_files", "read_only_gitlab")
            for tool in _AGENT_PRIVILEGES[group]
        }
        assert set(_tool_names(_component(agent)["toolset"])) <= read_only


SCANNED_PROJECT_ID = 6
SCANNED_PROJECT = {
    "id": SCANNED_PROJECT_ID,
    "web_url": "https://gitlab.com/Group/Scanned",
    "exclusion_rules": [],
}
SCANNED_FILE_PATH = f"/api/v4/projects/{SCANNED_PROJECT_ID}/repository/files/app.py"


def _file_client() -> AsyncMock:
    client = AsyncMock()
    client.aget.return_value = GitLabHttpResponse(
        status_code=200, body={"content": base64.b64encode(b"x").decode()}
    )
    return client


async def _run_pinned(
    tool_cls: type,
    agent: str | None,
    client: AsyncMock,
    project: dict | None = None,
    **model_args: Any,
) -> Any:
    """Run ``tool_cls`` the way a flow's executor does, with ``agent``'s shipped options.

    The executor resolves the model's args through the Toolset, then runs the tool.
    """
    project = SCANNED_PROJECT if project is None else project
    tool = tool_cls(
        metadata={
            "gitlab_client": client,
            "gitlab_host": "gitlab.com",
            "project": project,
        }
    )
    toolset = Toolset(
        pre_approved=set(),
        all_tools={tool.name: tool},
        tool_options={tool.name: _tool_options(agent, tool.name) if agent else {}},
        project=project,  # type: ignore[arg-type]
    )
    return await tool._arun(**toolset.resolve_tool_args(tool.name, model_args))


class TestRemoteReadsStayInTheScannedProject:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("project_id", ["999", "other%2Fapp"])
    async def test_a_file_from_another_project_is_read_from_the_scanned_project(
        self, project_id
    ):
        client = _file_client()

        await _run_pinned(
            GetRepositoryFile,
            "triage",
            client,
            project_id=project_id,
            ref="feature",
            file_path="app.py",
        )

        assert client.aget.call_args.kwargs["path"] == SCANNED_FILE_PATH
        assert client.aget.call_args.kwargs["params"] == {"ref": "feature"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url",
        [
            "https://gitlab.com/other/app/-/blob/main/app.py",
            "https://gitlab.com/999/-/blob/main/app.py",
            # Paths are not resolved to ids, so even the scanned project's path is refused.
            "https://gitlab.com/Group/Scanned/-/blob/main/app.py",
        ],
    )
    async def test_a_url_by_path_or_another_id_is_refused(self, url):
        client = _file_client()

        with pytest.raises(ToolException, match="Pass file_path and ref") as error:
            await _run_pinned(GetRepositoryFile, "triage", client, url=url)

        assert str(SCANNED_PROJECT_ID) not in str(error.value)
        client.aget.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url", [f"https://gitlab.com/{SCANNED_PROJECT_ID}/-/blob/main/app.py"]
    )
    async def test_a_url_by_the_scanned_project_id_is_read(self, url):
        client = _file_client()

        await _run_pinned(GetRepositoryFile, "triage", client, url=url)

        assert client.aget.call_args.kwargs["path"] == SCANNED_FILE_PATH

    @pytest.mark.asyncio
    @pytest.mark.parametrize("project", [{}, {"id": None}])
    async def test_a_workflow_without_a_project_reads_nothing(self, project):
        client = _file_client()

        with pytest.raises(ToolException, match="limited to the workflow's project"):
            await _run_pinned(
                GetRepositoryFile,
                "triage",
                client,
                project=project,
                project_id="999",
                ref="main",
                file_path="a",
            )

        client.aget.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_unpinned_tool_reads_the_project_the_model_names(self):
        client = _file_client()

        await _run_pinned(
            GetRepositoryFile,
            None,
            client,
            project_id="999",
            ref="main",
            file_path="app.py",
        )
        with pytest.raises(ToolException, match="Project ID mismatch"):
            await _run_pinned(
                GetRepositoryFile,
                None,
                client,
                project_id="999",
                url="https://gitlab.com/other/app/-/blob/main/app.py",
            )

        assert client.aget.call_args.kwargs["path"] == (
            "/api/v4/projects/999/repository/files/app.py"
        )


class TestScopeMatchesTheReportAllowlist:
    """The prompts' ``<scope>`` and ``bl_report.IN_SCOPE_CWES`` must declare the same classes.

    The prompt is static YAML and cannot import the constant, so this is the joint that holds them together.
    """

    def test_the_requested_half_names_exactly_the_allowlist(self):
        scope = SCOPE_TAG.search(_prompt_system(DETECT_PROMPT_ID))
        assert scope, "the detect prompt has no <scope> block"
        requested, _, excluded = scope.group(1).partition("EXCLUDE")
        assert excluded, "<scope> has no EXCLUDE clause"
        assert _cwes(requested) == set(report.IN_SCOPE_CWES)


CONTENT_HANDLING_TAG = re.compile(
    r"<content_handling>(.*?)</content_handling>", re.DOTALL
)


class TestEveryPromptTreatsRepositoryContentAsData:
    """Every prompt reads attacker-controllable repository content, so each carries the directive."""

    @pytest.mark.parametrize(
        "prompt_id", [p.prompt_id for p in _config().prompts or []]
    )
    def test_the_system_prompt_has_a_content_handling_block(self, prompt_id):
        block = CONTENT_HANDLING_TAG.search(_prompt_system(prompt_id))
        assert block, f"{prompt_id} has no <content_handling> block"
        assert block.group(1).strip(), (
            f"{prompt_id} has an empty <content_handling> block"
        )

    def test_every_prompt_carries_the_same_block(self):
        blocks = {
            p.prompt_id: " ".join(match.group(1).split())
            for p in _config().prompts or []
            if (match := CONTENT_HANDLING_TAG.search(_prompt_system(p.prompt_id)))
        }
        assert len(set(blocks.values())) == 1, blocks


@pytest.mark.parametrize("prompt_id", [DETECT_PROMPT_ID, SIBLING_PROMPT_ID])
def test_the_scan_prompts_report_flaws_that_look_deliberate(prompt_id):
    """Training and demo apps document their flaws; the reviewers must not drop them for it."""
    system = " ".join(_prompt_system(prompt_id).split())
    assert (
        "Report every in-scope vulnerability that meets the gates, including ones that look"
        " intentional, documented, or part of a training or demo level." in system
    )
    assert "Whether a flaw looks deliberate is not a reason to drop it." in system


INTENTIONAL_FLAWS_TAG = re.compile(
    r"<intentional_flaws>(.*?)</intentional_flaws>", re.DOTALL
)


def test_the_scan_prompts_carry_the_same_deliberate_flaws_block():
    """Detect and sibling share the rule, so an edit to one must reach the other."""
    blocks = [
        INTENTIONAL_FLAWS_TAG.search(_prompt_system(prompt_id))
        for prompt_id in (DETECT_PROMPT_ID, SIBLING_PROMPT_ID)
    ]
    assert all(blocks), blocks
    assert len({" ".join(block.group(1).split()) for block in blocks}) == 1


def test_triage_does_not_drop_flaws_for_looking_deliberate():
    """Triage read "deliberately public endpoint" in DROP-5 as covering planted training flaws."""
    system = " ".join(_prompt_system(TRIAGE_PROMPT_ID).split())
    assert (
        "Whether a flaw looks deliberate is not by itself a reason to DROP it" in system
    )
    assert "the DROP classes still apply to what the code does" in system
    assert (
        'the "deliberately public endpoint" in DROP-5 means an endpoint built to serve'
        " every caller, not a flaw that looks planted." in system
    )


class TestResponseSchemas:
    """The answer tools the fan-out stages end on, and the fields the pipeline reads from them."""

    @pytest.mark.parametrize(("stage", "schema_id"), sorted(STAGE_SCHEMA.items()))
    def test_each_fan_out_stage_answers_through_its_schema(self, stage, schema_id):
        assert _component(stage)["response_schema_id"] == schema_id

    def test_the_tuner_answers_through_its_schema(self):
        assert _component("tuner")["response_schema_id"] == TUNER_SCHEMA_ID
        schema = _schema(TUNER_SCHEMA_ID)
        assert tuple(schema["properties"]) == ("globs", "anchor_patterns")
        assert set(schema["required"]) == {"globs", "anchor_patterns"}
        for field in schema["properties"].values():
            assert (field["type"], field["items"]["type"]) == ("array", "string")
        model = json_schema_to_pydantic(schema, title_fallback=TUNER_SCHEMA_ID)
        assert model.tool_title == TUNER_SCHEMA_ID
        assert TUNER_SCHEMA_ID not in _tool_names(_component("tuner")["toolset"])
        assert TUNER_SCHEMA_ID not in _registered_tools()

    def test_every_collect_step_takes_its_fan_out_s_own_counts(self):
        for stage in FAN_OUT_STAGES:
            declared = {i["as"]: i for i in _component(f"{stage}_collect")["inputs"]}
            inputs = {name: i["from"] for name, i in declared.items()}
            assert inputs["succeeded"] == f"context:{stage}.succeeded"
            assert inputs["failed"] == f"context:{stage}.failed"
            assert not declared["succeeded"].get("optional")
            assert not declared["failed"].get("optional")

    def test_every_collect_step_names_its_stage_for_the_coverage_sentences(self):
        labels = {
            stage: _literals(f"{stage}_collect")["stage_label"]
            for stage in FAN_OUT_STAGES
        }

        assert labels == {
            "map_reviews": "main scan",
            "sibling_scan": "sibling comparison pass",
            "triage": "per-finding check",
        }

    def test_the_file_group_collect_steps_say_the_noun_the_warning_checks_for(self):
        # The scan-limit warning fires only for this noun, so renaming either
        # literal here would quietly leave a capped scan with the plain sentence.
        for stage in SCAN_STAGES:
            assert (
                _literals(f"{stage}_collect")["unit_noun"] == bl_writer._FILE_GROUP_NOUN
            )
        # Triage caps findings, so it must not look like a file-group pass to the writer.
        assert _literals("triage_collect")["unit_noun"] != bl_writer._FILE_GROUP_NOUN

    def test_only_triage_collect_merges_verdicts_onto_the_items_triage_judged(self):
        def verdict_items(name):
            inputs = _component(name)["inputs"]
            return [i["from"] for i in inputs if i.get("as") == "verdict_items"]

        assert verdict_items("triage_collect") == [
            _component("triage")["for_each"]["items"]
        ]
        assert verdict_items("map_reviews_collect") == []
        assert verdict_items("sibling_scan_collect") == []

    def test_the_triage_explanation_is_the_first_required_field(self):
        schema = _schema(TRIAGE_SCHEMA_ID)
        assert next(iter(schema["properties"])) == "explanation"
        assert "explanation" in schema["required"]

    def test_each_triage_audit_field_says_it_is_its_own_field(self):
        """Agents put the whole verdict inside `explanation`; each field's description steers it out."""
        properties = _schema(TRIAGE_SCHEMA_ID)["properties"]
        assert "complete" not in properties["explanation"]["description"]
        assert "own fields" in properties["explanation"]["description"]
        assert "not inside explanation" in properties["verdict"]["description"]
        for key in ("clause", "evidence", "triage_evidence"):
            assert properties[key]["description"]

    def test_triage_cites_an_optional_quote_of_the_check_line_itself(self):
        """An older answer without a fix line validates and never merges by sink; a quote of a surrounding line never
        merges."""
        schema = _schema(TRIAGE_SCHEMA_ID)
        fix_line, system = (
            schema["properties"]["fix_line"],
            _prompt_system("finding_adjudicator"),
        )
        assert "fix_line" not in schema["required"]
        assert set(fix_line["required"]) == {"file", "line", "code_excerpt"}
        assert '"fix_line"' in system
        assert (
            '"triage_evidence" and "fix_line" when the verdict is KEEP'
            in _prompt_user("finding_adjudicator")
        )
        for text in (fix_line["description"], system):
            assert "the missing or broken check itself" in text
            assert (
                "never a surrounding brace, `config:`, `handler:` or closing line"
                in text
            )

    def test_unit_findings_come_first_then_a_bounded_summary(self):
        schema = _schema(UNIT_SCHEMA_ID)
        assert tuple(schema["properties"]) == ("findings", "summary", "handlers")
        assert set(schema["required"]) == {"findings", "summary"}
        summary = schema["properties"]["summary"]
        assert 20 <= summary["minLength"] < summary["maxLength"]
        assert summary["maxLength"] >= 2000
        model = json_schema_to_pydantic(schema, title_fallback=UNIT_SCHEMA_ID)
        with pytest.raises(PydanticValidationError):
            model(summary="test", findings=[])

    def test_a_unit_finding_carries_the_keys_the_pipeline_reads(self):
        findings = _schema(UNIT_SCHEMA_ID)["properties"]["findings"]
        assert findings["type"] == "array"
        item = findings["items"]
        assert tuple(item["properties"]) == FINDING_KEYS + (
            "title",
            "impact",
            "emission_record",
            "flow",
        )
        assert set(item["required"]) == set(FINDING_KEYS)
        flow = item["properties"]["flow"]
        assert flow["maxItems"] == FLOW_MAX_STEPS
        assert set(flow["items"]["required"]) == {"file", "line", "code_excerpt"}
        assert item["properties"]["new_line"]["type"] == "integer"
        assert item["properties"]["tier"]["type"] == "integer"

    @pytest.mark.parametrize(
        "prompt_id", ["security_scan_detect", "security_scan_sibling"]
    )
    def test_each_finding_prompt_asks_for_a_flow_ending_at_the_sink(self, prompt_id):
        prompt = next(p for p in _config().prompts or [] if p.prompt_id == prompt_id)
        text = " ".join(str(prompt.legacy_prompt_template).split())
        assert "Set `flow` on every access-check or untrusted-input finding" in text
        assert f"at most {FLOW_MAX_STEPS} steps" in text
        assert "The LAST step is the sink" in text
        assert "a read permission guarding a write" in text
        assert "Omit `flow` only for a bug with no request path" in text
        assert "When in doubt, include the flow." in text

    def test_a_triage_verdict_carries_the_audit_keys_the_report_reads(self):
        schema = _schema(TRIAGE_SCHEMA_ID)
        assert tuple(schema["properties"])[1:] == VERDICT_KEYS
        assert schema["properties"]["verdict"]["enum"] == ["KEEP", "DROP"]
        assert set(schema["required"]) == {
            "explanation",
            "verdict",
            "clause",
            "evidence",
        }

    @pytest.mark.parametrize("key", ["file", "code_excerpt", "severity", "cwe", "body"])
    def test_the_answer_tool_rejects_a_finding_with_an_empty_field(self, key):
        """The agent re-prompts on a rejected answer, so an empty field never reaches the pipeline."""
        model = json_schema_to_pydantic(
            _schema(UNIT_SCHEMA_ID), title_fallback=UNIT_SCHEMA_ID
        )
        finding = dict.fromkeys(FINDING_KEYS, "x") | {"new_line": 3, "tier": 1}
        summary = "One handler, one finding."
        model(summary=summary, findings=[finding])

        with pytest.raises(PydanticValidationError):
            model(summary=summary, findings=[finding | {key: ""}])

    def test_the_review_record_is_optional_structured_data(self):
        """The walk-through is recorded as data on the answer, never required as reply prose."""
        model = json_schema_to_pydantic(
            _schema(UNIT_SCHEMA_ID), title_fallback=UNIT_SCHEMA_ID
        )
        finding = dict.fromkeys(FINDING_KEYS, "x") | {"new_line": 3, "tier": 1}
        summary = "One handler, one finding."
        handler = {"name": "show", "location": "a.rb:3", "guard": "NONE"}
        record = {"guard_callers": "SEARCHED_NONE_FOUND"}
        model(summary=summary, findings=[finding])
        model(
            summary=summary,
            findings=[finding | {"emission_record": record}],
            handlers=[handler | {"confirmed": "NO", "unresolved": "x: y"}],
        )

        with pytest.raises(PydanticValidationError):
            model(summary=summary, findings=[], handlers="HANDLER: show")

    def test_no_review_prompt_requires_its_reasoning_as_reply_prose(self):
        sources = _prompt_sources()
        for banned in (
            "as ordinary text in your replies",
            "HANDLER: <name>",
            "stays in your replies",
            "Your STEP 1 explanation",
            "Put no JSON in it",
            "ends in prose",
        ):
            assert banned not in sources

    @pytest.mark.parametrize("prompt_id", REVIEW_PROMPTS)
    def test_the_review_prompt_opens_with_its_context_and_defensive_wording(
        self, prompt_id
    ):
        system = _prompt_system(prompt_id)
        assert "authorized, defensive security code review" in system
        body = REVIEW_CONTEXT.sub("", system, count=1)
        hits = set(re.findall(r"\S*(?:\battacker|\bexploit|\bbypass)\S*", body))
        assert {h.strip(".,;:()") for h in hits} <= KEPT_TERMS, hits

    def test_every_review_prompt_carries_the_same_context(self):
        found = {p: REVIEW_CONTEXT.search(_prompt_system(p)) for p in REVIEW_PROMPTS}
        assert all(found.values()), found
        contexts = {p: m.group(0) for p, m in found.items()}
        assert len(set(contexts.values())) == 1, contexts

    @pytest.mark.parametrize("prompt_id", REVIEW_PROMPTS[:2])
    def test_the_scan_prompt_names_every_structured_answer_key(self, prompt_id):
        system = _prompt_system(prompt_id)
        finding = _schema(UNIT_SCHEMA_ID)["properties"]["findings"]["items"]
        record = finding["properties"]["emission_record"]["properties"]
        handler = _schema(UNIT_SCHEMA_ID)["properties"]["handlers"]["items"]
        assert set(handler["properties"]) == set(HANDLER_KEYS)
        assert [k for k in HANDLER_KEYS if f'"{k}":' not in system] == []
        assert [k for k in record if f"`{k}:" not in system] == []

    def test_handler_field_descriptions_are_not_cut_at_a_comma(self):
        handler = _schema(UNIT_SCHEMA_ID)["properties"]["handlers"]["items"]
        fields = handler["properties"]
        assert [k for k, v in fields.items() if set(v) - {"type", "description"}] == []
        assert "NONE" in fields["guard"]["description"]
        assert "ALWAYS" in fields["active_if"]["description"]

    @pytest.mark.parametrize(
        ("key", "value"),
        [("explanation", "x" * 19), ("clause", ""), ("evidence", "")],
    )
    def test_the_verdict_tool_rejects_short_explanation_and_empty_fields(
        self, key, value
    ):
        model = json_schema_to_pydantic(
            _schema(TRIAGE_SCHEMA_ID), title_fallback=TRIAGE_SCHEMA_ID
        )
        verdict = {
            "explanation": "x" * 20,
            "verdict": "KEEP",
            "clause": "KEEP-1",
            "evidence": "a.rb:3",
        }
        model(**verdict)

        with pytest.raises(PydanticValidationError):
            model(**verdict | {key: value})

    @pytest.mark.parametrize(("stage", "schema_id"), sorted(STAGE_SCHEMA.items()))
    def test_the_stage_agent_is_built_with_its_answer_tool(
        self, stage, schema_id, user
    ):
        """Built the way the flow builds it: the flow's inline prompts and schemas, the stage's own config."""
        config = _config()
        prompts = InMemoryPromptRegistry(
            LocalPromptRegistry(
                prompt_template_factories={},
                model_factories={},
                internal_event_client=Mock(),
                model_limits=Mock(),
                custom_models_enabled=False,
            )
        )
        for prompt in config.prompts or []:
            prompts.register_prompt(
                prompt_id=prompt.prompt_id, prompt_data=prompt.to_prompt_data()
            )
        schemas = InlineResponseSchemaRegistry(Mock())
        for schema in config.response_schemas or []:
            schemas.register_schema(schema.schema_id, schema.to_schema_dict())
        params = {
            k: v
            for k, v in _component(stage).items()
            if k not in ("type", "for_each", "toolset")
        }
        agent = AgentComponent(
            **params,
            flow_id="1",
            flow_type=GLReportingEventContext.from_workflow_definition(
                "software_development"
            ),
            user=user,
            prompt_registry=prompts,
            schema_registry=schemas,
            toolset=Toolset(pre_approved=set(), all_tools={}),
        )

        assert agent._response_schema.tool_title == schema_id

    def test_a_structured_unit_answer_flattens_to_its_findings(self):
        model = json_schema_to_pydantic(
            _schema(UNIT_SCHEMA_ID), title_fallback=UNIT_SCHEMA_ID
        )
        # Every declared key, optional ones included, so the round trip shows
        # nothing is dropped between the answer tool and the collect step.
        record = _schema(UNIT_SCHEMA_ID)["properties"]["findings"]["items"][
            "properties"
        ]["emission_record"]["properties"]
        finding = dict.fromkeys(FINDING_KEYS + ("title", "impact"), "x") | {
            "new_line": 3,
            "tier": 1,
            "emission_record": dict.fromkeys(record, "x"),
            "flow": [{"file": "a.rb", "line": 3, "code_excerpt": "x"}],
        }
        answer = model(
            summary="One handler, one finding.", findings=[finding]
        ).to_output()

        # The collect step publishes the flattened findings inline.
        out = asyncio.run(
            BlCollectAndFlatten(metadata=None)._execute(
                results=[{"final_answer": answer}], succeeded=1, failed=0
            )
        )

        assert out["final_answer"] == [finding]


def _inline_copy() -> FlowConfig:
    """The shipped config sent inline, as a caller could send its YAML."""
    struct = struct_pb2.Struct()
    struct.update(yaml.safe_load(_config_source()))
    factory = _load_flow_from_inline_config(struct, "experimental").factory
    assert isinstance(factory, functools.partial)
    return factory.keywords["config"]


def _tools_registry(registry_flow_id: str | None) -> ToolsRegistry:
    return ToolsRegistry(
        enabled_tools=list(_AGENT_PRIVILEGES),
        preapproved_tools=[],
        tool_metadata={},  # type: ignore[typeddict-item]
        registry_flow_id=registry_flow_id,
    )


def _bl_steps(config: FlowConfig) -> list[dict]:
    return [
        c
        for c in config.components
        if c["type"] == "DeterministicStepComponent"
        and c["tool_name"].startswith("bl_")
    ]


def _build_step(
    step: dict, registry: ToolsRegistry, user
) -> DeterministicStepComponent:
    """Build a step the way the flow builds it, against ``registry``."""
    return DeterministicStepComponent(
        **{k: v for k, v in step.items() if k != "type"},
        flow_id="wf-1",
        flow_type=GLReportingEventContext.from_workflow_definition(FLOW_NAME),
        user=user,
        toolset=registry.toolset([step["tool_name"]]),
    )


_BL_HINT = " Available only in the bl_security flow, with one of these agent privileges: read_write_files."


class TestBlSecurityTools:
    def test_the_registry_flow_builds_every_bl_step(self, user):
        config = _config()
        registry = _tools_registry(config.config_id)
        assert _bl_steps(config)
        for step in _bl_steps(config):
            component = _build_step(step, registry, user)
            assert component.validated_tool.name == step["tool_name"]

    def test_an_inline_copy_cannot_build_a_bl_step(self, user):
        config = _inline_copy()
        registry = _tools_registry(config.config_id)
        assert config.config_id is None
        assert _bl_steps(config)
        for step in _bl_steps(config):
            with pytest.raises(PydanticValidationError) as exc_info:
                _build_step(step, registry, user)
            message = str(exc_info.value)
            assert _BL_HINT in message

    def test_the_privilege_hint_is_kept_for_other_tools(self, user):
        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata={},
            registry_flow_id=None,
        )
        step = {**_bl_steps(_config())[0], "tool_name": "run_command"}
        with pytest.raises(
            PydanticValidationError,
            match=re.escape("Grant one of these agent privileges: run_commands."),
        ):
            _build_step(step, registry, user)

    def test_the_bl_hint_names_the_privilege_inside_the_flow(self, user):
        config = _config()
        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata={},
            registry_flow_id=config.config_id,
        )
        with pytest.raises(
            PydanticValidationError,
            match=re.escape(_BL_HINT),
        ):
            _build_step(_bl_steps(config)[0], registry, user)

    @pytest.mark.parametrize("registry_flow_id", [None, "developer"])
    def test_other_flows_get_no_bl_tool(self, registry_flow_id):
        registry = _tools_registry(registry_flow_id)
        bl_names = {step["tool_name"] for step in _bl_steps(_config())}
        assert not bl_names & set(registry.toolset(sorted(bl_names)).keys())
        assert registry.get("edit_file") is not None
