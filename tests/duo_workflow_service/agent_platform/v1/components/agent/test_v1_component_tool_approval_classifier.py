# The auto mode classifier wiring lives in `AgentComponentBase` (agent/component.py), not its own module, so the
# file-naming-for-tests 1-source-to-1-test heuristic doesn't apply here.
# pylint: disable=file-naming-for-tests
"""Tests for the auto mode classifier wiring of AgentComponentBase."""

from unittest.mock import Mock, patch

import pytest

from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    DEFAULT_DECISION_MODEL,
    DEFAULT_MIN_PROBABILITY,
    DEFAULT_TIMEOUT_SECONDS,
    TOOL_APPROVAL_REVIEWER_AGENT_NAME,
    LLMReviewerBackend,
    OpenAIDecisionsBackend,
    ToolApprovalAttempt,
    ToolApprovalBackendName,
    ToolApprovalOutcome,
)
from duo_workflow_service.agent_platform.v1.state import IOKey
from duo_workflow_service.tools import Toolset

_COMPONENT_MODULE = "duo_workflow_service.agent_platform.v1.components.agent.component"


@pytest.fixture(name="make_component")
def make_component_fixture(
    flow_id,
    flow_type,
    user,
    mock_tool,
    mock_prompt_registry,
    mock_internal_event_client,
):
    def _make(name="developer_agent", tool_names=("read_file",), **overrides):
        toolset = Mock(spec=Toolset)
        toolset.__contains__ = Mock(side_effect=lambda name: name in tool_names)
        toolset.__getitem__ = Mock(return_value=mock_tool)
        toolset.__iter__ = Mock(side_effect=lambda: iter(tool_names))
        toolset.bindable = [mock_tool]
        toolset.denied_tools = set()
        kwargs = {
            "name": name,
            "flow_id": flow_id,
            "flow_type": flow_type,
            "user": user,
            "prompt_id": "test_prompt_id",
            "toolset": toolset,
            "prompt_registry": mock_prompt_registry,
            "internal_event_client": mock_internal_event_client,
            "require_tool_approval": True,
        }
        kwargs.update(overrides)
        return AgentComponent(**kwargs)

    return _make


@pytest.fixture(name="make_developer")
def make_developer_fixture(make_component):
    def _make(**overrides):
        developer = make_component(
            schema_registry=ResponseSchemaRegistry(), **overrides
        )
        developer.use_tool_approval_classifier()
        return developer

    return _make


class TestUseToolApprovalClassifier:
    def test_requires_tool_approval(self, make_component):
        with pytest.raises(ValueError, match="doesn't require tool approval"):
            make_component(require_tool_approval=False).use_tool_approval_classifier()

    def test_a_flow_config_cant_turn_it_on(self, make_component):
        """Only `FlowGraphBuilder` turns the classifier on: a component drops the key as an unknown config key."""
        component = make_component(uses_tool_approval_classifier=True)

        assert component._build_tool_approval_classifier() is None


class TestBuildToolApprovalClassifier:
    def test_is_absent_unless_turned_on(self, make_component):
        assert make_component()._build_tool_approval_classifier() is None

    def test_reviews_with_decisions_then_the_reviewer(self, make_developer):
        classifier = make_developer()._build_tool_approval_classifier()

        assert classifier.backend_name == ToolApprovalBackendName.OPENAI_DECISIONS
        assert classifier.fallback_name == ToolApprovalBackendName.LLM
        assert isinstance(classifier._backend, OpenAIDecisionsBackend)
        assert isinstance(classifier._fallback, LLMReviewerBackend)

    def test_uses_the_auto_mode_defaults(self, make_developer):
        classifier = make_developer()._build_tool_approval_classifier()

        assert classifier._timeout_seconds == DEFAULT_TIMEOUT_SECONDS
        assert classifier._backend.model == DEFAULT_DECISION_MODEL
        assert classifier._backend._min_probability == DEFAULT_MIN_PROBABILITY

    def test_the_reviewer_logs_its_own_agent_name(
        self, make_developer, flow_id, flow_type
    ):
        """So review cost stays apart from the reviewed agent's (#4119)."""
        classifier = make_developer()._build_tool_approval_classifier()
        shared = {"workflow_id": flow_id, "workflow_type": flow_type.value}

        assert classifier._backend._internal_event_extra == {
            **shared,
            "agent_name": "developer_agent",
        }
        assert classifier._fallback._internal_event_extra == {
            **shared,
            "agent_name": TOOL_APPROVAL_REVIEWER_AGENT_NAME,
        }


class TestGoalInputKey:
    def test_reads_the_goal_input(self, make_component):
        component = make_component(
            inputs=[{"from": "context:delegation_goal", "as": "goal"}]
        )

        key = component._goal_input_key()

        assert key.target == "context"
        assert key.subkeys == ["delegation_goal"]

    def test_falls_back_to_the_flow_goal(self, make_component):
        assert make_component(inputs=[])._goal_input_key() == IOKey(
            target="context", subkeys=["goal"], optional=True
        )


class TestToolApprovalTelemetry:
    def test_records_each_review_with_the_flow(
        self, make_developer, flow_id, flow_type
    ):
        classifier = make_developer()._build_tool_approval_classifier()
        attempt = ToolApprovalAttempt(
            tool_name="run_command",
            backend=ToolApprovalBackendName.LLM,
            model="gpt_6_luna",
            outcome=ToolApprovalOutcome.ALLOW,
            latency_ms=1200,
            fallback=True,
        )

        with patch(f"{_COMPONENT_MODULE}.track_tool_approval_classification") as track:
            classifier._recorder(attempt)

        track.assert_called_once()
        assert track.call_args.kwargs == {
            "flow_type": flow_type.value,
            "flow_id": flow_id,
            "tool_name": "run_command",
            "backend": "llm",
            "model": "gpt_6_luna",
            "outcome": "allow",
            "latency_ms": 1200,
            "fallback": True,
        }

    def test_the_reviewer_reports_its_model(self, make_developer):
        metadata = Mock()
        metadata.llm_definition.gitlab_identifier = "gpt_6_luna"

        with patch(f"{_COMPONENT_MODULE}.get_model_metadata", return_value=metadata):
            classifier = make_developer()._build_tool_approval_classifier()

        assert classifier._fallback.model == "gpt_6_luna"

    def test_an_unknown_reviewer_model_is_none(self, make_developer):
        with patch(f"{_COMPONENT_MODULE}.get_model_metadata", return_value=None):
            classifier = make_developer()._build_tool_approval_classifier()

        assert classifier._fallback.model is None
