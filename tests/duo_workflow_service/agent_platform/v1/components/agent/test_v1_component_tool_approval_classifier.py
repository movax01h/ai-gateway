# The auto mode classifier wiring lives in `AgentComponentBase` (agent/component.py), not its own module, so the
# file-naming-for-tests 1-source-to-1-test heuristic doesn't apply here.
# pylint: disable=file-naming-for-tests
"""Tests for the auto mode classifier wiring of AgentComponentBase."""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    DEFAULT_DECISION_MODEL,
    DEFAULT_MIN_PROBABILITY,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TOOL_APPROVAL_REVIEWER_CYCLES,
    TOOL_APPROVAL_REVIEW_SCHEMA_ID,
    TOOL_APPROVAL_REVIEWER_NAME,
    LLMReviewerBackend,
    OpenAIDecisionsBackend,
    ToolApprovalAttempt,
    ToolApprovalBackendName,
    ToolApprovalClassifier,
    ToolApprovalOutcome,
    ToolApprovalRequest,
    ToolApprovalVerdict,
)
from duo_workflow_service.agent_platform.v1.state import FlowState, IOKey
from duo_workflow_service.entities import WorkflowStatusEnum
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


def _reviewer_kwargs() -> dict:
    """What a component needs to compile as the reviewer, besides its read-only tools."""
    return {
        "response_schema_id": TOOL_APPROVAL_REVIEW_SCHEMA_ID,
        "response_schema_version": "^1.0.0",
        "schema_registry": ResponseSchemaRegistry(),
        "max_cycles": MAX_TOOL_APPROVAL_REVIEWER_CYCLES,
    }


@pytest.fixture(name="reviewer")
def reviewer_fixture(make_component):
    return make_component(
        name=TOOL_APPROVAL_REVIEWER_NAME,
        prompt_id="tool_approval_review",
        tool_names=("read_file", "grep"),
        # Like `tool_approval_reviewer_config`: the backend puts the pending call in the goal.
        inputs=[{"from": "context:goal", "as": "goal"}],
        **_reviewer_kwargs(),
    )


@pytest.fixture(name="make_developer")
def make_developer_fixture(make_component, reviewer):
    def _make(**overrides):
        developer = make_component(**overrides)
        developer.use_tool_approval_reviewer(reviewer)
        return developer

    return _make


class TestUseToolApprovalReviewer:
    def test_requires_tool_approval(self, make_component, reviewer):
        with pytest.raises(ValueError, match="doesn't require tool approval"):
            make_component(require_tool_approval=False).use_tool_approval_reviewer(
                reviewer
            )

    def test_isnt_a_flow_config_field(self, make_component, reviewer):
        """No flow config can hand a component a reviewer: only `FlowGraphBuilder` does."""
        component = make_component()
        component.use_tool_approval_reviewer(reviewer)

        fields = type(component).model_fields
        assert not {"tool_approval_classifier", "tool_approval_reviewer"} & set(fields)
        assert not {
            "tool_approval_classifier",
            "tool_approval_reviewer",
        } & set(component.model_dump())


class TestBuildToolApprovalClassifier:
    def test_is_absent_without_a_reviewer(self, make_component):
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

    def test_the_reviewer_gets_none_of_its_own(self, make_component, reviewer):
        """Compiled as a reviewer, a component's own promoted reads run unreviewed."""
        reviewer.use_tool_approval_reviewer(
            make_component(
                name="other_reviewer", tool_names=("read_file",), **_reviewer_kwargs()
            )
        )
        reviewer.compile_as_tool_approval_reviewer()

        assert reviewer._build_tool_approval_classifier() is None

    def test_a_reviewer_that_can_write_fails_the_build(self, make_component):
        writer = make_component(
            name=TOOL_APPROVAL_REVIEWER_NAME, tool_names=("edit_file",)
        )
        developer = make_component()
        developer.use_tool_approval_reviewer(writer)

        with pytest.raises(ValueError, match="may only hold read-only tools"):
            developer._build_tool_approval_classifier()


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


_PENDING_CALL = ToolApprovalRequest(
    tool_name="run_command",
    tool_args_json='{\n  "command": "git push --force origin main"\n}',
    calling_agent="developer_agent",
    goal="Fix the failing test",
    display_message="Run `git push --force origin main`",
    user_messages=("Fix the failing test",),
    recent_actions=(),
    flow_context={"goal": "Fix the failing test"},
)


def _answer(verdict: str, reason: str) -> AIMessage:
    """The reviewer model's reply: a call to the response schema's tool, which ends its run."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "tool_approval_review_response",
                "args": {"verdict": verdict, "reason": reason},
                "id": "call_review",
            }
        ],
    )


class TestARealCompiledReviewer:
    """The reviewer, compiled for real, answers through its response schema, which the classifier reads."""

    @pytest.fixture(name="classifier")
    def classifier_fixture(self, reviewer, mock_prompt_registry):
        mock_prompt_registry.get_on_behalf.return_value.ainvoke = AsyncMock(
            return_value=_answer("deny", "It force-pushes to the default branch.")
        )
        backend = LLMReviewerBackend(
            reviewer_name=reviewer.name,
            compiled_graph=reviewer.compile_as_tool_approval_reviewer(),
        )
        return ToolApprovalClassifier(backend)

    @pytest.mark.asyncio
    async def test_the_classifier_returns_the_reviewers_verdict(
        self, classifier, mock_prompt_registry
    ):
        review = await classifier.classify(_PENDING_CALL)

        model_call = mock_prompt_registry.get_on_behalf.return_value.ainvoke
        model_call.assert_awaited_once()
        assert "git push --force origin main" in str(
            model_call.await_args.kwargs["input"]
        )

        assert review is not None
        assert review.verdict == ToolApprovalVerdict.DENY
        assert review.reason == "It force-pushes to the default branch."
        assert review.backend == ToolApprovalBackendName.LLM

    @pytest.mark.asyncio
    async def test_it_reviews_from_inside_a_checkpointed_parent_node(self, classifier):
        """Like ``ToolApprovalRequestNode``: the uncheckpointed review runs inside a node of a checkpointed flow."""
        reviews = []

        async def parent_node(_state: FlowState, config: RunnableConfig) -> dict:
            reviews.append(await classifier.classify(_PENDING_CALL, config))
            return {}

        graph = StateGraph(FlowState)
        graph.add_node("parent", parent_node)
        graph.set_entry_point("parent")
        graph.add_edge("parent", END)
        state: FlowState = {
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": {},
            "ui_chat_log": [],
            "context": {"goal": "Fix the failing test"},
            "agent_context_limits": {},
        }

        await graph.compile(checkpointer=InMemorySaver()).ainvoke(
            state, {"configurable": {"thread_id": "review-in-a-node"}}
        )

        assert len(reviews) == 1
        assert reviews[0] is not None
        assert reviews[0].verdict == ToolApprovalVerdict.DENY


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
            truncated=True,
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
            "truncated": True,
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
