from datetime import date
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from ai_gateway.model_metadata import ModelMetadataByTag, build_model_metadata_by_tag
from ai_gateway.model_selection import ModelSelectionConfig
from ai_gateway.prompts import feature_roots
from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    LLMReviewerBackend,
    ToolApprovalBackendName,
    ToolApprovalRequest,
    ToolApprovalReview,
    ToolApprovalVerdict,
    review_from_answer,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.llm_backend import (
    TOOL_APPROVAL_REVIEW_MODEL_TAGS,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.request import (
    render_tool_approval_request,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.types import (
    MAX_REASON_CHARS,
)

SCHEMA_TOOL = "tool_approval_review_response"

FLOW_CONTEXT = {
    "goal": "Fix the failing test",
    "current_date": "2026-12-02",
    "project_id": 7,
    "project_http_url_to_repo": "https://gitlab.example.com/group/project.git",
    "inputs": {"agent_platform_standard_context": {"primary_branch": "main"}},
}

REQUEST = ToolApprovalRequest(
    tool_name="run_command",
    tool_args_json='{\n  "command": "make test"\n}',
    calling_agent="developer_agent",
    goal="Fix the failing test",
    display_message="Run `make test`",
    user_messages=("Fix the failing test", "Also run the linter"),
    agent_message="The test passes now. Shall I run the linter too?",
    recent_actions=('read_file {"file_path": "a.py"}',),
    flow_context=FLOW_CONTEXT,
)

BARE_REQUEST = ToolApprovalRequest(
    tool_name="run_command",
    tool_args_json="{}",
    calling_agent="developer_agent",
)


@pytest.fixture(name="feature_roots_registered", autouse=True)
def feature_roots_registered_fixture():
    with patch.dict(feature_roots._FEATURE_PROMPT_ROOTS):
        feature_roots.discover_feature_prompts()
        yield


def _answer(verdict: str = "allow", reason: str = "Runs the tests.") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": SCHEMA_TOOL,
                "args": {"verdict": verdict, "reason": reason},
                "id": "call_1",
            }
        ],
    )


class FakePrompt:
    def __init__(self, message: Any = None, error: Exception | None = None):
        self.message = message
        self.error = error
        self.calls: list[tuple[dict, Any]] = []

    async def ainvoke(self, inputs, config=None, **kwargs):
        self.calls.append((inputs, config))
        if self.error:
            raise self.error
        return self.message


class FakePromptRegistry:
    def __init__(self, prompt: FakePrompt):
        self.prompt = prompt
        self.calls: list[tuple[tuple, dict]] = []

    def get_on_behalf(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.prompt


def _backend(prompt: FakePrompt) -> tuple[LLMReviewerBackend, FakePromptRegistry]:
    registry = FakePromptRegistry(prompt)
    backend = LLMReviewerBackend(
        prompt_registry=registry,  # type: ignore[arg-type]
        schema_registry=ResponseSchemaRegistry(),
        user="user",
        internal_event_extra={"agent_name": "developer_agent"},
    )
    return backend, registry


class TestReviewFromAnswer:
    @pytest.mark.parametrize("verdict", list(ToolApprovalVerdict))
    def test_reads_the_verdict_and_reason(self, verdict):
        assert review_from_answer(
            {"verdict": verdict.value, "reason": "because"}
        ) == ToolApprovalReview(verdict=verdict, reason="because")

    def test_bounds_the_reason(self):
        review = review_from_answer(
            {"verdict": "deny", "reason": "x" * (MAX_REASON_CHARS * 2)}
        )

        assert review is not None
        assert len(review.reason) == MAX_REASON_CHARS

    @pytest.mark.parametrize(
        "answer",
        [
            "allow: runs the tests.",
            {"verdict": "Allow", "reason": "why"},
            {"verdict": "allow me to explain", "reason": "why"},
            {"verdict": ["allow"], "reason": "why"},
            {"verdict": "allow", "reason": ["why"]},
            {"reason": "why"},
            {},
            None,
        ],
    )
    def test_anything_but_a_schema_verdict_is_no_verdict(self, answer):
        assert review_from_answer(answer) is None


class TestLLMReviewerBackend:
    def test_is_the_llm_backend(self):
        backend, _ = _backend(FakePrompt())

        assert backend.name == ToolApprovalBackendName.LLM

    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict", list(ToolApprovalVerdict))
    async def test_returns_the_models_verdict(self, verdict):
        backend, _ = _backend(FakePrompt(_answer(verdict.value, "because")))

        assert await backend.review(REQUEST, {}) == ToolApprovalReview(
            verdict=verdict, reason="because"
        )

    @pytest.mark.asyncio
    async def test_makes_one_call_bound_to_the_response_schema_only(self):
        prompt = FakePrompt(_answer())
        backend, registry = _backend(prompt)

        await backend.review(REQUEST, {"tags": ["t"]})

        assert len(registry.calls) == 1
        _, kwargs = registry.calls[0]
        assert [tool.tool_title for tool in kwargs["tools"]] == [SCHEMA_TOOL]
        assert len(prompt.calls) == 1
        assert prompt.calls[0][1] == {"tags": ["t"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("request_", "expected_inputs"),
        [
            (
                REQUEST,
                {
                    "goal": render_tool_approval_request(REQUEST),
                    "today": "2026-12-02",
                    "project_id": 7,
                    "project_url": "https://gitlab.example.com/group/project.git",
                    "primary_branch": "main",
                },
            ),
            (
                BARE_REQUEST,
                {
                    "goal": render_tool_approval_request(BARE_REQUEST),
                    "today": date.today().isoformat(),
                    "project_id": None,
                    "project_url": None,
                    "primary_branch": None,
                },
            ),
        ],
        ids=["full_context", "no_project_context"],
    )
    async def test_reads_the_prompt_inputs_from_the_flow_context(
        self, request_, expected_inputs
    ):
        prompt = FakePrompt(_answer())
        backend, _ = _backend(prompt)

        await backend.review(request_, {})

        assert prompt.calls[0][0] == expected_inputs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message",
        [
            AIMessage(content="allow: looks fine to me."),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"file_path": "a"}, "id": "c"}
                ],
            ),
            _answer(verdict="maybe"),
            None,
        ],
        ids=["text", "another_tool", "malformed", "not_a_message"],
    )
    async def test_anything_but_a_schema_answer_is_no_verdict(self, message):
        backend, _ = _backend(FakePrompt(message))

        assert await backend.review(REQUEST, {}) is None


class TestReviewerModel:
    """The reviewer's model, as the shipped unit_primitives.yml resolves it."""

    @staticmethod
    def _by_tag(feature_setting: str) -> ModelMetadataByTag:
        by_tag = build_model_metadata_by_tag(
            feature_setting, fireworks_api_base_url="https://example.com"
        )
        # A copy, so a lookup that falls through to the default isn't mistaken for the `small` tag.
        return ModelMetadataByTag(default=by_tag["small"].model_copy(), by_tag=by_tag)

    @pytest.mark.parametrize(
        "feature_setting",
        [
            "duo_developer",
            "duo_agent_platform",
            "duo_agent_platform_agentic_chat",
        ],
    )
    def test_pins_the_reviewer_apart_from_the_routing_tiers(self, feature_setting):
        metadata = self._by_tag(feature_setting)
        reviewer = metadata.get(TOOL_APPROVAL_REVIEW_MODEL_TAGS)

        assert reviewer is metadata.by_tag["tool_approval_review"]
        assert reviewer.llm_definition.gitlab_identifier == "claude_haiku_5_5_vertex"

    def test_without_the_pin_the_reviewer_runs_on_the_small_tag(self):
        by_tag = build_model_metadata_by_tag(
            "duo_agent_platform", fireworks_api_base_url="https://example.com"
        )
        del by_tag["tool_approval_review"]
        metadata = ModelMetadataByTag(
            default=by_tag["small"].model_copy(), by_tag=by_tag
        )

        assert metadata.get(TOOL_APPROVAL_REVIEW_MODEL_TAGS) is metadata.by_tag["small"]

    def test_a_pooled_small_tag_always_comes_with_a_reviewer_pin(self):
        """A pooled `small` must not move the reviewer: pin the reviewer, or keep the pool at one model."""
        configs = ModelSelectionConfig.instance().get_unit_primitive_config_map()

        for feature_setting, config in configs.items():
            tags = config.models_for_tags
            if "small" not in tags or "tool_approval_review" in tags:
                continue

            assert len(tags["small"].models) == 1, (
                f"{feature_setting} pools `small` and has no `tool_approval_review` pin, "
                "so the reviewer's model would vary from session to session"
            )
