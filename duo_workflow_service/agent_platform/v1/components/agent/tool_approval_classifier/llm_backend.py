"""The ``llm`` backend: one call to a generic LLM, answering through a response schema."""

from datetime import date
from typing import Any, Optional

import structlog.stdlib
from gitlab_cloud_connector import CloudConnectorUser
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from ai_gateway.prompts.base import BasePromptRegistry
from ai_gateway.response_schemas import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.request import (
    render_tool_approval_request,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.types import (
    ToolApprovalBackendName,
    ToolApprovalRequest,
    ToolApprovalReview,
    ToolApprovalVerdict,
)
from lib.context import get_model_metadata

__all__ = [
    "MAX_TOOL_APPROVAL_REVIEWER_CYCLES",
    "READ_ONLY_REVIEWER_TOOLS",
    "TOOL_APPROVAL_REVIEWER_AGENT_NAME",
    "TOOL_APPROVAL_REVIEW_MODEL_TAGS",
    "TOOL_APPROVAL_REVIEW_PROMPT_ID",
    "TOOL_APPROVAL_REVIEW_PROMPT_VERSION",
    "TOOL_APPROVAL_REVIEW_SCHEMA_ID",
    "TOOL_APPROVAL_REVIEW_SCHEMA_VERSION",
    "LLMReviewerBackend",
    "review_from_answer",
]

log = structlog.stdlib.get_logger(__name__)

TOOL_APPROVAL_REVIEW_PROMPT_ID = "tool_approval_review"
TOOL_APPROVAL_REVIEW_PROMPT_VERSION = "^1.2.0"
# The response schema the reviewer answers through: a ``verdict`` of allow, ask or deny, and a ``reason``.
TOOL_APPROVAL_REVIEW_SCHEMA_ID = "tool_approval_review"
TOOL_APPROVAL_REVIEW_SCHEMA_VERSION = "^1.0.0"
# A fast model: the user waits on every review.
TOOL_APPROVAL_REVIEW_MODEL_TAGS = "small"
# The ``agent_name`` the review's model calls log, as the reviewer agent's did, so review cost stays apart from the
# reviewed agent's.
TOOL_APPROVAL_REVIEWER_AGENT_NAME = "tool_approval_reviewer"

# The only tools the former reviewer agent may hold (see ``AgentComponent.compile_as_tool_approval_reviewer``), which
# is unused since the ``llm`` backend makes one prompt call.
READ_ONLY_REVIEWER_TOOLS = frozenset(
    {"read_file", "read_files", "grep", "find_files", "list_dir"}
)

# Most cycles a tool approval reviewer may run. A review must reach a verdict well inside the classifier's timeout, so
# its own loop bound, not the timeout, should end it: past it, the agent is told to wrap up and answer.
MAX_TOOL_APPROVAL_REVIEWER_CYCLES: int = 10


class LLMReviewerBackend:
    """Reviews a pending call with one ``tool_approval_review`` prompt call, without tools.

    The model gets only the response schema as a tool, and its answer is that tool's arguments: a reply in text is no
    verdict.

    Args:
        prompt_registry: Builds the review prompt.
        schema_registry: Resolves the response schema.
        user: The user the call is made on behalf of.
        internal_event_extra: Extra properties for the prompt's internal events.
        model: The reviewer's model, by GitLab identifier, when known. Only reported.
    """

    def __init__(
        self,
        *,
        prompt_registry: BasePromptRegistry,
        schema_registry: BaseResponseSchemaRegistry,
        user: CloudConnectorUser,
        internal_event_extra: Optional[dict[str, Any]] = None,
        model: Optional[str] = None,
    ):
        self._prompt_registry = prompt_registry
        self._response_schema = schema_registry.get(
            schema_id=TOOL_APPROVAL_REVIEW_SCHEMA_ID,
            schema_version=TOOL_APPROVAL_REVIEW_SCHEMA_VERSION,
        )
        self._user = user
        self._internal_event_extra = internal_event_extra or {}
        self._model = model

    @property
    def name(self) -> ToolApprovalBackendName:
        return ToolApprovalBackendName.LLM

    @property
    def model(self) -> Optional[str]:
        return self._model

    async def review(
        self, request: ToolApprovalRequest, config: RunnableConfig
    ) -> Optional[ToolApprovalReview]:
        """Ask the reviewer model for a verdict on one pending call.

        Returns:
            The review, or ``None`` when the model didn't answer through the response schema with a verdict.
        """
        # A response schema binds like a tool, as an agent component's does.
        tools: list[Any] = [self._response_schema]
        prompt = self._prompt_registry.get_on_behalf(
            self._user,
            TOOL_APPROVAL_REVIEW_PROMPT_ID,
            TOOL_APPROVAL_REVIEW_PROMPT_VERSION,
            model_metadata=get_model_metadata(TOOL_APPROVAL_REVIEW_MODEL_TAGS),
            tools=tools,
            # As AgentComponent: forcing a tool call fails with extended thinking, and a text reply is no verdict.
            tool_choice="auto",
            # Without model metadata for the `small` tag, fall back to the Duo Agent Platform's default model, as the
            # reviewer did when it ran as an agent component. The prompt declares no `models_from` of its own.
            is_graph_node=True,
            internal_event_extra=self._internal_event_extra,
        )
        message = await prompt.ainvoke(_prompt_inputs(request), config)

        review = review_from_answer(self._answer(message))
        if review is None:
            log.warning(
                "Tool approval reviewer answered without a verdict",
                tool_name=request.tool_name,
                backend=self.name.value,
            )
        return review

    def _answer(self, message: Any) -> Any:
        if not isinstance(message, AIMessage):
            return None
        for tool_call in message.tool_calls:
            if tool_call["name"] == self._response_schema.tool_title:
                return tool_call["args"]
        return None


def _prompt_inputs(request: ToolApprovalRequest) -> dict[str, Any]:
    context = request.flow_context
    inputs = context.get("inputs")
    standard_context = (
        inputs.get("agent_platform_standard_context")
        if isinstance(inputs, dict)
        else None
    )
    return {
        # The prompt's user template introduces it, so a change to that text bumps the prompt version.
        "goal": render_tool_approval_request(request),
        "today": context.get("current_date") or date.today().isoformat(),
        "project_id": context.get("project_id"),
        "project_url": context.get("project_http_url_to_repo"),
        "primary_branch": (
            standard_context.get("primary_branch")
            if isinstance(standard_context, dict)
            else None
        ),
    }


def review_from_answer(answer: Any) -> Optional[ToolApprovalReview]:
    """Read a verdict from the reviewer's structured answer, its response schema's arguments.

    The schema already makes ``verdict`` one of ``allow``, ``ask`` or ``deny``. This checks it again, so an answer of
    any other shape is no verdict, never a guess.

    Returns:
        The review, or ``None`` when the answer isn't a verdict.
    """
    if not isinstance(answer, dict):
        return None
    verdict = answer.get("verdict")
    reason = answer.get("reason")
    if not isinstance(verdict, str) or not isinstance(reason, (str, type(None))):
        return None
    try:
        return ToolApprovalReview(verdict=ToolApprovalVerdict(verdict), reason=reason)
    except ValueError:
        return None
