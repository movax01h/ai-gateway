from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from gitlab_cloud_connector import CloudConnectorUser
from pydantic import BaseModel, field_serializer

from lib.billing_events.client import BillingEvent, BillingEventsClient
from lib.billing_events.metrics import BillingEventDropReason
from lib.context.llm_operations import get_llm_operations
from lib.context.tool_executions import ToolExecutions
from lib.events.base import GLReportingEventContext

__all__ = [
    "BILL_ONCE_PER_WORKFLOW_FEATURES",
    "BillingEventService",
    "ExecutionEnvironment",
    "LLMOperation",
    "LLMOperationType",
    "SelfHostedLLMOperations",
]


# All valid operation types. When a new operation type is needed, add it here.
class LLMOperationType(StrEnum):
    STANDARD = "standard"
    COMPACTION_AUTO = "compaction_auto"
    COMPACTION_MANUAL = "compaction_manual"
    DECISION = "decision"
    WEB_SEARCH_AGENTCORE = "web_search_agentcore"


BILL_ONCE_PER_WORKFLOW_FEATURES: frozenset[str] = frozenset(
    {
        "business_context_security_guidelines",
        "code_review",
        "resolve_dependency_bump",
        "sast_fp_detection",
        "secrets_fp_detection",
        "resolve_sast_vulnerability",
    }
)


class ExecutionEnvironment(StrEnum):
    """Execution environment identifiers for billing categorization."""

    DAP = "duo_agent_platform"
    CODE_COMPLETIONS = "code_completions"
    CODE_GENERATIONS = "code_generations"


class LLMOperation(BaseModel):
    """Represents a single LLM operation with token usage and model metadata.

    Attributes:
        token_count: Total tokens used (prompt + completion)
        model_id: Identifier of the LLM model used
        model_engine: Engine that executed the model (e.g., 'litellm', 'anthropic')
        model_provider: Provider of the model (e.g., 'anthropic', 'openai')
        model_vendor: Vendor serving the model (e.g., 'anthropic', 'fireworks_ai', 'bedrock'), if known
        prompt_tokens: Number of tokens in the prompt
        completion_tokens: Number of tokens in the completion
        agent_name: Name of the agent that triggered this operation, if any
        cache_read_tokens: Number of (read) tokens in the cache
        cache_write_tokens: Number of (write) tokens in the cache
        operation_type: Categorizes the LLM call (e.g., 'standard', 'compaction_auto', 'compaction_manual')
        completed_at: UTC time the call completed, serialized as ISO 8601 with millisecond precision, if known
    """

    token_count: int
    model_id: str
    model_engine: str
    model_provider: str
    model_vendor: str | None = None
    prompt_tokens: int
    completion_tokens: int
    agent_name: str | None = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    operation_type: LLMOperationType = LLMOperationType.STANDARD
    completed_at: datetime | None = None

    @field_serializer("completed_at")
    def _serialize_completed_at(self, value: datetime | None) -> str | None:
        if value is None:
            return None

        # A naive datetime is taken as UTC, since `astimezone` would assume local time.
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)

        return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class SelfHostedLLMOperations:
    """Provides standardized LLM operations for self-hosted billing tracking."""

    @staticmethod
    def get_operations() -> list[LLMOperation]:
        """Get self-hosted LLM operations with standardized metadata.

        Returns:
            List containing a single LLMOperation with placeholder values for self-hosted billing.
        """
        return [
            LLMOperation(
                model_id="self-hosted-model",
                model_engine="litellm",
                model_provider="litellm",
                token_count=1,
                prompt_tokens=1,
                completion_tokens=1,
            )
        ]


class BillingEventService:
    """Service for tracking billable LLM operations and workflow events.

    This service handles billing event tracking across different deployment types (SaaS, self-hosted) and execution
    environments, ensuring proper LLM operation metadata is captured for billing purposes.
    """

    def __init__(self, client: BillingEventsClient):
        self.client = client

    @staticmethod
    def _resolve_llm_operations(
        llm_ops: list[LLMOperation] | None,
    ) -> list[dict[str, Any]]:
        if llm_ops:
            return [ops.model_dump() for ops in llm_ops]

        if raw_ops := get_llm_operations():
            # Context-based: validate raw dicts from request context and convert to serializable format
            return [LLMOperation.model_validate(ops).model_dump() for ops in raw_ops]

        raise ValueError("No LLM operations available for billing tracking")

    def track_billing(
        self,
        user: CloudConnectorUser,
        gl_context: GLReportingEventContext,
        *,
        workflow_id: str | None = None,
        event: BillingEvent,
        execution_env: ExecutionEnvironment,
        category: str,
        unit_of_measure: str = "request",
        quantity: int = 1,
        llm_ops: list[LLMOperation] | None = None,
        tool_execs: ToolExecutions | None = None,
        orbit_called: bool = False,
        source: str | None = None,
    ) -> bool:
        """Track billing for a workflow execution with LLM operation metadata.

        LLM operations are retrieved in priority order:
        1. Explicitly provided operations (llm_ops parameter)
        2. Operations from request context (via get_llm_operations)

        Args:
            user: CloudConnectorUser containing user claims and authentication info
            gl_context: GitLab reporting event context with feature metadata
            workflow_id: Optional unique identifier for the workflow being billed.
                Not applicable for stateless operations like code suggestions.
            event: Type of billable event being tracked
            execution_env: Execution environment where the workflow ran (e.g., DAP)
            category: Location or category where the billing event occurred
            unit_of_measure: Base unit for measurement (default: "request")
            quantity: Number of units consumed (default: 1)
            llm_ops: Optional explicit LLM operations to track. Use this for legacy code paths
                that don't work well with get_llm_operations(). Prefer migrating to get_llm_operations()
                for new implementations.
            tool_execs: Optional explicit tool names to track.
            orbit_called: Whether any Orbit tools were called during the workflow session.
            source: Optional entry point that started the workflow session (e.g. merge_request_code_conflict).

        Returns:
            True if the billing event was tracked, False if the client skipped it (for example, because billing
            events are disabled).

        Raises:
            ValueError: If no LLM operations are available from any source. The attempt is still counted in
                ``billing_events_emitted_total`` and ``billing_events_dropped_total{reason="missing_field"}``.

        Note:
            For self-hosted deployments, standardized placeholder operations are used since
            actual token counts and model details are not available from self-hosted providers.
        """
        # This service owns the emitted count for every attempt that goes through it: count before anything that can
        # fail, so a failure here still lowers the delivered / emitted ratio. send_billing_event does not count it
        # again.
        self.client.record_emitted(event)

        try:
            llm_operations = self._resolve_llm_operations(llm_ops)
        except ValueError:
            # Also covers pydantic.ValidationError, raised for malformed operations in the request context.
            self.client.record_dropped(BillingEventDropReason.MISSING_FIELD, event)
            raise

        metadata: dict[str, Any] = {
            "feature_qualified_name": gl_context.feature_qualified_name,
            "feature_ai_catalog_item": gl_context.feature_ai_catalog_item,
            "execution_environment": execution_env.value,
            "llm_operations": llm_operations,
            "tool_names": tool_execs or [],
            "orbit_called": orbit_called,
        }
        if workflow_id:
            metadata["workflow_id"] = workflow_id
        if source:
            metadata["source"] = source

        return self.client.send_billing_event(
            user,
            event,
            category,
            unit_of_measure=unit_of_measure,
            quantity=quantity,
            metadata=metadata,
        )
