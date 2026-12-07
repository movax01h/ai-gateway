import time
from contextvars import ContextVar
from enum import StrEnum
from typing import Optional

import structlog
from prometheus_client import REGISTRY, Counter, Histogram

from lib.context import METADATA_LABELS, LLMFinishReason, build_metadata_labels

session_type_context: ContextVar[Optional[str]] = ContextVar(
    "session_type", default="unknown"
)
workflow_start_time: ContextVar[Optional[float]] = ContextVar(
    "workflow_start_time", default=None
)

log = structlog.stdlib.get_logger("monitoring")

AUDIT_EVENTS_BATCH_SIZE_BUCKETS = [1, 5, 10, 25, 50, 100, 200, 500]
# The collector caps a batch near MAX_BUFFER_BYTES (~3.75 MiB); buckets stop at 3 MiB.
AUDIT_EVENTS_PAYLOAD_BYTES_BUCKETS = [
    512,
    1_024,
    4_096,
    16_384,
    65_536,
    262_144,
    1_048_576,
    2_097_152,
    3_145_728,
]

# Buckets for outgoing gRPC action sizes (bytes).
# Top bucket (8 MiB) is above the 4 MiB transport limit so overflow magnitude is visible.
OUTGOING_ACTION_BYTES_BUCKETS = [
    1_024,
    16_384,
    65_536,
    262_144,
    1_048_576,
    2_097_152,
    4_194_304,
    8_388_608,
]

WORKFLOW_TIME_SCALE_BUCKETS = [
    0.1,
    0.5,
    1,
    2,
    5,
    10,
    20,
    30,
    60,
    120,
    300,
    600,
    1200,
    1800,
    3600,
]
LLM_TIME_SCALE_BUCKETS = [0.25, 0.5, 1, 2, 4, 7, 10, 20, 30, 60]
TOOL_CALL_TIME_SCALE_BUCKETS = [0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60]
FIRST_RESPONSE_SCALE_BUCKETS = [0.5, 1, 1.5, 2, 2.5, 3, 5, 10, 20, 30, 60]

LLM_FINISH_REASONS = LLMFinishReason.values()


class SessionTypeEnum(StrEnum):
    START = "start"
    RESUME = "resume"
    RETRY = "retry"


class DuoWorkflowMetrics:  # pylint: disable=too-many-instance-attributes,too-many-public-methods
    def __init__(self, registry=REGISTRY):
        self.workflow_duration = Histogram(
            "duo_workflow_total_seconds",
            "Total duration of Duo Workflow processing",
            ["workflow_type"],
            registry=registry,
            buckets=WORKFLOW_TIME_SCALE_BUCKETS,
        )

        self.tool_call_duration = Histogram(
            "duo_workflow_tool_call_seconds",
            "Duration of tool calls in Duo Workflow",
            ["tool_name", "flow_type"] + METADATA_LABELS,
            registry=registry,
            buckets=TOOL_CALL_TIME_SCALE_BUCKETS,
        )

        self.compute_duration = Histogram(
            "duo_workflow_compute_seconds",
            "Duration of computation in Duo Workflow service",
            ["operation_type"],
            registry=registry,
        )

        self.gitlab_response_duration = Histogram(
            "duo_workflow_gitlab_response_seconds",
            "Duration of GitLab instance responses",
            ["endpoint", "method"],
            registry=registry,
        )

        self.network_latency = Histogram(
            "duo_workflow_network_latency_seconds",
            "Network latency between Duo Workflow and other services",
            ["source", "destination"],
            registry=registry,
        )

        self.checkpoint_counter = Counter(
            "duo_workflow_checkpoint_total",
            "Count of checkpoint calls in Duo Workflow",
            ["endpoint", "status_code", "method"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_start_counter = Counter(
            "agent_platform_session_start_total",
            "Count of flow start events in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_retry_counter = Counter(
            "agent_platform_session_retry_total",
            "Count of flow retry events in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_reject_counter = Counter(
            "agent_platform_session_reject_total",
            "Count of flow reject events in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_resume_counter = Counter(
            "agent_platform_session_resume_total",
            "Count of flow resume events in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_success_counter = Counter(
            "agent_platform_session_success_total",
            "Count of successful flow completions in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_failure_counter = Counter(
            "agent_platform_session_failure_total",
            "Count of failed flows in Duo Workflow",
            ["flow_type", "failure_reason", "session_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_tool_failure_counter = Counter(
            "agent_platform_tool_failure_total",
            "Count of failed tools in Duo Workflow",
            ["flow_type", "tool_name", "failure_reason"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_image_fallback_counter = Counter(
            "agent_platform_image_fallback_total",
            "Count of requests retried without images after a provider rejected them",
            ["flow_type", "kind", "model_name", "model_vendor"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_receive_start_counter = Counter(
            "agent_platform_receive_start_total",
            "Count of receive start events in Duo Workflow",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_session_abort_counter = Counter(
            "agent_platform_session_abort_total",
            "Count of aborted sessions in Duo Agent Platform",
            ["flow_type", "session_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_response_schema_output_counter = Counter(
            "agent_platform_response_schema_output_total",
            "Count of response schema outputs tracked in Duo Workflow",
            ["flow_type", "component_name"] + METADATA_LABELS,
            registry=registry,
        )

        self.agent_platform_flow_route_decision_counter = Counter(
            "agent_platform_flow_route_decision_total",
            "Count of flow routing decisions in Duo Workflow",
            ["flow_type", "component_name", "route_value", "is_default_route"]
            + METADATA_LABELS,
            registry=registry,
        )

        self.chat_tool_call_budget_exhausted_counter = Counter(
            "agent_platform_chat_tool_call_budget_exhausted_total",
            "Count of Agentic Chat user requests that ran out of their tool call budget",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
        )

        self.compaction_execution_counter = Counter(
            "compaction_execution_total",
            "Count of compaction LLM call executions",
            ["flow_type", "agent_name", "status"] + METADATA_LABELS,
            registry=registry,
        )

        self.compaction_llm_duration = Histogram(
            "compaction_llm_duration_seconds",
            "Duration of compaction summarization LLM calls",
            ["flow_type", "agent_name"] + METADATA_LABELS,
            registry=registry,
            buckets=LLM_TIME_SCALE_BUCKETS,
        )

        self.time_to_first_response = Histogram(
            "duo_workflow_time_to_first_response_seconds",
            "Time from ExecuteWorkflow call to first outgoing action",
            ["flow_type"] + METADATA_LABELS,
            registry=registry,
            buckets=FIRST_RESPONSE_SCALE_BUCKETS,
        )

        self.audit_events_captured_counter = Counter(
            "duo_workflow_audit_events_captured_total",
            "Count of audit events captured by the collector",
            ["event_type"],
            registry=registry,
        )

        self.audit_events_sent_counter = Counter(
            "duo_workflow_audit_events_sent_total",
            "Count of audit events sent to GitLab",
            ["result"],
            registry=registry,
        )

        self.audit_events_dropped_counter = Counter(
            "duo_workflow_audit_events_dropped_total",
            "Count of audit events dropped before delivery",
            ["reason", "event_type", "field"],
            registry=registry,
        )

        self.audit_events_truncated_counter = Counter(
            "duo_workflow_audit_events_truncated_total",
            "Count of audit events whose content was excerpted to fit the size cap",
            ["event_type", "field"],
            registry=registry,
        )

        self.audit_events_batch_size = Histogram(
            "duo_workflow_audit_events_batch_size",
            "Number of events per audit event batch POST",
            [],
            registry=registry,
            buckets=AUDIT_EVENTS_BATCH_SIZE_BUCKETS,
        )

        self.audit_events_payload_bytes = Histogram(
            "duo_workflow_audit_events_payload_bytes",
            "Size in bytes of the serialized audit event batch payload",
            [],
            registry=registry,
            buckets=AUDIT_EVENTS_PAYLOAD_BYTES_BUCKETS,
        )

        self.audit_events_auto_flush_skipped_counter = Counter(
            "duo_workflow_audit_events_auto_flush_skipped_total",
            "Count of buffer-full auto-flush attempts skipped because no event loop was running",
            [],
            registry=registry,
        )

        self.duo_workflow_outgoing_action_bytes = Histogram(
            "duo_workflow_outgoing_action_bytes",
            "Serialized size of outgoing gRPC actions sent to clients",
            ["action_class"],
            registry=registry,
            buckets=OUTGOING_ACTION_BYTES_BUCKETS,
        )

        self.duo_workflow_oversized_outgoing_action_total = Counter(
            "duo_workflow_oversized_outgoing_action_total",
            "Outgoing actions dropped or failed for exceeding MAX_MESSAGE_SIZE",
            ["action_class"],
            registry=registry,
        )

        # No tool_name label: MCP tool names are client-supplied, so labelling by tool is
        # unbounded and the internal event already carries the name. `flow_type` is just as
        # client-supplied, but already labels 15 metrics here, so omitting it buys nothing.
        #
        # Legacy workflows (ToolsApprovalComponent) only emit blocked, through ToolsExecutor; they
        # emit no approval requested/resolved events. For a rate, divide by
        # duo_workflow_tool_call_seconds_count, which carries the same flow_type.
        #
        # Chat emits one resolved per user decision, not per call (documented in
        # config/events/resolve_duo_workflow_tool_approval.yml), so resolved and requested
        # are not 1:1 there. Alert on levels, not on their ratio.
        self.tool_governance_counter = Counter(
            "duo_workflow_tool_governance_total",
            "Count of human-in-the-loop tool governance decisions",
            ["flow_type", "event", "outcome"] + METADATA_LABELS,
            registry=registry,
        )

        # One observation per backend review of a promoted call in auto mode. `outcome` is
        # a verdict (allow, ask, deny) or why there was none (no_verdict, timeout, error,
        # interrupted); `backend` is openai_decisions or llm. Both are bounded enums.
        self.tool_approval_classifier_duration = Histogram(
            "duo_workflow_tool_approval_classifier_seconds",
            "Duration and outcome of auto mode tool-approval classifier reviews",
            ["flow_type", "backend", "outcome"] + METADATA_LABELS,
            registry=registry,
            buckets=TOOL_CALL_TIME_SCALE_BUCKETS,
        )

    def count_checkpoints(
        self,
        endpoint="unknown",
        status_code="unknown",
        method="unknown",
    ):
        self.checkpoint_counter.labels(
            endpoint=endpoint,
            status_code=status_code,
            method=method,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_start(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_start_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_retry(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_retry_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_reject(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_reject_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_resume(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_resume_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_success(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_success_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_failure(
        self,
        flow_type: str = "unknown",
        failure_reason: str = "unknown",
    ) -> None:
        self.agent_platform_session_failure_counter.labels(
            flow_type=flow_type,
            failure_reason=failure_reason,
            session_type=session_type_context.get(),
            **build_metadata_labels(),
        ).inc()

    def count_response_schema_output(
        self,
        flow_type: str = "unknown",
        component_name: str = "unknown",
    ) -> None:
        self.agent_platform_response_schema_output_counter.labels(
            flow_type=flow_type,
            component_name=component_name,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_session_abort(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_session_abort_counter.labels(
            flow_type=flow_type,
            session_type=session_type_context.get(),
            **build_metadata_labels(),
        ).inc()

    def count_tool_governance_event(
        self,
        flow_type: str = "unknown",
        event: str = "unknown",
        outcome: str = "none",
    ) -> None:
        """Count one governance decision.

        `event` must be an ``EventEnum`` value and `outcome` an ``EventPropertyEnum`` value or
        ``"none"``. Both are bounded on purpose; see the counter definition for why.

        `outcome` defaults to ``"none"`` rather than the ``"unknown"`` used elsewhere in this
        class, so events that carry no outcome land on one label value, not two.
        """
        self.tool_governance_counter.labels(
            flow_type=flow_type,
            event=event,
            outcome=outcome,
            **build_metadata_labels(),
        ).inc()

    def observe_tool_approval_classifier(
        self,
        flow_type: str = "unknown",
        backend: str = "unknown",
        outcome: str = "unknown",
        seconds: float = 0.0,
    ) -> None:
        """Record one auto mode classifier review: its backend, how it ended, and how long it took."""
        self.tool_approval_classifier_duration.labels(
            flow_type=flow_type,
            backend=backend,
            outcome=outcome,
            **build_metadata_labels(),
        ).observe(seconds)

    def count_agent_platform_tool_failure(
        self,
        flow_type: str = "unknown",
        tool_name: str = "unknown",
        failure_reason: str = "unknown",
    ) -> None:
        self.agent_platform_tool_failure_counter.labels(
            flow_type=flow_type,
            tool_name=tool_name,
            failure_reason=failure_reason,
            **build_metadata_labels(),
        ).inc()

    def count_image_fallback(
        self,
        flow_type: str = "unknown",
        kind: str = "unknown",
        model_name: str = "unknown",
        model_vendor: str = "unknown",
    ) -> None:
        self.agent_platform_image_fallback_counter.labels(
            flow_type=flow_type,
            kind=kind,
            model_name=model_name,
            model_vendor=model_vendor,
            **build_metadata_labels(),
        ).inc()

    def count_agent_platform_receive_start_counter(
        self,
        flow_type: str = "unknown",
    ) -> None:
        self.agent_platform_receive_start_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_chat_tool_call_budget_exhausted(self, flow_type: str = "unknown") -> None:
        self.chat_tool_call_budget_exhausted_counter.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).inc()

    def count_flow_route_decision(
        self,
        flow_type: str = "unknown",
        component_name: str = "unknown",
        route_value: str = "unknown",
        is_default_route: bool = False,
    ) -> None:
        self.agent_platform_flow_route_decision_counter.labels(
            flow_type=flow_type,
            component_name=component_name,
            route_value=route_value,
            is_default_route=str(is_default_route).lower(),
            **build_metadata_labels(),
        ).inc()

    def count_compaction_execution(
        self,
        flow_type: str = "unknown",
        agent_name: str = "unknown",
        status: str = "unknown",
    ) -> None:
        self.compaction_execution_counter.labels(
            flow_type=flow_type,
            agent_name=agent_name,
            status=status,
            **build_metadata_labels(),
        ).inc()

    def time_compaction_llm(
        self, flow_type: str = "unknown", agent_name: str = "unknown"
    ):
        return self._timer(
            lambda duration: self.compaction_llm_duration.labels(
                flow_type=flow_type,
                agent_name=agent_name,
                **build_metadata_labels(),
            ).observe(duration)
        )

    def time_tool_call(self, tool_name="unknown", flow_type="unknown"):
        return self._timer(
            lambda duration: self.tool_call_duration.labels(
                tool_name=tool_name,
                flow_type=flow_type,
                **build_metadata_labels(),
            ).observe(duration)
        )

    def time_compute(self, operation_type="unknown"):
        return self._timer(
            lambda duration: self.compute_duration.labels(
                operation_type=operation_type
            ).observe(duration)
        )

    def time_gitlab_response(self, endpoint="unknown", method="unknown"):
        return self._timer(
            lambda duration: self.gitlab_response_duration.labels(
                endpoint=endpoint, method=method
            ).observe(duration)
        )

    def time_network_latency(self, source="unknown", destination="unknown"):
        return self._timer(
            lambda duration: self.network_latency.labels(
                source=source, destination=destination
            ).observe(duration)
        )

    def time_workflow(self, workflow_type="unknown"):
        return self._timer(
            lambda duration: self.workflow_duration.labels(
                workflow_type=workflow_type
            ).observe(duration)
        )

    def count_audit_events_captured(self, event_type: str = "unknown") -> None:
        """Increment the audit events captured counter.

        Args:
            event_type: Type of the captured audit event.
        """
        self.audit_events_captured_counter.labels(event_type=event_type).inc()

    def count_audit_events_sent(self, result: str = "unknown", amount: int = 1) -> None:
        """Increment the audit events sent counter.

        Args:
            result: Outcome label for the send attempt. Expected values: ``"success"``,
                ``"http_error"``, ``"exception"``.
            amount: Number of individual events in the batch.
        """
        self.audit_events_sent_counter.labels(result=result).inc(amount)

    def count_audit_events_dropped(
        self,
        reason: str = "unknown",
        event_type: str = "unknown",
        field: str = "none",
        amount: int = 1,
    ) -> None:
        """Increment the audit events dropped counter.

        Args:
            reason: Why the events were dropped before delivery. Expected values:
                ``"http_error"`` (non-retryable HTTP status), ``"retries_exhausted"``,
                ``"version_unsupported"``, ``"event_too_large"`` (a single event
                exceeds the size cap), ``"cancelled"`` (final flush was cancelled),
                ``"client_stream_closed"`` (the client stream closed, so no executor can
                relay the batch).
            event_type: Type of the dropped event. Set for ``event_too_large``, which
                drops one identified event; ``"unknown"`` for batch-level drops that
                span mixed event types.
            field: Name of the oversized field. Set for ``event_too_large``; ``"none"``
                for reasons not attributable to a single field.
            amount: Number of individual events dropped.
        """
        self.audit_events_dropped_counter.labels(
            reason=reason, event_type=event_type, field=field
        ).inc(amount)

    def count_audit_events_truncated(
        self, event_type: str = "unknown", field: str = "none"
    ) -> None:
        """Increment the audit events truncated counter.

        Args:
            event_type: Type of the truncated audit event.
            field: Name of the excerpted field. Shares the ``"none"`` sentinel with
                the dropped counter for consistency; callers always pass a real field.
        """
        self.audit_events_truncated_counter.labels(
            event_type=event_type, field=field
        ).inc()

    def count_audit_events_auto_flush_skipped(self) -> None:
        """Increment the counter of buffer-full auto-flush attempts skipped because no event loop was running."""
        self.audit_events_auto_flush_skipped_counter.inc()

    def observe_audit_events_batch_size(self, size: int) -> None:
        """Record the number of events in an audit event batch POST.

        Args:
            size: Number of events in the batch.
        """
        self.audit_events_batch_size.observe(size)

    def observe_audit_events_payload_bytes(self, num_bytes: int) -> None:
        """Record the size of a serialized audit event batch payload.

        Args:
            num_bytes: Payload size in bytes (UTF-8 encoded JSON).
        """
        self.audit_events_payload_bytes.observe(num_bytes)

    def observe_outgoing_action_bytes(self, action_class: str, num_bytes: int) -> None:
        """Record the serialized size of an outgoing gRPC action."""
        self.duo_workflow_outgoing_action_bytes.labels(
            action_class=action_class
        ).observe(num_bytes)

    def count_oversized_outgoing_action(self, action_class: str) -> None:
        """Increment the counter of outgoing actions dropped or failed for exceeding MAX_MESSAGE_SIZE."""
        self.duo_workflow_oversized_outgoing_action_total.labels(
            action_class=action_class
        ).inc()

    def record_time_to_first_response(
        self,
        flow_type: str = "unknown",
    ) -> None:
        """Record the time to first response ready metric.

        Args:
            flow_type: Type of flow being executed
        """
        start_time = workflow_start_time.get()
        if start_time is None or start_time <= 0:
            return

        duration = time.time() - start_time
        self.time_to_first_response.labels(
            flow_type=flow_type,
            **build_metadata_labels(),
        ).observe(duration)
        log.info(
            "Recorded time to first response",
            duration_s=duration,
            **build_metadata_labels(),
        )

    class _timer:
        def __init__(self, callback):
            self.callback = callback
            self.start_time = None

        def __enter__(self):
            self.start_time = time.time()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.start_time is not None:
                duration = time.time() - self.start_time
                self.callback(duration)
            else:
                log.warning("Timer was not started")
                self.callback(0.0)
