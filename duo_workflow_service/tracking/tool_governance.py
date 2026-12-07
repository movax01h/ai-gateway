"""Product-analytics events for human-in-the-loop tool governance.

Privacy: payloads carry only the tool name, flow type, workflow id, and
outcome - never tool arguments, user/rejection text, patterns, or commands.
"""

from typing import Optional

from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.tracking.errors import log_exception
from lib.internal_events import InternalEventAdditionalProperties, InternalEventsClient
from lib.internal_events.event_enum import EventEnum

__all__ = ["track_tool_approval_classification", "track_tool_governance_event"]


def _count_governance_decision(
    event_name: EventEnum, flow_type: str, outcome: Optional[str]
) -> None:
    """Count the decision so a spike in blocks or prompts is visible without a user report.

    Guarded separately from the event below so that neither the counter nor the internal event can suppress the other.
    """
    try:
        duo_workflow_metrics.count_tool_governance_event(
            flow_type=flow_type,
            event=event_name.value,
            outcome=outcome or "none",
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        log_exception(e, extra={"event_name": str(event_name)})


def track_tool_governance_event(
    internal_event_client: InternalEventsClient,
    event_name: EventEnum,
    *,
    flow_type: str,
    flow_id: str,
    tool_name: Optional[str] = None,
    outcome: Optional[str] = None,
) -> None:
    """Track a tool-governance internal event.

    Tracking is strictly best-effort: any exception raised while building or
    emitting the event is logged and swallowed, so tracking must never break
    the enforcement paths (tool responses, approval flow) that call it.

    Args:
        internal_event_client: Client the event is emitted through.
        event_name: Governance event to emit.
        flow_type: Flow/workflow type (e.g. ``chat``), also used as category.
        flow_id: Workflow id used to correlate with other workflow events.
        tool_name: Name of the tool involved, when known.
        outcome: Approval outcome (``approval``/``rejection``/``modification``)
            for resolution events; ``None`` otherwise.
    """
    _count_governance_decision(event_name, flow_type, outcome)

    try:
        extra: dict = {}
        if tool_name is not None:
            extra["tool_name"] = tool_name

        additional_properties = InternalEventAdditionalProperties(
            label=flow_type,
            property=outcome or tool_name,
            value=flow_id,
            **extra,
        )
        internal_event_client.track_event(
            event_name=event_name.value,
            additional_properties=additional_properties,
            category=flow_type,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        log_exception(e, extra={"event_name": str(event_name)})


def track_tool_approval_classification(
    internal_event_client: InternalEventsClient,
    *,
    flow_type: str,
    flow_id: str,
    tool_name: str,
    backend: str,
    model: Optional[str],
    outcome: str,
    latency_ms: int,
    fallback: bool,
    truncated: bool = False,
) -> None:
    """Track one auto mode classifier review of a promoted tool call.

    Best-effort like ``track_tool_governance_event``: the metric and the event are each guarded, so neither can
    break the approval flow or suppress the other. Carries no tool arguments, messages, or reasons.

    Args:
        internal_event_client: Client the event is emitted through.
        flow_type: Flow/workflow type (e.g. ``chat``), also used as category.
        flow_id: Workflow id used to correlate with other workflow events.
        tool_name: The reviewed call's tool.
        backend: The backend that reviewed it (``openai_decisions`` or ``llm``).
        model: The backend's model, by GitLab identifier, when known.
        outcome: A verdict (``allow``, ``ask``, ``deny``) or why there was none (``no_verdict``, ``timeout``,
            ``error``, ``interrupted``).
        latency_ms: How long the review took.
        fallback: Whether the backend reviewed as the fallback.
        truncated: Whether the call's arguments were cut before the backend saw them.
    """
    try:
        duo_workflow_metrics.observe_tool_approval_classifier(
            flow_type=flow_type,
            backend=backend,
            outcome=outcome,
            seconds=latency_ms / 1000,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        log_exception(e, extra={"event_name": "tool_approval_classifier_metric"})

    try:
        internal_event_client.track_event(
            event_name=EventEnum.WORKFLOW_TOOL_CALL_CLASSIFIED.value,
            additional_properties=InternalEventAdditionalProperties(
                label=flow_type,
                property=outcome,
                value=flow_id,
                tool_name=tool_name,
                backend=backend,
                model=model,
                latency_ms=latency_ms,
                fallback=fallback,
                truncated=truncated,
            ),
            category=flow_type,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        log_exception(
            e, extra={"event_name": EventEnum.WORKFLOW_TOOL_CALL_CLASSIFIED.value}
        )
