"""Per-request model routing for Duo Developer.

Reads the task once, before the flow is built: the goal, with the triggering issue or merge request
as context. For a mention the task is the discussion that ends with the comment instead.
A small model picks the tag, with any BM25 `models_for_tags` keyword match passed to it as a hint.
The chosen tag's model becomes the request default.
"""

import asyncio
import json
import time
from collections.abc import Awaitable
from enum import StrEnum
from typing import Optional

import structlog
from gitlab_cloud_connector import CloudConnectorUser
from pydantic import BaseModel, ValidationError

from ai_gateway.model_selection import ModelBoundaryRefusal, ModelSelectionConfig
from ai_gateway.prompts.base import BasePromptRegistry
from ai_gateway.structured_logging import can_log_request_data
from duo_workflow_service.gitlab.gitlab_api import Project, extract_id_from_global_id
from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from duo_workflow_service.tracking.source_type import trackable_source_type
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.billing_events.service import LLMOperationType
from lib.context import extract_finish_reason
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
)
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events.ai_context import AIContext
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.context import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum

log = structlog.stdlib.get_logger("model_routing")

CLASSIFIER_PROMPT_ID = "classify_goal_tier"
# Haiku 5.5 thinks before answering: p90 2.9 s, slowest 4.9 s.
CLASSIFIER_TIMEOUT_S = 8.0
CLASSIFIER_MAX_CHARS = 6000
# Room kept for the issue or merge request, so a long goal, such as one with an inlined Workplan, can't crowd it out.
CLASSIFIER_CONTEXT_CHARS = 2000
RESOURCE_PATHS = {"work_item": "issues", "merge_request": "merge_requests"}
# Cancelled classifier calls that are still unwinding. The set keeps them from being garbage collected.
_cancelling_calls: set[asyncio.Future] = set()


def _forget_cancelled_call(call: asyncio.Future) -> None:
    _cancelling_calls.discard(call)
    # Reading the outcome keeps asyncio from logging "exception was never retrieved".
    if not call.cancelled() and (error := call.exception()) is not None:
        log.warning(
            "Cancelled classifier call failed while unwinding", error=str(error)
        )


def _cancel_without_waiting(call: asyncio.Future) -> None:
    call.cancel()
    _cancelling_calls.add(call)
    call.add_done_callback(_forget_cancelled_call)


async def _invoke_within[T](awaitable: Awaitable[T], timeout: float) -> T:
    """Await `awaitable`, raising `asyncio.TimeoutError` after `timeout` seconds.

    Unlike `asyncio.wait_for`, a timeout doesn't wait for the cancelled call to finish unwinding, so a slow cancel
    can't hold up the session.
    """
    call = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({call}, timeout=timeout)
    except asyncio.CancelledError:
        # The caller was cancelled: track the call the same way, so a failure while it unwinds is retrieved.
        _cancel_without_waiting(call)
        raise
    if done:
        return call.result()

    _cancel_without_waiting(call)
    raise asyncio.TimeoutError


class RoutingOutcome(StrEnum):
    """What happened after the classifier picked a routing tag.

    Attributes:
        ROUTED: The tag resolved to its own model, which is now the request's default.
        FALLBACK_DEFAULT: The tag has no resolvable model, so the request stays on the configured default.
    """

    ROUTED = "routed"
    FALLBACK_DEFAULT = "fallback_default"


class RoutingDecision(BaseModel):
    """The routing decision made for one workflow whose task the classifier assigned to a tag.

    Returned by `route_default_model` and emitted by `track_routing_decision`. Requests that take a bypass path
    (flag off, pinned model, an answer that is not a tag, a timeout or an error) have no decision.

    Attributes:
        feature_setting: The feature setting whose `models_for_tags` policy was used.
        tag: The tag the classifier picked.
        matched_keywords: The keywords passed to the classifier as a hint: every keyword of the first declared tag
            found in the task, copied from `unit_primitives.yml`. Empty when no keyword matched. They can belong to
            a different tag than `tag` when the classifier overrode the hint.
        outcome: Whether the tag's model was applied or the request fell back to the default.
        gitlab_identifier: The model the request is served by: the tag's model when routed, the default when it fell
            back.
        classifier_identifier: The model that classified the task and picked `tag` (the `classifier` tag's model, or
            the `small` tag's when there is none).
        trigger_event: The event that started a flow-triggered session, such as `mention` or `assign`. None when no
            event started it, the trigger context does not parse, or the event name is not a lowercase enum name
            of up to 64 characters.
    """

    feature_setting: str
    tag: str
    matched_keywords: list[str]
    outcome: RoutingOutcome
    gitlab_identifier: str
    classifier_identifier: str
    trigger_event: Optional[str] = None


class TriggerContext(BaseModel):
    """The `agent_platform_trigger_context` envelope that Rails sends when an event starts the session.

    Attributes:
        event_type: The event that started the session, such as `mention` or `assign`.
        triggering_conversation: The discussion that ends with the mention, or None when Rails sends none.
    """

    event_type: Optional[str] = None
    triggering_conversation: Optional[str] = None


async def route_default_model(
    goal: str,
    http_client: GitlabHttpClient,
    project: Optional[Project],
    additional_context: Optional[list[AdditionalContext]],
    user: CloudConnectorUser,
    prompt_registry: BasePromptRegistry,
) -> Optional[RoutingDecision]:
    """Route once per request with the classifier. Any failure keeps the default.

    https://gitlab.com/gitlab-org/gitlab/-/work_items/630219
    """
    if not is_feature_enabled(FeatureFlag.DUO_DEVELOPER_MODEL_ROUTING):
        return None
    try:
        resource = await resource_task_text(http_client, project, additional_context)
        task_chars = CLASSIFIER_MAX_CHARS - min(len(resource), CLASSIFIER_CONTEXT_CHARS)
        trigger = trigger_context(additional_context)
        # Rails sends the event name, so the same check as source_type keeps free text out of telemetry.
        trigger_event = trackable_source_type(trigger.event_type if trigger else None)
        if trigger is None or trigger.event_type != "mention":
            # The goal is the task, so keyword hints come from it alone. The issue or merge request is background.
            task = goal[:task_chars]
        else:
            # A mention's task is the discussion, ending with the comment that triggered it.
            task = (trigger.triggering_conversation or goal)[-task_chars:]
        return await route_default_model_by_classifier(
            task,
            user,
            prompt_registry,
            context=resource[: CLASSIFIER_MAX_CHARS - len(task)],
            trigger_event=trigger_event,
        )
    except Exception as e:
        log.warning("Model routing failed; keeping the default", error=str(e))
        return None


def envelope_fields(
    additional_context: Optional[list[AdditionalContext]], category: str
) -> dict:
    """Fields of the `additional_context` envelope in `category`, or {} when there is none."""
    envelope = next(
        (c for c in additional_context or [] if c.category == category), None
    )
    return json.loads(envelope.content) if envelope and envelope.content else {}


def trigger_context(
    additional_context: Optional[list[AdditionalContext]],
) -> Optional[TriggerContext]:
    """Parsed trigger context when an event started the session, otherwise None.

    Only a mention changes what is classified, so another trigger, or content that doesn't parse, routes by the goal
    instead of skipping routing.
    """
    envelope = next(
        (
            c
            for c in additional_context or []
            if c.category == "agent_platform_trigger_context"
        ),
        None,
    )
    if not (envelope and envelope.content):
        return None
    try:
        trigger = TriggerContext.model_validate_json(envelope.content)
    except ValidationError as e:
        # Invalid JSON is a ValidationError too. Input is tolerated, not enforced, so log only the error type:
        # the content can hold user text.
        log.debug("Ignoring malformed trigger context", error_type=type(e).__name__)
        return None
    return trigger


async def resource_task_text(
    http_client: GitlabHttpClient,
    project: Optional[Project],
    additional_context: Optional[list[AdditionalContext]],
) -> str:
    """Title and description of the triggering issue or merge request, or "" when there is none."""
    fields = envelope_fields(additional_context, "agent_platform_resource_context")
    path = RESOURCE_PATHS.get(fields.get("resource_type", ""))
    resource_id = str(fields.get("resource_id", ""))
    # The envelope comes from the client, so only an ASCII numeric IID may reach the API path.
    # `isdigit()` alone also accepts digits such as "²" or full-width "７".
    if not (project and path and resource_id.isascii() and resource_id.isdigit()):
        return ""
    response = await http_client.aget(
        path=f"/api/v4/projects/{project['id']}/{path}/{resource_id}",
        parse_json=False,
    )
    if not response.is_success():
        return ""
    body = (
        json.loads(response.body) if isinstance(response.body, str) else response.body
    )
    description = strip_html_comments(body.get("description") or "")
    return f"{body.get('title') or ''}\n\n{description}".strip()


def strip_html_comments(text: str) -> str:
    """Text without HTML comments, the guidance that issue and merge request templates leave in.

    An unclosed comment runs to the end, as it does when GitLab renders the description.
    """
    head, *comments = text.split("<!--")
    return head + "".join(comment.partition("-->")[2] for comment in comments)


async def route_default_model_by_classifier(
    task: str,
    user: CloudConnectorUser,
    prompt_registry: BasePromptRegistry,
    context: str = "",
    trigger_event: Optional[str] = None,
) -> Optional[RoutingDecision]:
    """Ask the classifier (or small) tag's model for a tag.

    The classifier reads `context`, the issue or merge request, apart from the task, and keyword hints come from the
    task alone. A timeout, an error or an answer that is not a tag keeps the default.
    """
    metadata_by_tag = current_model_metadata_with_size_context.get()
    if metadata_by_tag is None or not metadata_by_tag.feature_setting:
        return None
    config = ModelSelectionConfig.instance()
    feature_setting = metadata_by_tag.feature_setting
    hint_tag, hint_keywords = config.resolve_tag_for_goal(feature_setting, task) or (
        None,
        [],
    )
    hint_keyword = hint_keywords[0] if hint_keywords else None
    # A "classifier" tag pins the routing model; otherwise the small tag decides.
    classifier_model = metadata_by_tag.by_tag.get(
        "classifier", metadata_by_tag.by_tag.get("small")
    )
    if classifier_model is None:
        return None

    started, answer = time.monotonic(), "error"
    reasoning, stop_reason = "", None
    try:
        prompt = prompt_registry.get_on_behalf(
            user,
            CLASSIFIER_PROMPT_ID,
            "^1.0.0",
            model_metadata=classifier_model,
            internal_event_extra={"is_routing_call": True},
        )
        message = await _invoke_within(
            prompt.ainvoke(
                {
                    "goal": task,
                    "context": context,
                    "hint_tag": hint_tag,
                    "hint_keyword": hint_keyword,
                },
                operation_type=LLMOperationType.DECISION,
            ),
            CLASSIFIER_TIMEOUT_S,
        )
        text_answer = message.text()
        words = text_answer.lower().split()
        answer = words[0].strip(".:*") if words else ""
        # What follows the tier is the classifier's explanation, which restates the user's task.
        reasoning = text_answer.strip().partition("\n")[2].strip()
        finish_reason = extract_finish_reason(message.response_metadata or {})
        stop_reason = finish_reason.value if finish_reason else None
    except asyncio.TimeoutError:
        answer = "timeout"

    try:
        routed = (
            metadata_by_tag.get(answer) if answer in metadata_by_tag.by_tag else None
        )
    except ModelBoundaryRefusal:
        # The boundary refuses the tier's model, so the run keeps its default.
        routed = None
    log.info(
        "Classified goal tier",
        feature_setting=feature_setting,
        answer=answer,
        hint_tag=hint_tag,
        hint_keyword=hint_keyword,
        request_chars=len(task),
        resource_chars=len(context),
        latency_ms=round((time.monotonic() - started) * 1000),
        from_model=metadata_by_tag.default.llm_definition.gitlab_identifier,
        to_model=routed.llm_definition.gitlab_identifier if routed else None,
        stop_reason=stop_reason,
        # The reasoning quotes the task, so it is logged only where request data may be logged.
        **({"reasoning": reasoning} if can_log_request_data() else {}),
    )
    # The answer is model output, so only a tag declared in the policy may reach the event.
    policy = config.get_resolved_unit_primitive_config_map().get(feature_setting)
    if policy is None or answer not in policy.models_for_tags:
        return None
    if routed is None:
        served, outcome = metadata_by_tag.default, RoutingOutcome.FALLBACK_DEFAULT
    else:
        current_model_metadata_with_size_context.set(
            metadata_by_tag.model_copy(update={"default": routed})
        )
        current_model_metadata_context.set(routed)
        served, outcome = routed, RoutingOutcome.ROUTED

    return RoutingDecision(
        feature_setting=feature_setting,
        tag=answer,
        matched_keywords=hint_keywords,
        outcome=outcome,
        gitlab_identifier=served.llm_definition.gitlab_identifier,
        classifier_identifier=classifier_model.llm_definition.gitlab_identifier,
        trigger_event=trigger_event,
    )


def track_routing_decision(
    decision: RoutingDecision,
    workflow_id: str,
    internal_event_client: InternalEventsClient,
    *,
    source_type: Optional[str],
) -> None:
    """Emit one log line and one internal event for a routing decision.

    `workflow_id` goes in the AI context and is the join key to the billing
    event, which records the model that actually served the workflow under `metadata.workflow_id`.
    `source_type` is the workflow's `source_type` in GitLab, such as `flow_trigger` or `duo_cli_run`: where the
    session was started. It is None when GitLab sent none or a value that is not an enum name.
    """
    try:
        _track_routing_decision(
            decision, workflow_id, internal_event_client, source_type=source_type
        )
    except Exception:
        # Telemetry is best-effort; a failure must not block the workflow from starting.
        log.warning("Model routing telemetry failed", exc_info=True)


def _track_routing_decision(
    decision: RoutingDecision,
    workflow_id: str,
    internal_event_client: InternalEventsClient,
    *,
    source_type: Optional[str],
) -> None:
    source_type = trackable_source_type(source_type)
    fields = {**decision.model_dump(mode="json"), "source": source_type}

    if decision.outcome == RoutingOutcome.FALLBACK_DEFAULT:
        log.warning(
            "Routing tag has no resolvable model; keeping the default",
            workflow_id=workflow_id,
            **fields,
        )
    else:
        log.info("Routed model by goal", workflow_id=workflow_id, **fields)

    internal_event_client.track_event(
        event_name=EventEnum.WORKFLOW_MODEL_ROUTING_DECISION.value,
        additional_properties=InternalEventAdditionalProperties(
            label=decision.tag,
            property=decision.outcome.value,
            value=extract_id_from_global_id(workflow_id),
            source=source_type,
            **decision.model_dump(mode="json", exclude={"tag", "outcome"}),
        ),
        category=__name__,
        ai_context=AIContext(workflow_id=workflow_id),
    )
