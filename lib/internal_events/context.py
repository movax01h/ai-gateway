from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "RESERVED_AI_CONTEXT_EXTRA_KEYS",
    "EventContext",
    "InternalEventAdditionalProperties",
    "current_event_context",
    "merge_event_context_extra",
    "tracked_internal_events",
]

# Keys of EventContext.extra that feed identity fields on the ai_context
# Snowplow context (workflow_id/workflow_type/agent_name from callers,
# flow_name/item_version/item_schema_version from the DWS flow registry).
# Client-supplied `x-gitlab-tracking-context` must never be allowed to set
# these directly - see internal_events_interceptor.py and
# ai_gateway/api/middleware/internal_event.py.
RESERVED_AI_CONTEXT_EXTRA_KEYS = frozenset(
    {
        "workflow_id",
        "workflow_type",
        "agent_name",
        "flow_name",
        "item_version",
        "item_schema_version",
    }
)


class EventContext(BaseModel):
    """This model class represents the available attributes in the AI Gateway for the GitLab standard context.

    See https://gitlab.com/gitlab-org/iglu/-/tree/master/public/schemas/com.gitlab/gitlab_standard?ref_type=heads
    about the spec of the GitLab standard context.
    """

    # Opt out protected namespace "model_" (https://github.com/pydantic/pydantic/issues/6322).
    model_config = ConfigDict(protected_namespaces=())

    environment: Optional[str] = "development"
    source: Optional[str] = "ai-gateway-python"
    realm: Optional[str] = None
    instance_id: Optional[str] = None
    unique_instance_id: Optional[str] = None
    host_name: Optional[str] = None
    instance_version: Optional[str] = None
    global_user_id: Optional[str] = None
    user_id: Optional[str] = None
    user_type: Optional[str] = None
    billing_subject_id: Optional[str] = None
    billing_subject_global_user_id: Optional[str] = None
    context_generated_at: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)
    is_gitlab_team_member: Optional[bool] = None
    feature_enabled_by_namespace_ids: Optional[List[int]] = None
    project_id: Optional[int] = None
    namespace_id: Optional[int] = None
    ultimate_parent_namespace_id: Optional[int] = None
    plan: Optional[str] = None
    correlation_id: Optional[str] = None
    feature_enablement_type: Optional[str] = None
    client_name: Optional[str] = None
    client_version: Optional[str] = None
    client_type: Optional[str] = None
    interface: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    model_engine: Optional[str] = None
    model_name: Optional[str] = None
    model_provider: Optional[str] = None
    deployment_type: Optional[str] = None
    organization_id: Optional[int] = None


@dataclass
class InternalEventAdditionalProperties:
    """Internal event additional properties.

    Attributes:
        label: Label of the event. It's recommended to set an accessed unit primitive name for the event.
        property: Property for the event, representing a specific attribute.
        value: Numeric value associated with the event.
        extra: Additional key-value pairs that cannot be added to the standard context, label, or property.
            For Example `model_engine`, `prefix_length`, etc.
    """

    label: Optional[str] = None
    property: Optional[str] = None
    value: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(self, **kwargs):
        self.label = kwargs.pop("label", None)
        self.property = kwargs.pop("property", None)
        self.value = kwargs.pop("value", None)
        self.extra = kwargs


_DEFAULT_EVENT_CONTEXT = EventContext()

current_event_context: ContextVar[EventContext] = ContextVar(
    "current_event_context", default=_DEFAULT_EVENT_CONTEXT
)

tracked_internal_events: ContextVar[Set[str]] = ContextVar(
    "tracked_internal_events", default=set()
)


def merge_event_context_extra(**fields: Any) -> None:
    """Merge fields into the current request's event context ``extra``.

    Every internal event emitted later in this request picks them up, because
    ``InternalEventsClient.track_event`` merges ``EventContext.extra`` into the
    per-event extras. Rebinding ``context.extra`` on the shared object (rather
    than re-setting the ContextVar) is what makes the update visible to tasks
    that captured the context before this call - both workflow task spawns
    happen after the merge point anyway (``server.py`` ``workflow.run``,
    ``server.py`` ``receive_events``). The ``_DEFAULT_EVENT_CONTEXT``
    branch is a test-only safety net: its ``set()`` is invisible to already
    running sibling tasks, which is fine because production always has the
    interceptor-installed per-RPC context.
    """
    context = current_event_context.get()
    if context is _DEFAULT_EVENT_CONTEXT:
        context = EventContext()
        current_event_context.set(context)
    context.extra = {**(context.extra or {}), **fields}


merge_request_url_context: ContextVar[Optional[str]] = ContextVar(
    "merge_request_url", default=None
)
pipeline_source_context: ContextVar[Optional[str]] = ContextVar(
    "pipeline_source", default=None
)
