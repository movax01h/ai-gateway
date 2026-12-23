import uuid
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field

CLOUDEVENT_SPEC_VERSION = "1.0"
CLOUDEVENT_SOURCE = "/duo_workflow_service"
CLOUDEVENT_DATA_CONTENT_TYPE = "application/json"


class AuditEventType(str, Enum):
    """Audit event types for CloudEvents `type` field.

    Member names must match their wire values (lowercased) since values are derived via auto().
    """

    @staticmethod
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()

    AI_AGENT_SESSION_STARTED = auto()
    AI_AGENT_SESSION_ENDED = auto()
    AI_USER_INPUT_RECEIVED = auto()
    AI_LLM_INPUT_SENT = auto()
    AI_LLM_RESPONSE_RECEIVED = auto()
    AI_USER_OUTPUT_DISPLAYED = auto()
    AI_TOOL_INVOKED = auto()
    AI_TOOL_RESPONSE_RECEIVED = auto()
    AI_TOOL_EXECUTION_FAILED = auto()
    AI_TOOL_EXECUTION_RETRIED = auto()
    AI_LLM_REQUEST_FAILED = auto()
    AI_WEB_SEARCH_INVOKED = auto()
    AI_WEB_FETCH_INVOKED = auto()


class AuditEvent(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: AuditEventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    workflow_id: str
    sequence: Optional[int] = None

    # Free text the collector may excerpt so the event fits its size cap. Its
    # `{field}_truncated` and `{field}_bytes` siblings are sent only when set.
    excerpt_field: ClassVar[Optional[str]] = None

    def to_cloudevent(self) -> dict[str, Any]:
        exclude = {"id", "event_type", "timestamp", "sequence"}
        field = self.excerpt_field
        if field and not getattr(self, f"{field}_truncated"):
            exclude |= {f"{field}_truncated", f"{field}_bytes"}
        data = self.model_dump(mode="json", exclude=exclude)
        if data.get("policy_ref") is None:
            data.pop("policy_ref", None)
        return {
            "specversion": CLOUDEVENT_SPEC_VERSION,
            "id": self.id,
            "type": self.event_type.value,
            "source": CLOUDEVENT_SOURCE,
            "subject": self.workflow_id,
            "time": self.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "datacontenttype": CLOUDEVENT_DATA_CONTENT_TYPE,
            "sequence": self.sequence,
            "data": data,
        }


class SessionStartedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_AGENT_SESSION_STARTED
    workflow_type: str
    goal: str
    # The model resolved at session start. Routing can replace a default model later, so `SessionEndedEvent` records
    # the model in effect at session end and the per-call LLM events carry the model that answered.
    model_name: Optional[str] = None
    model_identifier: Optional[str] = None


class SessionEndedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_AGENT_SESSION_ENDED
    status: str
    duration_seconds: Optional[float] = None
    error_message: Optional[str] = None
    # The model in effect at session end, after any routing. It can differ from `SessionStartedEvent`.
    model_name: Optional[str] = None
    model_identifier: Optional[str] = None


class UserInputReceivedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_USER_INPUT_RECEIVED
    input_type: str
    content: str
    content_length: int


class LlmInputSentEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_LLM_INPUT_SENT
    excerpt_field: ClassVar[Optional[str]] = "prompt_content"
    model_name: str
    prompt_content: str
    prompt_content_truncated: bool = False
    prompt_content_bytes: Optional[int] = None
    tools_bound: Optional[list[str]] = None


class LlmResponseReceivedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_LLM_RESPONSE_RECEIVED
    excerpt_field: ClassVar[Optional[str]] = "response_content"
    model_name: str
    response_content: str
    response_content_truncated: bool = False
    response_content_bytes: Optional[int] = None
    prompt_token_count: Optional[int] = None
    completion_token_count: Optional[int] = None
    finish_reason: Optional[str] = None
    latency_ms: Optional[float] = None


class UserOutputDisplayedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_USER_OUTPUT_DISPLAYED
    output_type: str
    content: str
    content_length: int


class ToolInvokedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_TOOL_INVOKED
    tool_name: str
    tool_args: Optional[dict[str, Any]] = None
    tool_call_id: Optional[str] = None
    # Source that authorized this tool call (an ApprovalSource string value).
    # Rails merges the CloudEvent `data` verbatim into
    # AuditEvents::AiAuditEvent#details, so this snake_case name is what shows up
    # in the persisted audit trail.
    approval_source: Optional[str] = None
    # Provenance of the policy that drove an auto/policy approval, when the
    # client supplied it (see policy_ref provenance, ai-assist!6444).
    policy_ref: Optional[dict[str, str]] = None


class ToolResponseReceivedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_TOOL_RESPONSE_RECEIVED
    excerpt_field: ClassVar[Optional[str]] = "response_content"
    tool_name: str
    response_content: str
    response_length: int  # characters in the full response
    response_content_truncated: bool = False
    response_content_bytes: Optional[int] = None  # UTF-8 bytes in the full response


class ToolExecutionFailedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_TOOL_EXECUTION_FAILED
    tool_name: str
    error_type: str
    error_message: str


class ToolExecutionRetriedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_TOOL_EXECUTION_RETRIED
    tool_name: str
    attempt_number: int
    max_attempts: int
    previous_error: Optional[str] = None


class LlmRequestFailedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_LLM_REQUEST_FAILED
    model_name: str
    error_type: str
    error_message: str
    latency_ms: Optional[float] = None


class WebSearchInvokedEvent(AuditEvent):
    """Separate from `ToolInvokedEvent`: compliance filters match on the event name."""

    event_type: AuditEventType = AuditEventType.AI_WEB_SEARCH_INVOKED
    model_name: str
    provider: str
    search_source: str
    """`native` when the model searched itself, `agentcore` when our tool did."""


class WebFetchInvokedEvent(AuditEvent):
    event_type: AuditEventType = AuditEventType.AI_WEB_FETCH_INVOKED
    model_name: str
    provider: str
    url: Optional[str] = None
