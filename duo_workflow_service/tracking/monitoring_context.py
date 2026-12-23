from contextvars import ContextVar
from typing import Any, Optional

from pydantic import BaseModel

from duo_workflow_service.gitlab.schema import PromptInjectionProtectionLevel

__all__ = ["MonitoringContext", "current_monitoring_context"]


def resolve_model_identifier(model_metadata: Optional[Any] = None) -> Optional[str]:
    """Return the identifier of the model described by ``model_metadata``.

    Uses ``identifier`` for custom and self-hosted models and ``name`` (the GitLab identifier) for GitLab models. Only
    non-empty strings qualify. Never reads secret fields such as ``api_key``.
    """
    candidates = (
        getattr(model_metadata, "identifier", None),
        getattr(model_metadata, "name", None),
    )
    return next((c for c in candidates if c and isinstance(c, str)), None)


class MonitoringContext(BaseModel):
    workflow_id: Optional[str] = None
    workflow_definition: Optional[str] = None
    flow_id: Optional[str] = None
    flow_version: Optional[str] = None
    schema_version: Optional[str] = None
    workflow_stop_reason: Optional[str] = None
    workflow_last_gitlab_status: Optional[str] = None
    tracing_enabled: Optional[str] = None
    use_ai_prompt_scanning: bool = False
    prompt_injection_protection_level: PromptInjectionProtectionLevel = (
        PromptInjectionProtectionLevel.LOG_ONLY
    )
    workflow_no_start_reason: Optional[str] = None
    model_identifier: Optional[str] = None

    def set_flow_identity(
        self,
        *,
        flow_id: Optional[str] = None,
        flow_version: Optional[str] = None,
        schema_version: Optional[str] = None,
    ) -> None:
        """Record resolved flow identity fields.

        Only truthy values are stored, so empty strings and None are ignored.
        The keyword-only signature is a contract with ``ResolvedFlow.tracking_fields``:
        an unknown key raises ``TypeError`` on ``**`` unpacking.
        """
        if flow_id:
            self.flow_id = flow_id
        if flow_version:
            self.flow_version = flow_version
        if schema_version:
            self.schema_version = schema_version

    def set_model_identifier(self, model_metadata: Optional[Any] = None) -> None:
        """Record the identifier of the model selected for this execution.

        Uses ``identifier`` for custom and self-hosted models and ``name`` (the GitLab identifier) for GitLab models,
        which matches the ``model_identifier`` in the prompt registry log. Only non-empty strings are stored, so a
        request without model metadata keeps the current value. Never reads secret fields such as ``api_key``.

        Args:
            model_metadata: The model metadata of the request, or ``None`` when the request has none.
        """
        value = resolve_model_identifier(model_metadata)
        if value:
            self.model_identifier = value

    def flow_versioning_fields(self) -> dict[str, str]:
        """Return the flow identity fields for tracing and observability.

        Unset or empty values are omitted so that legacy flows (which carry no versioning information) contribute
        nothing.
        """
        fields = {
            "flow_id": self.flow_id,
            "flow_version": self.flow_version,
            "schema_version": self.schema_version,
        }
        return {key: value for key, value in fields.items() if value}

    def event_context_fields(self) -> dict[str, str]:
        """Return the flow identity fields renamed for the ai_context Snowplow schema.

        Mirrors the names ``structured_logging.add_workflow_identity`` already
        renders in the structured logs, so DWS events, DWS logs, and
        ``Gitlab::Tracking::AiContext`` stay consistent. Unset or empty values
        are omitted so that legacy flows (which carry no versioning
        information) contribute nothing.
        """
        fields = {
            "flow_name": self.flow_id,
            "item_version": self.flow_version,
            "item_schema_version": self.schema_version,
        }
        return {key: value for key, value in fields.items() if value}


current_monitoring_context: ContextVar[MonitoringContext] = ContextVar(
    "current_monitoring_context", default=MonitoringContext()
)
