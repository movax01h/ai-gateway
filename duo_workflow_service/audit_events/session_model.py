"""Resolve model details for audit events."""

from typing import Any, Optional

from duo_workflow_service.tracking.monitoring_context import resolve_model_identifier
from lib.context import current_model_metadata_context


def resolve_model_name(definition: Any) -> Optional[str]:
    """Return the provider model name, falling back to the definition name."""
    params = getattr(definition, "params", None)
    name = getattr(params, "model", None) or getattr(definition, "name", None)
    return name if name and isinstance(name, str) else None


def resolved_session_model() -> tuple[Optional[str], Optional[str]]:
    """Return the ``(model_name, model_identifier)`` of the selected model.

    The name is the provider model (``llm_definition.params.model``), falling back to ``llm_definition.name``. Both are
    ``None`` when the request carries no model metadata. Never reads secret fields such as ``api_key``.
    """
    metadata = current_model_metadata_context.get()
    definition = getattr(metadata, "llm_definition", None)
    return resolve_model_name(definition), resolve_model_identifier(metadata)
