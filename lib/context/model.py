"""Model metadata context variable shared between services.

Provides access to the current model metadata within request context.
Note: Only the context variable is here. The actual ModelMetadata classes
remain in ai_gateway due to their complex dependencies.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

# The ModelMetadataByTag type is defined in ai_gateway.model_metadata
# We use Any here to avoid circular dependencies
current_model_metadata_with_size_context: ContextVar[Optional[Any]] = ContextVar(
    "current_model_metadata_with_size_context", default=None
)

# Backward-compatible alias used by ai_gateway HTTP middleware and API endpoints
current_model_metadata_context: ContextVar[Optional[Any]] = ContextVar(
    "current_model_metadata_context", default=None
)

# The single flow config id this request is authorized for. A restricted model
# (see ai_gateway/model_selection/model_restrictions.yml) is usable only when this
# id is one of that model's `feature_settings` (a flow's feature setting is its flow
# config id). None means no restricted model may be used.
# Set only by the Duo Workflow Service's ExecuteWorkflow, from a verified flow claim.
restricted_access_ctx: ContextVar[Optional[str]] = ContextVar(
    "restricted_access_ctx", default=None
)

# The signed gitlab_paid_credit_models_allowed claim of this request's token. False
# means models marked requires_paid_credits in models.yml may not be used (a
# self-managed trial without purchased credits); None means the token has no such
# claim. Set by authentication in the AI Gateway and the Duo Workflow Service.
paid_credit_models_allowed_ctx: ContextVar[Optional[bool]] = ContextVar(
    "paid_credit_models_allowed_ctx", default=None
)

# The model boundary of this request (lib.jwt.model_boundary.ModelBoundary), resolved once after the
# token is verified. None means the request carries no boundary and nothing changes.
model_boundary_ctx: ContextVar[Optional[Any]] = ContextVar(
    "model_boundary_ctx", default=None
)

# When the token this stream opened with expires, in epoch seconds. Set only when a model boundary governs
# the stream: the boundary in the token is what the stream runs on, so the stream must not outlive it.
stream_token_expires_at_ctx: ContextVar[Optional[int]] = ContextVar(
    "stream_token_expires_at_ctx", default=None
)

# Set when the boundary served another provider variant of the model the request named
# (ai_gateway.model_selection.boundary.BoundaryReroute), for the response to report.
model_boundary_reroute_ctx: ContextVar[Optional[Any]] = ContextVar(
    "model_boundary_reroute_ctx", default=None
)

# Set when the whole default pool of a feature is refused and another model answers instead
# (ai_gateway.model_selection.boundary.BoundaryDefaultSwap), for the Agentic Chat note.
model_boundary_default_swap_ctx: ContextVar[Optional[Any]] = ContextVar(
    "model_boundary_default_swap_ctx", default=None
)

# The note an ExecuteWorkflow call shows with its answer when the boundary changed what ran, or None. Set by the Duo
# Workflow Service model metadata interceptor.
model_boundary_note_ctx: ContextVar[Optional[str]] = ContextVar(
    "model_boundary_note_ctx", default=None
)


@dataclass(frozen=True)
class ServedModel:
    """What ran for a request the model boundary governs.

    A catalog identifier and its catalog provider, or a self-hosted identifier from the request that matches the pattern
    for header values, with provider self-hosted.
    """

    identifier: str
    provider: str


@dataclass
class ServedModelRecord:
    """Filled in where the model is finally chosen and read when the response starts.

    It is mutable because a context variable set inside a route isn't always visible to the middleware that writes the
    response headers, but an object both of them hold is.
    """

    served: Optional[ServedModel] = None


served_model_record_ctx: ContextVar[Optional[ServedModelRecord]] = ContextVar(
    "served_model_record_ctx", default=None
)

# Set by the Duo Workflow Service model metadata interceptor when the boundary refuses a model of an ExecuteWorkflow
# call (ai_gateway.model_selection.ModelBoundaryRefusal). The run fails with its message instead of starting.
model_boundary_refusal_ctx: ContextVar[Optional[Any]] = ContextVar(
    "model_boundary_refusal_ctx", default=None
)


def get_model_metadata(model_tags: list[str] | str | None = None) -> Optional[Any]:
    """Return model metadata for the given model tags, or None if no context is set."""
    if (models_metadata := current_model_metadata_with_size_context.get()) is not None:
        return models_metadata.get(model_tags)
    return None


@dataclass
class ModelBoundaryCheck:
    """Whether a model boundary check ran on this HTTP request: marked where one runs, read when the response starts.

    Only a request a check ran on confirms the boundary. A route that runs a model without checking it then fails closed
    at the sender, instead of confirming a boundary nothing applied. It is mutable because a context variable set inside
    a route isn't always visible to the middleware that writes the response headers, but an object both of them hold is.
    """

    ran: bool = False


model_boundary_check_ctx: ContextVar[Optional[ModelBoundaryCheck]] = ContextVar(
    "model_boundary_check_ctx", default=None
)


def mark_model_boundary_checked() -> None:
    """Record that the model boundary was checked on this request (outside an HTTP request, nothing to record)."""
    if (check := model_boundary_check_ctx.get()) is not None:
        check.ran = True
