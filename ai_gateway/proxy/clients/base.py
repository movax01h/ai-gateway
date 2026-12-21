import json
from abc import ABC, abstractmethod
from contextvars import ContextVar
from typing import Any, Iterable, Mapping, Optional

import fastapi
import litellm
from fastapi import status
from fastapi.responses import JSONResponse
from gitlab_cloud_connector import GitLabUnitPrimitive
from langchain_core.messages.ai import UsageMetadata
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    create_pass_through_route,
)
from pydantic import BaseModel
from starlette.background import BackgroundTask

from ai_gateway.config import ConfigModelLimits
from ai_gateway.instrumentators.model_requests import (
    ModelRequestInstrumentator,
    init_llm_operations,
)
from ai_gateway.model_selection import (
    LLMDefinition,
    ModelSelectionConfig,
    base_model_of,
    ensure_paid_credits_model_access,
    normalize_model_name,
)
from ai_gateway.model_selection.boundary import (
    check_proxy_model,
    record_served_definition,
)
from ai_gateway.proxy.clients.caller_identity import resolve_caller_identity
from ai_gateway.vendor.langchain_litellm.litellm import _create_usage_metadata
from lib.billing_events import BillingEvent
from lib.billing_events.service import BillingEventService, ExecutionEnvironment
from lib.context.model import model_boundary_ctx
from lib.events import FeatureQualifiedNameStatic, GLReportingEventContext
from lib.internal_events.client import InternalEventsClient
from lib.jwt.model_boundary import allowed_identifiers, read_allowed_model_refs


async def extract_json_body(request: fastapi.Request) -> Any:
    body = await request.body()

    try:
        json_body = json.loads(body)
    except json.JSONDecodeError:
        raise fastapi.HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON"
        )

    return json_body


def _upstream_models_for_refs(refs: Iterable[str]) -> set[str]:
    identifiers = allowed_identifiers(refs)

    return {
        llm_def.params.model
        for identifier, llm_def in ModelSelectionConfig.instance()
        .get_llm_definitions()
        .items()
        if identifier in identifiers and llm_def.params.model
    }


def _single_model(candidates: list[LLMDefinition]) -> Optional[LLMDefinition]:
    """The candidate when they are all variants of one base model; None when there are none or several bases."""
    if len({base_model_of(candidate) for candidate in candidates}) != 1:
        return None
    return candidates[0]


def resolve_catalog_definition(
    route_provider: str, model_name: Any
) -> Optional[LLMDefinition]:
    """The catalog entry a provider's model name stands for on a proxy route, or None.

    The route provider's ``params.model`` is matched first. Failing that, the name with every non-alphanumeric
    character turned into ``_`` is matched against catalog identifiers and base models. A name that matches the
    variants of more than one base model is ambiguous and resolves to None, so it is never mapped onto a model the
    boundary might allow. That is checked across every match, before the variants this route serves are kept, so a
    base served on this route doesn't hide a different base that isn't. A name that matches only entries another
    provider serves resolves to None too: the request goes to this route's provider, so another provider's entry
    would be checked against the wrong provider.
    """
    if not isinstance(model_name, str):
        # A request body can carry anything in ``model``; only a string names a model.
        return None

    definitions = list(ModelSelectionConfig.instance().get_llm_definitions().values())
    on_route = [d for d in definitions if d.supports_proxy_provider(route_provider)]

    if exact := [d for d in on_route if d.params.model == model_name]:
        return _single_model(exact)

    # A normalised name is as long as the name, so one longer than every identifier and base model matches none of
    # them. Skipping it keeps the regex off a name of any length a request body carries.
    if len(model_name) > max(
        len(n) for d in definitions for n in (d.gitlab_identifier, d.base_model) if n
    ):
        return None

    normalised = normalize_model_name(model_name)
    matches = [
        d for d in definitions if normalised in (d.gitlab_identifier, d.base_model)
    ]
    if _single_model(matches) is None:
        return None

    candidates = [d for d in matches if d.supports_proxy_provider(route_provider)]
    if not candidates:
        return None
    candidates.sort(key=lambda d: d.gitlab_identifier != normalised)
    return candidates[0]


UNNAMED_MODEL = "the requested model"
# A proxy route has no request body limit, so a name the catalog doesn't resolve is echoed only up to this length. The
# catalog's identifiers and upstream names are far shorter.
_MAX_ECHOED_MODEL_NAME = 255


def _echoable(model_name: Any) -> bool:
    """Whether the refusal can name ``model_name`` as sent: a string short enough, that a JSON body can carry."""
    if not isinstance(model_name, str) or len(model_name) > _MAX_ECHOED_MODEL_NAME:
        return False
    try:
        model_name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def enforce_model_boundary(route_provider: str, model_name: Any) -> None:
    """Raise the boundary's refusal (an HTTP 403 body) if the request's model boundary refuses ``model_name``.

    The boundary is resolved once after authentication into ``model_boundary_ctx``. With none, nothing changes.
    Clients call this before the "Unsupported model" check, because the boundary names the rule that refuses.

    Args:
        route_provider: The provider the route proxies to (``proxy_provider`` in the catalog).
        model_name: The upstream model name the request targets.

    Raises:
        ModelBoundaryRefusal: The first rule that refuses the model.
    """
    if model_boundary_ctx.get() is None:
        return

    definition = resolve_catalog_definition(route_provider, model_name)
    if definition is not None:
        requested = definition.gitlab_identifier
    elif _echoable(model_name):
        requested = model_name
    else:
        # A body's ``model`` can be any JSON value. Echoing a list back breaks the refusal body's shape, NaN can't be
        # written as JSON at all, and a lone surrogate can't be encoded, so the refusal names it this way.
        requested = UNNAMED_MODEL
    check_proxy_model(definition, requested)


def record_proxy_model(model: "ProxyModel") -> None:
    """Record what a ``/v1/proxy/*`` request runs, for the response to say: the entry the boundary checked its name
    against. A name with no single catalog entry gets no headers.

    The routes call this once every check has passed and before the proxy client runs, so the record doesn't depend on
    which client the container provides.
    """
    if model_boundary_ctx.get() is None:
        return
    record_served_definition(
        resolve_catalog_definition(model.upstream_service, model.model_name)
    )


def enforce_model_allowlist(request: fastapi.Request, model_name: str) -> None:
    """Raise HTTP 403 if the token restricts models and ``model_name`` is not allowed.

    GitLab signs the allowlist into the token as ``gitlab_allowed_model_refs``. A token
    without the claim is unrestricted.

    Args:
        request: The incoming proxy request, authenticated with a verified token.
        model_name: The upstream model name the request targets.

    Raises:
        fastapi.HTTPException: 403 if the claim is present and does not allow the model.
        PaidCreditsModelAccessError: if a trial without purchased credits targets a paid
            model; reported as HTTP 403.
    """
    ensure_paid_credits_model_access(models=[model_name])

    claims = getattr(request.user, "claims", None)
    extra = (claims.extra if claims else None) or {}
    refs = read_allowed_model_refs(extra)
    if refs is None:
        return

    if model_name not in _upstream_models_for_refs(refs):
        raise fastapi.HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Model is not allowed by the namespace model allowlist",
        )


def _create_headers_to_upstream(
    headers_from_downstream: Mapping[str, str], allowed_headers_to_upstream: list[str]
) -> dict[str, str]:
    return {
        key: headers_from_downstream[key]
        for key in allowed_headers_to_upstream
        if key in headers_from_downstream
    }


def _create_headers_to_downstream(
    headers_from_upstream: dict[str, str], allowed_headers_to_downstream: list[str]
) -> dict[str, str]:
    return {
        key: headers_from_upstream[key]
        for key in allowed_headers_to_downstream
        if key in headers_from_upstream
    }


class ProxyModel(BaseModel):
    base_url: str
    """Base URL of the upstream service."""

    model_name: str
    """Model name from the request."""

    upstream_path: str
    """Upstream target path from the request."""

    stream: bool
    """Stream flag from the request."""

    upstream_service: str
    """Name of the upstream service."""

    headers_to_upstream: dict[str, str]
    """Update headers for vendor specific requirements."""

    allowed_upstream_models: list[str]
    """Allowed models to the upstream service."""

    allowed_headers_to_upstream: list[str]
    """Allowed request headers to the upstream service."""

    allowed_headers_to_downstream: list[str]
    """Allowed response headers to the downstream service."""


class BaseProxyModelFactory(ABC):
    @abstractmethod
    async def factory(self, request: fastapi.Request) -> ProxyModel:
        pass


class ProxyClient:
    def __init__(
        self,
        limits: ConfigModelLimits,
        internal_event_client: InternalEventsClient,
        billing_event_service: BillingEventService,
    ):
        self.limits = limits
        self.internal_event_client = internal_event_client
        self.billing_event_service = billing_event_service
        self.watcher = None
        self.user = None
        current_proxy_client.set(self)

    async def proxy(
        self, request: fastapi.Request, model: ProxyModel
    ) -> fastapi.Response:
        headers_to_upstream = _create_headers_to_upstream(
            request.headers, model.allowed_headers_to_upstream
        )
        headers_to_upstream.update(model.headers_to_upstream)

        upstream_service = model.upstream_service
        model_name = model.model_name

        try:
            with ModelRequestInstrumentator(
                model_engine=upstream_service,
                model_provider=upstream_service,
                model_name=model_name,
                limits=self.limits.for_model(engine=upstream_service, name=model_name),
            ).watch(
                stream=model.stream,
                unit_primitive=GitLabUnitPrimitive.AI_GATEWAY_MODEL_PROVIDER_PROXY,
                internal_event_client=self.internal_event_client,
                event_context=resolve_caller_identity(
                    request.headers
                ).to_event_context(),
            ) as watcher:
                # Setup token tracking
                self.watcher = watcher
                self.user = request.user
                init_llm_operations()

                endpoint_func = create_pass_through_route(
                    endpoint="",  # This is unused in the litellm code
                    target=f"{model.base_url}{model.upstream_path}",
                    custom_headers=headers_to_upstream,
                )
                response_from_upstream = await endpoint_func(
                    request,
                    None,  # FastAPI response object, to inject litellm headers into it, which we don't need
                    UserAPIKeyAuth(),  # LiteLLM-Proxy auth, which we don't use
                )
        except ProxyException as e:
            try:
                error_content = json.loads(e.message)
            except json.decoder.JSONDecodeError:
                error_content = {"message": e.message}
            # Return api.anthropic.com response for Anthropic error codes invalid_request_error
            return JSONResponse(
                status_code=int(e.code),
                content=error_content,
            )
        except Exception:
            raise fastapi.HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail="Bad Gateway"
            )

        headers_to_downstream = _create_headers_to_downstream(
            response_from_upstream.headers,
            model.allowed_headers_to_downstream,
        )

        if isinstance(response_from_upstream, fastapi.responses.StreamingResponse):
            return fastapi.responses.StreamingResponse(
                response_from_upstream.body_iterator,
                status_code=response_from_upstream.status_code,
                headers=headers_to_downstream,
                background=BackgroundTask(func=watcher.afinish),
            )
        return fastapi.Response(
            content=response_from_upstream.body,
            status_code=response_from_upstream.status_code,
            headers=headers_to_downstream,
        )


current_proxy_client: ContextVar[ProxyClient | None] = ContextVar(
    "current_proxy_client", default=None
)


def _usage_from_raw_response(usage: dict | None) -> UsageMetadata | None:
    if not usage:
        return None

    if "prompt_tokens" in usage:
        return _create_usage_metadata(usage)

    # Anthropic reports the uncached input apart from the cache tokens
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_creation = usage.get("cache_creation_input_tokens") or 0
    return _create_usage_metadata(
        {
            "prompt_tokens": (usage.get("input_tokens") or 0)
            + cache_read
            + cache_creation,
            "completion_tokens": usage.get("output_tokens") or 0,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        }
    )


async def litellm_async_success_callback(
    _kwargs, completion_obj, _start_time, _end_time
):
    proxy_client = current_proxy_client.get()
    if not proxy_client:
        return

    if usage := completion_obj.get("usage"):
        # LiteLLM supported model, get parsed data
        usage_metadata: UsageMetadata | None = _create_usage_metadata(usage)
    elif response := completion_obj.get("response"):
        # Raw response, fallback to simple parsing
        response_json = json.loads(response)
        usage_metadata = _usage_from_raw_response(response_json.get("usage"))
    else:
        return

    if not usage_metadata:
        return

    # Reset proxy client so the callback doesn't try to process other requests
    current_proxy_client.set(None)

    watcher = proxy_client.watcher
    # Only track token usage if we are indeed in the middle of an instrumentation call
    if not watcher:
        return

    gl_event_context = GLReportingEventContext.from_static_name(
        FeatureQualifiedNameStatic.AIGW_PROXY_USE, is_ai_catalog_item=False
    )
    # We're intentionally not using the model name returned by the upstream provider, because it may differ from the
    # one in the request (e.g. `gpt-5` vs `gpt-5-2025-08-07`), and for tracking we want to stick to known model values.
    proxy_client.watcher.register_token_usage(
        proxy_client.watcher.labels["model_name"], usage_metadata
    )

    # Track event only after `func` returns so we don't trigger a billable event if an exception occurred
    proxy_client.billing_event_service.track_billing(
        proxy_client.user,
        gl_event_context,
        event=BillingEvent.AIGW_PROXY_USE,
        execution_env=ExecutionEnvironment.DAP,
        category=__name__,
        unit_of_measure="request",
        quantity=1,
    )


litellm.logging_callback_manager.add_litellm_async_success_callback(
    litellm_async_success_callback
)
