import json
from typing import Callable, Collection, Optional

import grpc
import structlog
from gitlab_cloud_connector import CloudConnectorUser

from ai_gateway.config import get_config
from ai_gateway.feature_allowlist import (
    ClientModelRequest,
    check_client_model_metadata,
    dws_client_model_request_context,
)
from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    ModelMetadataByTag,
    TypeModelMetadata,
    build_default_feature_setting_metadata,
    build_model_metadata_by_tag,
    create_model_metadata_by_tag,
    drop_default_model_ref,
    resolve_provider_aware_metadata,
)
from ai_gateway.model_selection import (
    LLMDefinition,
    ModelBoundaryRefusal,
    ModelSelectionError,
)
from ai_gateway.model_selection.boundary import (
    boundary_note,
    check_model,
    check_model_metadata,
    rerouted_effort,
    route_named_model,
    tag_model_refusal,
)
from duo_workflow_service.interceptors import abort_handler
from duo_workflow_service.interceptors.authentication_interceptor import (
    current_user as current_user_context_var,
)
from duo_workflow_service.interceptors.authentication_interceptor import (
    oidc_gitlab_url,
)
from lib.context import (
    StarletteUser,
    current_model_metadata_context,
    current_model_metadata_with_size_context,
)
from lib.context.model import (
    model_boundary_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_note_ctx,
    model_boundary_refusal_ctx,
    model_boundary_reroute_ctx,
)
from lib.jwt import MODEL_BOUNDARY_SET_ASIDE_HEADER, issued_by_gitlab

log = structlog.stdlib.get_logger("model_metadata_interceptor")

EXECUTE_WORKFLOW_METHOD = "ExecuteWorkflow"


def _bounded(
    metadata: TypeModelMetadata,
    feature_setting: Optional[str],
    rebuild: Callable[[LLMDefinition, Optional[str]], TypeModelMetadata],
) -> TypeModelMetadata:
    """The model as it is, or on another provider of the same base model when the boundary blocks only its provider.

    The other provider keeps the effort level the person picked for the model, when it offers that level.

    Raises:
        ModelBoundaryRefusal: The boundary refuses the model.
    """
    if isinstance(metadata, AmazonQModelMetadata) or metadata.is_custom_model:
        check_model_metadata(metadata)
        return metadata
    definition = metadata.llm_definition
    routed = route_named_model(definition, feature_setting)
    if routed is definition:
        return metadata
    return rebuild(routed, rerouted_effort(routed, metadata.effort))


def _apply_boundary(
    by_tag: ModelMetadataByTag,
    feature_setting: Optional[str],
    rebuild: Callable[[LLMDefinition, Optional[str]], TypeModelMetadata],
) -> None:
    """Check the default model against the request's boundary, re-routing it in place.

    The tag models wait for ``bound_tag_models``: only the flow, known once the request is read, says which tags the
    run can use.

    Raises:
        ModelBoundaryRefusal: The boundary refuses the default model.
    """
    if model_boundary_ctx.get() is None:
        return
    by_tag.default = _bounded(by_tag.default, feature_setting, rebuild)


def _rebuild(
    user: Optional[CloudConnectorUser],
) -> Callable[[LLMDefinition, Optional[str]], TypeModelMetadata]:
    config = get_config()
    model_keys = (
        config.model_keys.model_dump()
        if hasattr(config.model_keys, "model_dump")
        else dict(config.model_keys)
    )
    return lambda definition, effort: resolve_provider_aware_metadata(
        definition,
        provider_keys=model_keys,
        fireworks_api_base_url=config.fireworks_api_base_url,
        session_id=user.global_user_id if user else None,
        effort=effort,
    )


def bound_tag_models(tags: Collection[str], user: CloudConnectorUser) -> None:
    """Check the request's models for the tags a run can use against its boundary, re-routing them in place.

    Any other tag is checked only when a step asks for it (``ModelMetadataByTag.get``). A blocked tag model refuses the
    run: it is never swapped for another model.

    Raises:
        ModelBoundaryRefusal: The boundary refuses the model of one of ``tags``.
    """
    by_tag = current_model_metadata_with_size_context.get()
    if model_boundary_ctx.get() is None or by_tag is None:
        return
    request = dws_client_model_request_context.get()
    feature_setting = by_tag.feature_setting or (
        request.feature_setting if request else None
    )
    rebuild = _rebuild(user)
    # The note reports the default model's re-route, not a tag model's.
    default_reroute = model_boundary_reroute_ctx.get()
    try:
        for tag, metadata in list(by_tag.by_tag.items()):
            if tag not in tags:
                continue
            model_boundary_reroute_ctx.set(None)
            try:
                served = _bounded(metadata, feature_setting, rebuild)
            except ModelBoundaryRefusal as refusal:
                raise tag_model_refusal(
                    refusal, metadata.llm_definition, feature_setting
                ) from refusal
            if served is not metadata:
                served.add_user(user)
                by_tag.by_tag[tag] = served
            _log_tag_reroute(served)
    finally:
        model_boundary_reroute_ctx.set(default_reroute)


def _log_tag_reroute(served: TypeModelMetadata) -> None:
    """Log a tag model the boundary moved to another provider: the note and the response report only the default model.

    Only the server's own names go in the line, never claims, tokens or metadata.
    """
    reroute = model_boundary_reroute_ctx.get()
    if (
        reroute is None
        or served.llm_definition.gitlab_identifier != reroute.served_model
    ):
        return
    log.info(
        "Model boundary re-routed a tag model",
        requested_model=reroute.requested_model,
        served_model=reroute.served_model,
        provider=served.llm_definition.provider,
        set_by=reroute.set_by,
        policy_version=reroute.policy_version,
    )


def _set_aside_ref(metadata: dict[str, str]) -> Optional[str]:
    """The model an administrator chose that Rails set aside, read only beside a token no client holds.

    Rails sets it aside for the GitLab default, or, on a request that names a model, for another provider of it.
    """
    user = current_user_context_var.get(None)
    if not issued_by_gitlab(getattr(user, "claims", None), oidc_gitlab_url()):
        return None
    return metadata.get(MODEL_BOUNDARY_SET_ASIDE_HEADER) or None


def _note(
    feature_setting: Optional[str],
    ran: TypeModelMetadata,
    metadata: dict[str, str],
    named: bool,
) -> Optional[str]:
    """The note for the run, which never changes what runs: anything that goes wrong leaves it out."""
    if model_boundary_ctx.get() is None or isinstance(ran, AmazonQModelMetadata):
        return None
    if ran.is_custom_model:
        return None
    try:
        return boundary_note(
            feature_setting, ran.llm_definition, _set_aside_ref(metadata), named
        )
    except Exception as error:  # pylint: disable=broad-except
        log.warning("Model boundary note left out", error=str(error))
        return None


def _refuse(
    refusal: ModelBoundaryRefusal, handler_call_details: grpc.HandlerCallDetails
) -> Optional[grpc.RpcMethodHandler]:
    """Abort the call with the refusal body as JSON, or, for ExecuteWorkflow, record it for the run (None).

    ExecuteWorkflow fails the run with the refusal's message, so the person sees why, and then ends the call with
    PERMISSION_DENIED and the same JSON.
    """
    if handler_call_details.method.rsplit("/", 1)[-1] != EXECUTE_WORKFLOW_METHOD:
        # ExecuteWorkflow logs its refusal when it fails the run (server._boundary_rejection).
        log.info(
            "Model boundary refused the request",
            **refusal.log_fields(),
            method=handler_call_details.method,
        )
        return abort_handler(
            grpc.StatusCode.PERMISSION_DENIED,
            json.dumps(refusal.body(), separators=(",", ":")),
        )
    model_boundary_refusal_ctx.set(refusal)
    return None


class ModelMetadataInterceptor(grpc.aio.ServerInterceptor):
    """Interceptor that handles model metadata propagation."""

    X_GITLAB_AGENT_PLATFORM_MODEL_METADATA = "x-gitlab-agent-platform-model-metadata"

    async def intercept_service(self, continuation, handler_call_details):

        model_boundary_refusal_ctx.set(None)
        model_boundary_reroute_ctx.set(None)
        model_boundary_default_swap_ctx.set(None)
        model_boundary_note_ctx.set(None)
        requested = None
        metadata = dict(handler_call_details.invocation_metadata)
        raw_metadata = metadata.get(self.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA, "")
        dws_client_model_request_context.set(None)
        try:
            data = json.loads(raw_metadata)
            # The load-balanced default is no model choice, so the check and model routing see an unpinned request.
            drop_default_model_ref(data)
            # Read the request first: the builders below change the mapping they get.
            request = ClientModelRequest.from_raw(data)
            feature_setting = (
                data.get("feature_setting") if isinstance(data, dict) else None
            )
            requested = (
                (data.get("identifier") or data.get("name"))
                if isinstance(data, dict)
                else None
            )

            config = get_config()
            model_keys = (
                config.model_keys.model_dump()
                if hasattr(config.model_keys, "model_dump")
                else dict(config.model_keys)
            )

            if (
                isinstance(data, dict)
                and data.get("provider") == "gitlab"
                and (data.get("identifier") or data.get("feature_setting"))
            ):
                default = build_default_feature_setting_metadata(
                    feature_setting=data.get("feature_setting"),
                    identifier=data.get("identifier") or None,
                    model_keys=model_keys,
                    fireworks_api_base_url=config.fireworks_api_base_url,
                    user=current_user_context_var.get(),
                    effort=data.get("effort"),
                )

                # Populate the tag -> model map from the feature setting's
                # models_for_tags config so component `model_tags` resolve for
                # gitlab-provider requests (the standard Duo Agent Platform path).
                # Without this, by_tag stays empty and every tag falls back to
                # the default model.
                by_tag = build_model_metadata_by_tag(
                    data.get("feature_setting"),
                    provider_keys=model_keys,
                    fireworks_api_base_url=config.fireworks_api_base_url,
                )
                model_metadata_by_tag = ModelMetadataByTag(
                    default=default,
                    by_tag=by_tag,
                    # A pinned identifier is the user's choice. Routing only rewrites a
                    # default that came from the feature setting.
                    feature_setting=(
                        None if data.get("identifier") else data.get("feature_setting")
                    ),
                )
            else:
                # `data` may be a "provider stickiness" replay of previously checkpointed
                # metadata — GitLab Rails echoes it back verbatim on workflow resume. That
                # checkpoint blob serializes the resolved model as flat `api_key`/`endpoint`
                # fields, not the `provider_keys`/`fireworks_api_base_url` shape this parser
                # reads, so a replayed Fireworks/Mistral model never carries a usable key or
                # endpoint on its own. Backfill both from server config whenever the request
                # doesn't supply its own, so stickiness replay still authenticates. Genuine
                # client-supplied values (e.g. self-hosted BYO key) always win.
                if isinstance(data, dict):
                    if not data.get("provider_keys"):
                        data["provider_keys"] = model_keys
                    if not data.get("fireworks_api_base_url"):
                        data["fireworks_api_base_url"] = config.fireworks_api_base_url

                model_metadata_by_tag = create_model_metadata_by_tag(data)

            # Keep the request only once its metadata is built: a header that fails to build runs without it.
            dws_client_model_request_context.set(request)
            user = current_user_context_var.get()
            # Before the allowlist, whose fallback would replace a model the boundary refuses. A replayed model on
            # resume goes through the same check.
            _apply_boundary(model_metadata_by_tag, feature_setting, _rebuild(user))
            # The tag models come from the same client `feature_setting` as the allowlist,
            # so only the default model needs the allowlist check.
            checked_default = check_client_model_metadata(
                request,
                model_metadata_by_tag.default,
                surface="dws",
                user=StarletteUser(user) if user else None,
                log_context={"method": handler_call_details.method},
            )
            # None leaves the request on the prompt's own default model, as without the header.
            if checked_default is not None:
                model_metadata_by_tag.default = checked_default
                model_metadata_by_tag.add_user(user)
                current_model_metadata_context.set(model_metadata_by_tag.default)
                current_model_metadata_with_size_context.set(model_metadata_by_tag)
                model_boundary_note_ctx.set(
                    _note(feature_setting, checked_default, metadata, request.pinned)
                )
        except ModelBoundaryRefusal as refusal:
            if handler := _refuse(refusal, handler_call_details):
                return handler
        except ModelSelectionError as error:
            return abort_handler(grpc.StatusCode.PERMISSION_DENIED, str(error))
        except ValueError as error:
            # A named model the catalog doesn't know can't be matched against the boundary's blocks, so it is refused
            # instead of the request quietly running on the prompt's default.
            if model_boundary_ctx.get() is not None and isinstance(requested, str):
                try:
                    check_model(None, requested, uncatalogued=True)
                except ModelBoundaryRefusal as refusal:
                    if handler := _refuse(refusal, handler_call_details):
                        return handler
            # Never log raw_metadata itself — it carries provider API keys.
            # header_present separates an absent header from a malformed one.
            log.warning(
                "Model metadata not applied",
                error=str(error),
                header_present=bool(raw_metadata),
            )

        return await continuation(handler_call_details)
