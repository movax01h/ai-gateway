# pylint: disable=direct-environment-variable-reference

import base64
import binascii
import contextvars
import json
import os
from typing import Callable, Dict, override

import grpc
import structlog
from gitlab_cloud_connector import (
    AuthProvider,
    CompositeProvider,
    GitLabOidcProvider,
    LocalAuthProvider,
    authenticate,
    cloud_connector_ready,
)
from gitlab_cloud_connector.auth import AUTH_HEADER, PREFIX_BEARER_HEADER

from ai_gateway.config import Config
from duo_workflow_service.gitlab.help_links import gitlab_instance_url
from duo_workflow_service.interceptors import GRPC_HEALTH_METHODS, abort_handler
from lib.context import cloud_connector_token_context_var
from lib.context.model import (
    model_boundary_ctx,
    paid_credit_models_allowed_ctx,
    stream_token_expires_at_ctx,
)
from lib.jwt import (
    GITLAB_ROOT_NAMESPACE_ID_CLAIM,
    MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR,
    MODEL_BOUNDARY_HEADER,
    lacks_saas_root_namespace_claim,
    organization_log_fields,
    paid_credit_models_allowed_from_claims_extra,
    resolve_model_boundary,
)

logger = structlog.get_logger(__name__)

current_user: contextvars.ContextVar = contextvars.ContextVar("current_user")


class AuthenticationError(Exception):
    pass


def oidc_gitlab_url() -> str:
    """Return the GitLab instance whose OIDC keys sign the instance tokens we accept."""
    return gitlab_instance_url()


def _token_expiry(token: str) -> int | None:
    """The `exp` claim of a token that has already been verified, or None when it can't be read."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (IndexError, ValueError, binascii.Error):
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    return exp if isinstance(exp, int) and not isinstance(exp, bool) else None


class AuthenticationInterceptor(grpc.aio.ServerInterceptor):
    _REFLECTION_METHODS = (
        "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
    )

    def __init__(self, config: Config, reflection_enabled: bool = False):
        self.oidc_auth_provider = self._init_oidc_auth_provider(
            config.custom_models.enabled
        )
        self._allow_unauthenticated_methods = GRPC_HEALTH_METHODS + (
            self._REFLECTION_METHODS if reflection_enabled else ()
        )

    @override
    async def intercept_service(
        self, continuation: Callable, handler_call_details: grpc.HandlerCallDetails
    ) -> grpc.RpcMethodHandler:
        model_boundary_ctx.set(None)
        stream_token_expires_at_ctx.set(None)

        # Health checks (and reflection when enabled) don't require authentication
        if handler_call_details.method in self._allow_unauthenticated_methods:
            cloud_connector_user, _ = authenticate({}, None, bypass_auth=True)
            current_user.set(cloud_connector_user)
            return await continuation(handler_call_details)

        if os.environ.get("DUO_WORKFLOW_AUTH__ENABLED", "true").lower() == "false":
            logger.warn("[WARN] Auth is disabled, all users allowed")
            cloud_connector_user, _cloud_connector_error = authenticate(
                {}, None, bypass_auth=True
            )
            current_user.set(cloud_connector_user)

            return await continuation(handler_call_details)

        metadata = dict(handler_call_details.invocation_metadata)

        cloud_connector_user, cloud_connector_error = authenticate(
            metadata, self.oidc_auth_provider
        )

        cloud_connector_token_context_var.set(
            self._extract_cloud_connector_token(metadata)
        )

        if cloud_connector_error:
            return abort_handler(
                grpc.StatusCode.UNAUTHENTICATED, cloud_connector_error.error_message
            )

        # This check runs only for authenticated users; the error check above
        # ensures cloud_connector_user is valid before we inspect its claims.
        if lacks_saas_root_namespace_claim(cloud_connector_user.claims):
            claims = cloud_connector_user.claims
            logger.warning(
                "gitlab_root_namespace_id claim unusable for SaaS request",
                global_user_id=cloud_connector_user.global_user_id,
                claim_value=(
                    claims.extra.get(GITLAB_ROOT_NAMESPACE_ID_CLAIM)
                    if claims and claims.extra
                    else None
                ),
            )
            return abort_handler(
                grpc.StatusCode.UNAUTHENTICATED,
                MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR,
            )

        claims = cloud_connector_user.claims
        paid_credit_models_allowed_ctx.set(
            paid_credit_models_allowed_from_claims_extra(
                claims.extra if claims else None
            )
        )
        # Bound after verification, from the signed token only, so RequestMetadataLogInterceptor's header-derived
        # fields can't be confused with it. Nothing is logged when the claim is unknown.
        organization_fields = organization_log_fields(claims)
        if organization_fields:
            structlog.contextvars.bind_contextvars(**organization_fields)

        # Resolved once, so that every model this call runs is checked against it. Beside a CustomersDot token the
        # boundary is the x-gitlab-model-boundary header, which only Rails writes: Workhorse opens the stream with the
        # headers Rails returns, and a client writes only message bodies. For any other issuer the claim decides.
        model_boundary_ctx.set(
            resolve_model_boundary(
                cloud_connector_user.claims,
                metadata.get(MODEL_BOUNDARY_HEADER),
                oidc_gitlab_url(),
            )
        )

        # The boundary above is read from this token once, for the whole stream, so a governed stream must end when
        # the token does (ExecuteWorkflow). The token is already verified, so its exp can be read without the key.
        # An exp that can't be read counts as already passed: the boundary fails closed.
        if model_boundary_ctx.get() is not None:
            stream_token_expires_at_ctx.set(
                _token_expiry(cloud_connector_token_context_var.get()) or 0
            )

        current_user.set(cloud_connector_user)
        return await continuation(handler_call_details)

    def _init_oidc_auth_provider(self, custom_models_enabled: bool) -> AuthProvider:
        gitlab_url: str = oidc_gitlab_url()
        customer_portal_url: str = os.environ.get(
            "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL",
            "https://customers.gitlab.com",
        )
        signing_key: str = os.environ.get(
            "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY", ""
        )
        validation_key: str = os.environ.get(
            "DUO_WORKFLOW_SELF_SIGNED_JWT__VALIDATION_KEY", ""
        )

        oidc_providers = {"Gitlab": gitlab_url}
        if not custom_models_enabled or os.environ.get(
            "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL"
        ):
            oidc_providers["CustomersDot"] = customer_portal_url

        try:
            provider = CompositeProvider(
                [
                    LocalAuthProvider(structlog, signing_key, validation_key),
                    GitLabOidcProvider(structlog, oidc_providers=oidc_providers),
                ],
                structlog,
            )

            if os.environ.get("DUO_WORKFLOW_AUTH__ENABLED", "true").lower() == "false":
                logger.warn("Auth is disabled, will not prefetch keys")
                return provider

            if not cloud_connector_ready(provider):
                error_msg = "Could not prefetch keys"
                logger.fatal(error_msg)
                raise AuthenticationError(error_msg)
        except Exception as e:
            error_msg = f"Failed to initialize OIDC auth provider: {e}"
            logger.fatal(error_msg)
            raise AuthenticationError(error_msg) from e

        return provider

    def _extract_cloud_connector_token(self, headers: Dict[str, str]) -> str:
        auth_header = headers.get(AUTH_HEADER.lower())
        if not auth_header:
            return ""

        bearer, _, token = auth_header.partition(" ")
        if bearer.lower() != PREFIX_BEARER_HEADER:
            return ""

        return token
