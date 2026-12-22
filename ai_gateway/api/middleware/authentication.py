import logging
from typing import Optional, Tuple, override

import structlog
from fastapi import status
from fastapi.encoders import jsonable_encoder
from gitlab_cloud_connector import (
    AuthProvider,
    CloudConnectorAuthError,
    CloudConnectorUser,
)
from gitlab_cloud_connector import authenticate as cloud_connector_authenticate
from gitlab_cloud_connector.auth import AUTH_HEADER
from starlette.authentication import (
    AuthCredentials,
    AuthenticationError,
    HTTPConnection,
)
from starlette.datastructures import MutableHeaders
from starlette.middleware import Middleware
from starlette.middleware.authentication import (
    AuthenticationBackend,
    AuthenticationMiddleware,
)
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Scope, Send
from starlette_context import context as starlette_context

from ai_gateway.api.middleware.base import _PathResolver
from ai_gateway.api.timing import timing
from ai_gateway.config import get_config
from lib.context import StarletteUser, cloud_connector_token_context_var
from lib.context.model import (
    ModelBoundaryCheck,
    ServedModelRecord,
    model_boundary_check_ctx,
    model_boundary_ctx,
    model_boundary_reroute_ctx,
    paid_credit_models_allowed_ctx,
    served_model_record_ctx,
)
from lib.jwt import (
    MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR,
    lacks_saas_root_namespace_claim,
    organization_log_fields,
    paid_credit_models_allowed_from_claims_extra,
)
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_HEADER,
    SERVED_MODEL_HEADERS,
    applied_policy_versions,
    resolve_model_boundary,
    served_model_headers,
)

log = logging.getLogger("authentication")
# structlog, so the path is a field a log search can filter on, not message text.
served_log = structlog.stdlib.get_logger("authentication")


class _ConfirmingAuthenticationMiddleware(AuthenticationMiddleware):
    """Authentication, then the model boundary acknowledgement on the HTTP response to every request a boundary check
    ran on, refusals included.

    The sender (Rails, or Workhorse for code suggestions) refuses a successful response that doesn't confirm the policy
    versions it expected. A request with no readable boundary gets no confirmation, and nothing produced inside the
    app, such as a proxied provider's headers, can supply one. Neither does a request no check ran on: a route that runs
    no model, such as docs search, or one that runs a model without checking it.

    An answer the boundary allowed (status below 400) also says what ran (``x-gitlab-model``,
    ``x-gitlab-model-provider`` and ``x-gitlab-policy-version``), from the record the place that chose the model filled
    in. The same rules apply: no boundary, no headers, and no copy from inside the app at any status.

    The headers go out when the response starts, so they name the model chosen by then. On a streamed answer a model
    chosen later, such as a rate-limit fallback, isn't reflected, and a stream that breaks after the start still names
    the model.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return

        record = ServedModelRecord()
        served_model_record_ctx.set(record)
        model_boundary_reroute_ctx.set(None)

        async def send_with_confirmation(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                del headers[MODEL_BOUNDARY_APPLIED_HEADER]
                for name in SERVED_MODEL_HEADERS:
                    del headers[name]
                boundary = model_boundary_ctx.get()
                check = model_boundary_check_ctx.get()
                confirmation = (
                    applied_policy_versions(boundary) if check and check.ran else None
                )
                if confirmation is not None:
                    headers.append(MODEL_BOUNDARY_APPLIED_HEADER, confirmation)
                    if record.served is None and message.get("status", 500) < 400:
                        served_log.info(
                            "No record of the model that ran, so the response doesn't say",
                            path=scope.get("path"),
                        )
                # Only an answer says what ran: an error response, such as a provider's 429, names no model.
                if message.get("status", 500) < 400:
                    for name, value in served_model_headers(boundary, record.served):
                        headers.append(name, value)
            await send(message)

        await super().__call__(scope, receive, send_with_confirmation)


class MiddlewareAuthentication(Middleware):
    class AuthBackend(AuthenticationBackend):
        def __init__(
            self,
            oidc_auth_provider: AuthProvider,
            bypass_auth: bool,
            bypass_auth_with_header: bool,
            path_resolver: _PathResolver,
        ):
            self.oidc_auth_provider = oidc_auth_provider
            self.bypass_auth = bypass_auth
            self.bypass_auth_with_header = bypass_auth_with_header
            self.path_resolver = path_resolver

        @override
        async def authenticate(
            self, conn: HTTPConnection
        ) -> Optional[Tuple[AuthCredentials, StarletteUser]]:
            """
            Ref: https://www.starlette.io/authentication/
            """

            model_boundary_ctx.set(None)
            model_boundary_check_ctx.set(ModelBoundaryCheck())

            if self.path_resolver.skip_path(conn.scope["path"]):
                return None

            if self.bypass_auth:
                log.critical("Auth is disabled, all users allowed")
                (
                    cloud_connector_user,
                    _cloud_connector_error,
                ) = cloud_connector_authenticate(
                    dict(conn.headers), None, bypass_auth=True
                )

                return AuthCredentials(), StarletteUser(cloud_connector_user)

            if (
                self.bypass_auth_with_header  # Should only be set and used for test & dev
                and conn.headers.get("Bypass-Auth") == "true"
            ):
                log.critical(
                    "Auth is disabled, all requests with `Bypass-Auth` header set allowed"
                )
                (
                    cloud_connector_user,
                    _cloud_connector_error,
                ) = cloud_connector_authenticate(
                    dict(conn.headers), None, bypass_auth=True
                )

                return AuthCredentials(), StarletteUser(cloud_connector_user)

            cloud_connector_user, cloud_connector_error = self.cloud_connector_auth(
                conn.headers
            )

            if hasattr(cloud_connector_user.claims, "issuer"):
                starlette_context["token_issuer"] = cloud_connector_user.claims.issuer

            # We will send this with an HTTP header field going forward since we are
            # retiring direct access to the gateway from clients, which was the main
            # reason this value was carried in the access token.
            if (
                hasattr(cloud_connector_user.claims, "gitlab_realm")
                and cloud_connector_user.claims.gitlab_realm
            ):
                starlette_context["gitlab_realm"] = (
                    cloud_connector_user.claims.gitlab_realm
                )

            if cloud_connector_error:
                raise AuthenticationError(cloud_connector_error.error_message)

            if lacks_saas_root_namespace_claim(cloud_connector_user.claims):
                raise AuthenticationError(MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR)

            auth_header = conn.headers.get(AUTH_HEADER)

            # The auth header is already validated as part of the above `cloud_connector_auth` call. It is
            # guaranteed that the value is present. This assert is a safeguard against changes in the
            # external`cloud_connector_auth` call and appeases type checker.
            assert auth_header
            _, _, cloud_connector_token = auth_header.partition(" ")

            # Set cloud connector token context var so that we don't have to propagate it everywhere nor rely
            # on StarletteUser and instead can make use of vanilla CloudConnectorUser
            cloud_connector_token_context_var.set(cloud_connector_token)
            paid_credit_models_allowed_ctx.set(
                paid_credit_models_allowed_from_claims_extra(
                    cloud_connector_user.claims.extra
                    if cloud_connector_user.claims
                    else None
                )
            )

            # Logged from the verified token only, under names that differ from the header-derived
            # gitlab_instance_id and gitlab_organization_id fields. Nothing is logged when the claim is unknown.
            organization_fields = organization_log_fields(cloud_connector_user.claims)
            if organization_fields:
                for key, value in organization_fields.items():
                    starlette_context[key] = value
                structlog.contextvars.bind_contextvars(**organization_fields)

            # Resolved once, from the verified token, so that every model this request runs is checked against it.
            model_boundary_ctx.set(
                resolve_model_boundary(
                    cloud_connector_user.claims,
                    conn.headers.get(MODEL_BOUNDARY_HEADER),
                    get_config().gitlab_url,
                )
            )

            return AuthCredentials(cloud_connector_user.claims.scopes), StarletteUser(
                cloud_connector_user,
                cloud_connector_token,
            )

        @timing("auth_duration_s")
        def cloud_connector_auth(
            self, headers
        ) -> Tuple[CloudConnectorUser, Optional[CloudConnectorAuthError]]:
            return cloud_connector_authenticate(dict(headers), self.oidc_auth_provider)

    @staticmethod
    def on_auth_error(_: HTTPConnection, e: AuthenticationError) -> JSONResponse:
        content = jsonable_encoder({"error": str(e)})
        starlette_context["auth_error_details"] = str(e)
        starlette_context["http_exception_details"] = str(e)
        return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content=content)

    def __init__(
        self,
        oidc_auth_provider: AuthProvider,
        bypass_auth: bool = False,
        bypass_auth_with_header: bool = False,
        skip_endpoints: Optional[list] = None,
    ):
        path_resolver = _PathResolver.from_optional_list(skip_endpoints)

        super().__init__(
            _ConfirmingAuthenticationMiddleware,
            backend=MiddlewareAuthentication.AuthBackend(
                oidc_auth_provider,
                bypass_auth,
                bypass_auth_with_header,
                path_resolver,
            ),
            on_error=MiddlewareAuthentication.on_auth_error,
        )
