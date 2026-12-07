from datetime import datetime

from asgi_correlation_id.context import correlation_id
from fastapi import status
from starlette.datastructures import CommaSeparatedStrings
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette_context import context as starlette_context

from ai_gateway.api.feature_category import X_GITLAB_UNIT_PRIMITIVE
from ai_gateway.api.middleware.base import _PathResolver
from ai_gateway.api.middleware.headers import (
    X_GITLAB_CLIENT_NAME,
    X_GITLAB_CLIENT_TYPE,
    X_GITLAB_CLIENT_VERSION,
    X_GITLAB_DEPLOYMENT_TYPE,
    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER,
    X_GITLAB_FEATURE_ENABLEMENT_TYPE_HEADER,
    X_GITLAB_GLOBAL_USER_ID_HEADER,
    X_GITLAB_HOST_NAME_HEADER,
    X_GITLAB_INSTANCE_ID_HEADER,
    X_GITLAB_INTERFACE,
    X_GITLAB_NAMESPACE_ID,
    X_GITLAB_ORGANIZATION_ID,
    X_GITLAB_PROJECT_ID,
    X_GITLAB_REALM_HEADER,
    X_GITLAB_ROOT_NAMESPACE_ID,
    X_GITLAB_SAAS_DUO_PRO_NAMESPACE_IDS_HEADER,
    X_GITLAB_SUBJECT_TYPE,
    X_GITLAB_TEAM_MEMBER_HEADER,
    X_GITLAB_TRACKING_CONTEXT,
    X_GITLAB_USER_ID_HEADER,
    X_GITLAB_VERSION_HEADER,
)
from ai_gateway.api.middleware_utils import get_valid_namespace_ids
from ai_gateway.config import get_config
from lib.billing_events.validation import (
    billable_feature_for_unit_primitive,
    is_billing_validation_enforced,
    validate_billing_event_context,
)
from lib.internal_events import (
    RESERVED_AI_CONTEXT_EXTRA_KEYS,
    EventContext,
    current_event_context,
    parse_tracking_context,
    tracked_internal_events,
    validate_event_context,
)
from lib.jwt import (
    billing_subject_global_user_id_from_claims_extra,
    billing_subject_id_from_claims_extra,
    global_user_id_from_claims_extra,
    global_user_id_from_header,
    resolve_feature_enablement_type,
    root_namespace_id_from_claims_extra,
    root_namespace_id_from_header,
    subject_type_from_claims_extra,
    subject_type_from_header,
    user_id_from_claims_extra,
    user_id_from_header,
)


class InternalEventMiddleware:
    def __init__(self, app, skip_endpoints, environment):
        self.app = app
        self.environment = environment
        self.path_resolver = _PathResolver.from_optional_list(skip_endpoints)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)

        if self.path_resolver.skip_path(scope["path"]):
            await self.app(scope, receive, send)
            return

        # Get validated namespace IDs that enable feature access for the user
        # This is relevant for requests from gitlab.com, not for self-managed/dedicated instances
        feature_enabled_by_namespace_ids = self._extract_namespace_ids(request)
        unique_instance_id = None

        user = request.user
        claims = getattr(user, "claims", None)
        unique_instance_id = claims.gitlab_instance_uid if claims else None

        # Prefer the JWT-verified gitlab_realm claim over the request header.
        # The header is client-controlled; the claim is verified by MiddlewareAuthentication.
        # claims is None only on bypass_auth paths — header is acceptable there by design.
        if claims is not None:
            realm = claims.gitlab_realm
        else:
            realm = request.headers.get(X_GITLAB_REALM_HEADER)

        feature_enablement_type = resolve_feature_enablement_type(
            claims.extra if claims else None,
            request.headers.get(X_GITLAB_FEATURE_ENABLEMENT_TYPE_HEADER),
        )

        project_id_str = request.headers.get(X_GITLAB_PROJECT_ID)
        project_id = (
            int(project_id_str) if project_id_str and project_id_str != "null" else None
        )

        namespace_id_str = request.headers.get(
            X_GITLAB_NAMESPACE_ID,
        )
        namespace_id = (
            int(namespace_id_str)
            if namespace_id_str and namespace_id_str != "null"
            else None
        )

        root_namespace_id = None
        user_id = None
        global_user_id = None
        user_type = None
        billing_subject_id = None
        billing_subject_global_user_id = None
        if claims and claims.gitlab_realm == "saas":
            root_namespace_id = root_namespace_id_from_claims_extra(claims.extra)
            user_id = user_id_from_claims_extra(claims.extra)
            global_user_id = global_user_id_from_claims_extra(claims.extra)
            user_type = subject_type_from_claims_extra(claims.extra)
            billing_subject_id = billing_subject_id_from_claims_extra(claims.extra)
            billing_subject_global_user_id = (
                billing_subject_global_user_id_from_claims_extra(claims.extra)
            )

        if root_namespace_id is None:
            root_namespace_id = root_namespace_id_from_header(
                request.headers.get(X_GITLAB_ROOT_NAMESPACE_ID)
            )

        if user_id is None:
            user_id = user_id_from_header(request.headers.get(X_GITLAB_USER_ID_HEADER))

        if global_user_id is None:
            # `CloudConnectorUser.global_user_id` is a raw copy of this header, not
            # a verified value, so read the header directly to filter sentinels.
            global_user_id = global_user_id_from_header(
                request.headers.get(X_GITLAB_GLOBAL_USER_ID_HEADER)
            )

        if user_type is None:
            user_type = subject_type_from_header(
                request.headers.get(X_GITLAB_SUBJECT_TYPE)
            )

        organization_id_str = request.headers.get(X_GITLAB_ORGANIZATION_ID)
        organization_id = (
            int(organization_id_str)
            if organization_id_str and organization_id_str != "null"
            else None
        )

        # Forward the optional, client-supplied tracking context into extra so it
        # is attached to Snowflake events. Best-effort: absent/malformed values are
        # dropped by parse_tracking_context. Reserved keys are dropped here so a
        # client cannot spoof the server-resolved ai_context identity fields
        # (workflow_id/workflow_type/agent_name/flow_name/item_version/
        # item_schema_version) via this header.
        tracking_context = (
            parse_tracking_context(request.headers.get(X_GITLAB_TRACKING_CONTEXT)) or {}
        )
        tracking_context = {
            key: value
            for key, value in tracking_context.items()
            if key not in RESERVED_AI_CONTEXT_EXTRA_KEYS
        }

        # EventContext uses Pydantic which coerces int and string to boolean type
        # Reference: https://docs.pydantic.dev/latest/api/standard_library_types/#booleans
        context = EventContext(
            extra=tracking_context,
            environment=self.environment,
            source="ai-gateway-python",
            realm=realm,
            instance_id=request.headers.get(X_GITLAB_INSTANCE_ID_HEADER),
            unique_instance_id=unique_instance_id,
            host_name=request.headers.get(X_GITLAB_HOST_NAME_HEADER),
            instance_version=request.headers.get(X_GITLAB_VERSION_HEADER),
            global_user_id=global_user_id,
            user_id=user_id,
            user_type=user_type,
            billing_subject_id=billing_subject_id,
            billing_subject_global_user_id=billing_subject_global_user_id,
            is_gitlab_team_member=request.headers.get(X_GITLAB_TEAM_MEMBER_HEADER),  # type: ignore[arg-type]
            client_type=request.headers.get(X_GITLAB_CLIENT_TYPE),
            client_name=request.headers.get(X_GITLAB_CLIENT_NAME),
            client_version=request.headers.get(X_GITLAB_CLIENT_VERSION),
            interface=request.headers.get(X_GITLAB_INTERFACE),
            project_id=project_id,
            feature_enabled_by_namespace_ids=feature_enabled_by_namespace_ids,
            feature_enablement_type=feature_enablement_type,
            context_generated_at=datetime.now().isoformat(),
            correlation_id=correlation_id.get(),
            namespace_id=namespace_id,
            ultimate_parent_namespace_id=root_namespace_id,
            deployment_type=request.headers.get(X_GITLAB_DEPLOYMENT_TYPE),
            organization_id=organization_id,
        )
        validate_event_context(context, endpoint=scope["path"])

        current_event_context.set(context)
        tracked_internal_events.set(set())

        # Validate billing mandatory fields before the request is processed, so an
        # invalid request can be rejected before any 3rd party LLM call is made.
        # See https://gitlab.com/gitlab-org/gitlab/-/work_items/605103
        billing_config = get_config().billing_event
        unit_primitive = request.headers.get(X_GITLAB_UNIT_PRIMITIVE)
        feature = billable_feature_for_unit_primitive(user, unit_primitive)
        if billing_config.enabled and feature:
            enforce = is_billing_validation_enforced(
                billing_config.validation_mode_http, feature
            )
            missing_billing_fields = validate_billing_event_context(
                context,
                feature,
                enforce=enforce,
                endpoint=scope["path"],
                unit_primitive=unit_primitive,
            )
        else:
            enforce = False
            missing_billing_fields = []

        if missing_billing_fields and enforce:
            response = JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={
                    "detail": "Missing mandatory billing fields",
                    "missing_fields": missing_billing_fields,
                },
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)

        starlette_context["tracked_internal_events"] = list(
            tracked_internal_events.get()
        )

    def _extract_namespace_ids(self, request: Request) -> list[int] | None:
        """Extract and validate namespace IDs from request headers.

        Args:
            request: The HTTP request object

        Returns:
            A list of valid namespace IDs or None if an error occurred
        """
        # Try the primary header first
        raw_namespace_ids = list(
            CommaSeparatedStrings(
                request.headers.get(
                    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER, ""
                )
            )
        )

        # Fall back to legacy header if primary is empty
        # https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/561
        if not raw_namespace_ids:
            raw_namespace_ids = list(
                CommaSeparatedStrings(
                    request.headers.get(X_GITLAB_SAAS_DUO_PRO_NAMESPACE_IDS_HEADER, "")
                )
            )

        try:
            return get_valid_namespace_ids(raw_namespace_ids)
        except Exception:
            return None
