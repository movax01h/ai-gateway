# pylint: disable=direct-environment-variable-reference

import os
from datetime import datetime, timezone
from typing import List, Optional, override

import grpc

from duo_workflow_service.interceptors import (
    X_GITLAB_CLIENT_NAME_HEADER,
    X_GITLAB_CLIENT_TYPE_HEADER,
    X_GITLAB_CLIENT_VERSION_HEADER,
    X_GITLAB_DEPLOYMENT_TYPE,
    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS,
    X_GITLAB_FEATURE_ENABLEMENT_TYPE,
    X_GITLAB_GLOBAL_USER_ID_HEADER,
    X_GITLAB_HOST_NAME,
    X_GITLAB_INSTANCE_ID_HEADER,
    X_GITLAB_IS_A_GITLAB_MEMBER,
    X_GITLAB_IS_GITLAB_MEMBER,
    X_GITLAB_NAMESPACE_ID,
    X_GITLAB_ORGANIZATION_ID,
    X_GITLAB_PROJECT_ID,
    X_GITLAB_REALM_HEADER,
    X_GITLAB_ROOT_NAMESPACE_ID,
    X_GITLAB_SUBJECT_TYPE,
    X_GITLAB_TRACKING_CONTEXT_HEADER,
    X_GITLAB_USER_ID_HEADER,
)
from duo_workflow_service.interceptors.authentication_interceptor import (
    current_user,
    oidc_gitlab_url,
)
from duo_workflow_service.interceptors.correlation_id_interceptor import correlation_id
from lib.context import gitlab_version, language_server_version
from lib.flow_enablement import is_gitlab_com_caller
from lib.internal_events import (
    RESERVED_AI_CONTEXT_EXTRA_KEYS,
    EventContext,
    current_event_context,
    parse_tracking_context,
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


def convert_feature_enabled_string_to_list(
    enabled_features: Optional[str] = None,
) -> Optional[List[int]]:
    if not enabled_features or enabled_features == "undefined":
        return None

    feature_list = [int(feature.strip()) for feature in enabled_features.split(",")]
    return list(dict.fromkeys(feature_list))


class InternalEventsInterceptor(grpc.aio.ServerInterceptor):
    @override
    async def intercept_service(
        self, continuation, handler_call_details: grpc.HandlerCallDetails
    ) -> None:
        metadata = dict(handler_call_details.invocation_metadata)

        # LSP and Gitlab monolith are sending different headers https://gitlab.com/gitlab-org/gitlab/-/issues/580618
        is_gitlab_member = metadata.get(X_GITLAB_IS_A_GITLAB_MEMBER, None)
        is_gitlab_member = is_gitlab_member or metadata.get(
            X_GITLAB_IS_GITLAB_MEMBER, None
        )
        is_gitlab_member = (
            is_gitlab_member.lower() == "true" if is_gitlab_member else None
        )

        feature_enabled_by_namespace_ids = metadata.get(
            X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS, None
        )
        feature_enabled_by_namespace_ids = (
            str(feature_enabled_by_namespace_ids)
            if feature_enabled_by_namespace_ids
            else None
        )

        project_id = metadata.get(X_GITLAB_PROJECT_ID)
        project_id = int(project_id) if project_id else None

        namespace_id = metadata.get(X_GITLAB_NAMESPACE_ID)
        namespace_id = int(namespace_id) if namespace_id else None

        organization_id = metadata.get(X_GITLAB_ORGANIZATION_ID)
        organization_id = int(organization_id) if organization_id else None

        # Get language server version from context
        lsp_version = language_server_version.get()
        extra = {}
        if lsp_version and hasattr(lsp_version, "version"):
            extra["lsp_version"] = str(lsp_version.version)

        # Forward the optional, client-supplied Duo CLI tracking context
        # (for example distribution / execution_environment) into extra so it is
        # attached to Snowflake events. Best-effort: absent/malformed values are
        # dropped by parse_tracking_context. Reserved keys are dropped here so a
        # client cannot spoof the server-resolved ai_context identity fields
        # (workflow_id/workflow_type/agent_name/flow_name/item_version/
        # item_schema_version) via this header.
        tracking_context = parse_tracking_context(
            metadata.get(X_GITLAB_TRACKING_CONTEXT_HEADER)
        )
        if tracking_context:
            tracking_context = {
                key: value
                for key, value in tracking_context.items()
                if key not in RESERVED_AI_CONTEXT_EXTRA_KEYS
            }
            extra = {**tracking_context, **extra}

        # Get GitLab instance version from context
        instance_version_value = gitlab_version.get()

        unique_instance_id = None
        root_namespace_id = None
        claims_extra = None
        user_id = None
        global_user_id = None
        user_type = None
        billing_subject_id = None
        billing_subject_global_user_id = None

        user = current_user.get()
        if hasattr(user, "claims") and user.claims:
            unique_instance_id = getattr(user.claims, "gitlab_instance_uid", None)
            root_namespace_id = root_namespace_id_from_claims_extra(user.claims.extra)
            claims_extra = user.claims.extra
            user_id = user_id_from_claims_extra(user.claims.extra)
            global_user_id = global_user_id_from_claims_extra(user.claims.extra)
            user_type = subject_type_from_claims_extra(user.claims.extra)
            if is_gitlab_com_caller(user.claims, oidc_gitlab_url()):
                billing_subject_id = billing_subject_id_from_claims_extra(
                    user.claims.extra
                )
                billing_subject_global_user_id = (
                    billing_subject_global_user_id_from_claims_extra(user.claims.extra)
                )

        feature_enablement_type = resolve_feature_enablement_type(
            claims_extra, metadata.get(X_GITLAB_FEATURE_ENABLEMENT_TYPE)
        )

        if root_namespace_id is None:
            root_namespace_id = root_namespace_id_from_header(
                metadata.get(X_GITLAB_ROOT_NAMESPACE_ID)
            )

        if user_id is None:
            user_id = user_id_from_header(metadata.get(X_GITLAB_USER_ID_HEADER))

        if global_user_id is None:
            # `CloudConnectorUser.global_user_id` is a raw copy of this metadata, not
            # a verified value, so read the metadata directly to filter sentinels.
            global_user_id = global_user_id_from_header(
                metadata.get(X_GITLAB_GLOBAL_USER_ID_HEADER)
            )

        if user_type is None:
            user_type = subject_type_from_header(metadata.get(X_GITLAB_SUBJECT_TYPE))

        context = EventContext(
            realm=metadata.get(X_GITLAB_REALM_HEADER),
            environment=os.environ.get(
                "DUO_WORKFLOW_SERVICE_ENVIRONMENT", "development"
            ),
            source="duo-workflow-service-python",
            instance_id=metadata.get(X_GITLAB_INSTANCE_ID_HEADER),
            unique_instance_id=unique_instance_id,
            host_name=metadata.get(X_GITLAB_HOST_NAME),
            instance_version=instance_version_value,
            global_user_id=global_user_id,
            user_id=user_id,
            user_type=user_type,
            billing_subject_id=billing_subject_id,
            billing_subject_global_user_id=billing_subject_global_user_id,
            context_generated_at=datetime.now(timezone.utc).isoformat(),
            correlation_id=correlation_id.get(),
            project_id=project_id,
            feature_enabled_by_namespace_ids=convert_feature_enabled_string_to_list(
                enabled_features=feature_enabled_by_namespace_ids
            ),
            feature_enablement_type=feature_enablement_type,
            namespace_id=namespace_id,
            ultimate_parent_namespace_id=root_namespace_id,
            is_gitlab_team_member=is_gitlab_member,
            deployment_type=metadata.get(X_GITLAB_DEPLOYMENT_TYPE),
            extra=extra,
            client_name=metadata.get(X_GITLAB_CLIENT_NAME_HEADER, None) or None,
            client_type=metadata.get(X_GITLAB_CLIENT_TYPE_HEADER, None) or None,
            client_version=metadata.get(X_GITLAB_CLIENT_VERSION_HEADER, None) or None,
            organization_id=organization_id,
        )

        validate_event_context(context, grpc_method=handler_call_details.method)

        current_event_context.set(context)

        return await continuation(handler_call_details)
