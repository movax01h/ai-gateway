from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    GitLabFeatureCategory,
    GitLabUnitPrimitive,
    TokenAuthority,
    UserClaims,
)
from starlette_context import context as starlette_context

from ai_gateway.api.feature_category import feature_category
from ai_gateway.api.middleware.route import has_sufficient_usage_quota
from ai_gateway.api.v1.code.typing import Token
from ai_gateway.async_dependency_resolver import (
    get_internal_event_client,
    get_token_authority,
)
from ai_gateway.config import get_config
from ai_gateway.model_selection.boundary import RULE_MALFORMED
from ai_gateway.tracking.errors import log_exception
from lib.context import StarletteUser, get_current_user
from lib.events import FeatureQualifiedNameStatic
from lib.internal_events import InternalEventsClient
from lib.jwt import (
    GITLAB_GLOBAL_USER_ID_CLAIM,
    GITLAB_ORGANIZATION_UUID_CLAIM,
    GITLAB_SUBJECT_TYPE_CLAIM,
    GITLAB_USER_ID_CLAIM,
    MODEL_BOUNDARY_CLAIM,
    boundary_in_header,
    global_user_id_from_claims_extra,
    instance_uid_claim,
    model_boundary_claim_from_header,
    organization_uuid,
    root_namespace_id_from_claims_extra,
    subject_type_from_claims_extra,
    user_id_from_claims_extra,
    user_without_gated_claims,
)
from lib.usage_quota import UsageQuotaEvent

__all__ = [
    "router",
]


router = APIRouter()

_RESERVED_CLAIMS = frozenset({"iss", "sub", "aud", "exp", "nbf", "iat", "jti"})


@router.post(
    "/user_access_token",
    response_model=Token,
    status_code=status.HTTP_200_OK,
)
@feature_category(GitLabFeatureCategory.CODE_SUGGESTIONS)
@has_sufficient_usage_quota(
    feature_qualified_name=FeatureQualifiedNameStatic.CODE_SUGGESTIONS,
    event=UsageQuotaEvent.CODE_SUGGESTIONS_CODE_COMPLETIONS,
)
async def user_access_token(
    request: Request,  # pylint: disable=unused-argument
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    token_authority: Annotated[TokenAuthority, Depends(get_token_authority)],
    internal_event_client: Annotated[
        InternalEventsClient, Depends(get_internal_event_client)
    ],
    x_gitlab_project_id: Annotated[
        Optional[str], Header()
    ] = None,  # This is the value of X_GITLAB_PROJECT_ID_HEADER
    x_gitlab_namespace_id: Annotated[
        Optional[str], Header()
    ] = None,  # This is the value of X_GITLAB_NAMESPACE_ID_HEADER
    x_gitlab_model_boundary: Annotated[
        Optional[str], Header()
    ] = None,  # This is the value of MODEL_BOUNDARY_HEADER
) -> Token:
    unit_primitives = [
        GitLabUnitPrimitive.COMPLETE_CODE,
        GitLabUnitPrimitive.AI_GATEWAY_MODEL_PROVIDER_PROXY,
    ]
    scopes = [
        unit_primitive
        for unit_primitive in unit_primitives
        if current_user.can(
            unit_primitive, disallowed_issuers=[CloudConnectorConfig().service_name]
        )
    ]

    if not scopes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to create user access token",
        )

    internal_event_client.track_event(
        f"request_{GitLabUnitPrimitive.COMPLETE_CODE}",
        category=__name__,
    )

    user_claims = current_user.claims or UserClaims()

    extra_claims = {
        name: value
        for name, value in (user_claims.extra or {}).items()
        if name not in _RESERVED_CLAIMS and name != GITLAB_ORGANIZATION_UUID_CLAIM
    }
    # We can only trust the provided headers when the auth token is from SaaS
    # Otherwise, a user can perform a direct call to AIGW and specify arbitrary values
    if user_claims.gitlab_realm == "saas":
        extra_claims.update(
            {
                "gitlab_project_id": x_gitlab_project_id,
                "gitlab_namespace_id": x_gitlab_namespace_id,
                "gitlab_root_namespace_id": root_namespace_id_from_claims_extra(
                    extra_claims
                ),
                GITLAB_USER_ID_CLAIM: user_id_from_claims_extra(extra_claims),
                GITLAB_GLOBAL_USER_ID_CLAIM: global_user_id_from_claims_extra(
                    extra_claims
                ),
                GITLAB_SUBJECT_TYPE_CLAIM: subject_type_from_claims_extra(extra_claims),
            }
        )
        if (uuid := organization_uuid(user_claims)) is not None:
            extra_claims[GITLAB_ORGANIZATION_UUID_CLAIM] = uuid

    elif user_claims.gitlab_realm == "self-managed":
        extra_claims.update(instance_uid_claim(user_claims))

    # A CustomersDot token can't carry the model boundary, so Rails sends it in a header beside it. Sign it in, so
    # that the client's token carries it. A header that can't be read stops the mint: a token without it would
    # run with no boundary at all.
    if boundary_in_header(user_claims, get_config().gitlab_url):
        extra_claims.pop(MODEL_BOUNDARY_CLAIM, None)
        if x_gitlab_model_boundary is not None:
            boundary = model_boundary_claim_from_header(x_gitlab_model_boundary)
            if boundary is None:
                starlette_context.update(
                    {
                        "model_boundary_outcome": "refused",
                        "model_boundary_rule": RULE_MALFORMED,
                    }
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="The model boundary for this request can't be read, so no token was created",
                )
            extra_claims[MODEL_BOUNDARY_CLAIM] = boundary

    try:
        token, expires_at = token_authority.encode(
            current_user.global_user_id,
            user_claims.gitlab_realm,
            user_without_gated_claims(current_user.cloud_connector_user),
            user_claims.gitlab_instance_id,
            scopes=scopes,
            extra_claims=extra_claims,
        )
    except Exception as e:
        log_exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate JWT",
        ) from e

    return Token(token=token, expires_at=expires_at)
