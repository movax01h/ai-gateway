from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from gitlab_cloud_connector import GitLabFeatureCategory, GitLabUnitPrimitive
from pydantic import BaseModel

from ai_gateway.api.feature_category import feature_category
from ai_gateway.api.middleware import X_GITLAB_VERSION_HEADER
from ai_gateway.config import get_config
from lib.context import StarletteUser, get_current_user, gitlab_version
from lib.flow_enablement import enabled_gated_flows

__all__ = ["router"]

router = APIRouter()


class EnabledFlowsResponse(BaseModel):
    enabled_flows: list[str]


@router.get("/enabled", response_model=EnabledFlowsResponse)
@feature_category(GitLabFeatureCategory.DUO_AGENT_PLATFORM)
async def enabled(
    request: Request,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
) -> EnabledFlowsResponse:
    """List the gated flows enabled for the caller's own instance; other flows are always enabled."""
    if not current_user.can(GitLabUnitPrimitive.DUO_AGENT_PLATFORM):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to list enabled flows",
        )

    # Only this endpoint reads the version header into the context; the open setting of is_flow_enabled needs it.
    gitlab_version.set(request.headers.get(X_GITLAB_VERSION_HEADER) or None)

    return EnabledFlowsResponse(
        enabled_flows=enabled_gated_flows(
            current_user, gitlab_issuer=get_config().gitlab_url
        )
    )
