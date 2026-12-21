from datetime import datetime
from http.client import responses
from typing import Annotated, Any, AsyncIterator, Callable, Optional, TypeVar

from dependency_injector.providers import Configuration
from fastapi import APIRouter, Depends, HTTPException, Request, status
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    GitLabFeatureCategory,
    WrongUnitPrimitives,
)
from langchain_core.messages import BaseMessage
from poetry.core.constraints.version.exceptions import ParseConstraintError
from pydantic import BaseModel, Field, RootModel, model_validator
from starlette.responses import StreamingResponse

from ai_gateway.api.client_disconnect import run_unless_disconnected
from ai_gateway.api.content_utils import content_to_text
from ai_gateway.api.feature_category import (
    feature_category,
    set_feature_category_for_unit_primitive,
)
from ai_gateway.async_dependency_resolver import get_config, get_prompt_registry
from ai_gateway.feature_allowlist import (
    check_client_model_metadata,
    check_prompt_served_over_http,
    note_prompt_feature,
    prompt_model_check_context,
)
from ai_gateway.model_selection import ModelBoundaryRefusal, ModelSelectionError
from ai_gateway.model_selection.boundary import keep_reroute
from ai_gateway.prompts import BasePromptRegistry, Prompt
from ai_gateway.prompts.registry import feature_setting_for_prompt_id
from lib.context import (
    StarletteUser,
    current_model_metadata_context,
    get_current_user,
)
from lib.version import MAX_VERSION_QUERY_LENGTH


class PromptInputs(RootModel):
    root: dict[str, Any]

    @model_validator(mode="before")
    @classmethod
    def add_current_date(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        if "current_date" in values:
            return values
        return {
            **values,
            "current_date": datetime.now().strftime("%B %d, %Y"),
        }


class PromptRequest(BaseModel):
    inputs: PromptInputs
    prompt_version: Optional[str] = Field(
        default=None, max_length=MAX_VERSION_QUERY_LENGTH
    )
    stream: Optional[bool] = False


router = APIRouter()


_T = TypeVar("_T", bound=str | BaseModel)


def _process_chunk(chunk: BaseMessage) -> str:
    return content_to_text(chunk.content)


@router.post(
    "/{prompt_id:path}",
    response_model=str,
    status_code=status.HTTP_200_OK,
)
@feature_category(GitLabFeatureCategory.AI_ABSTRACTION_LAYER)
async def invoke(
    request: Request,
    prompt_request: PromptRequest,
    prompt_id: str,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    prompt_registry: Annotated[BasePromptRegistry, Depends(get_prompt_registry)],
    config: Annotated[Configuration, Depends(get_config)],
) -> str | StreamingResponse:
    return await _invoke(
        request=request,
        config=config,
        prompt_request=prompt_request,
        prompt_id=prompt_id,
        current_user=current_user,
        prompt_registry=prompt_registry,
        process_chunk=_process_chunk,
        internal_event_category=__name__,
    )


def check_prompt_model_metadata(
    prompt_registry: BasePromptRegistry, prompt_id: str, prompt_version: Optional[str]
) -> None:
    """Check the client's model metadata against the models of the prompt version that runs.

    The allowlist is the ``models_from`` of the version, or the client's ``feature_setting`` for a version without
    ``models_from``. The function returns nothing. It sets the checked metadata in
    ``current_model_metadata_context``, where the registry reads it. ``None`` there leaves the request on the prompt's
    own default model. A request without model metadata is not checked.

    Args:
        prompt_registry: The registry that resolves the prompt version.
        prompt_id: Identifier of the prompt, from the route path.
        prompt_version: Version constraint of the request, or ``None`` for the default version.

    Raises:
        ModelSelectionError: In ``enforce`` mode, when the prompt version does not allow the client's model.
        ModelBoundaryRefusal: The model is a provider re-route that the prompt version's allowlist doesn't keep.
    """
    pending = prompt_model_check_context.get()
    if pending is None:
        return

    feature_setting = prompt_registry.models_from(
        prompt_id, prompt_version, pending.metadata
    )
    if feature_setting is None:
        note_prompt_feature(
            pending.request,
            pending.metadata,
            prompt_feature_setting=feature_setting_for_prompt_id(prompt_id),
            log_context=pending.log_context,
        )

    current_model_metadata_context.set(
        keep_reroute(check_client_model_metadata)(
            pending.request,
            pending.metadata,
            surface="http",
            feature_setting=feature_setting,
            user=pending.user,
            log_context=pending.log_context,
        )
    )


async def _invoke(
    request: Request,
    config: Configuration,
    prompt_request: PromptRequest,
    prompt_id: str,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    process_chunk: Callable[[BaseMessage], _T],
    internal_event_category: str,
) -> _T | StreamingResponse:
    try:
        check_prompt_model_metadata(
            prompt_registry, prompt_id, prompt_request.prompt_version
        )
        prompt = prompt_registry.get_on_behalf(
            current_user,
            prompt_id,
            prompt_request.prompt_version,
            internal_event_category=internal_event_category,
            disallowed_issuers=[CloudConnectorConfig().service_name],
            # A refused request is not recorded. The route records the request once it serves the version.
            track_event=False,
        )
        # Check after the registry resolves the version, so that a prompt or a version that does not resolve keeps its
        # own error.
        if (
            prompt_registry.models_from(
                prompt_id,
                prompt_request.prompt_version,
                current_model_metadata_context.get(),
            )
            is None
        ):
            check_prompt_served_over_http(
                prompt_id,
                prompt_request.prompt_version,
                log_context={"path": request.url.path},
            )
        prompt_registry.track_request(prompt.unit_primitive, internal_event_category)
    except ModelBoundaryRefusal:
        # The app's handler answers with the refusal body at the top level.
        raise
    except ModelSelectionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except ParseConstraintError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid version constraint",
        ) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prompt '{prompt_id}' not found",
        ) from e
    except WrongUnitPrimitives as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Unauthorized to access '{prompt_id}'",
        ) from e

    # We don't use `isinstance` because we don't want to match subclasses
    if type(prompt) is not Prompt:  # pylint: disable=unidiomatic-typecheck
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Prompt '{prompt_id}' is not supported",
        )

    # Attribute the request to the feature that owns the prompt. Requests that fail before this point keep the
    # endpoint's default category.
    set_feature_category_for_unit_primitive(prompt.unit_primitive)

    try:
        if prompt_request.stream:
            response: AsyncIterator[BaseMessage] = prompt.astream(
                prompt_request.inputs.root
            )

            async def _handle_stream() -> AsyncIterator[str]:
                async for chunk in response:
                    processed_chunk = process_chunk(chunk)
                    if isinstance(processed_chunk, BaseModel):
                        yield processed_chunk.model_dump_json(exclude_none=True) + "\n"
                    else:
                        yield processed_chunk

            return StreamingResponse(_handle_stream(), media_type="text/event-stream")

        # Under uvicorn (ASGI spec 2.3), Starlette already cancels streaming responses
        # when the client leaves.
        response_chunk: BaseMessage = await run_unless_disconnected(
            request,
            prompt.ainvoke(prompt_request.inputs.root),
            enabled=config.feature_flags.cancel_on_client_disconnect(),
        )
        return process_chunk(response_chunk)
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e
    except Exception as e:
        status_code = getattr(e, "status_code", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            reason = responses.get(status_code, "Unknown Status")
            err_status = f"{status_code}: {reason}"
            raise HTTPException(
                status_code=status.HTTP_421_MISDIRECTED_REQUEST,
                # Misdirected Request https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/421
                # To signal to the client the model has produced an error
                # and not the AI Gateway
                detail=err_status,
            ) from e
        raise
