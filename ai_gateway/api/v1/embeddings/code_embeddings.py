from json import JSONDecodeError
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from gitlab_cloud_connector import GitLabFeatureCategory
from pydantic import TypeAdapter, ValidationError

from ai_gateway.api.feature_category import feature_category
from ai_gateway.api.v1.embeddings.typing import (
    EMBEDDING_MODEL_NAME,
    EmbeddingsRequest,
    EmbeddingsResponse,
)
from ai_gateway.async_dependency_resolver import get_prompt_registry
from ai_gateway.model_metadata import TypeModelMetadata, create_model_metadata
from ai_gateway.models.base import KindModelProvider
from ai_gateway.models.v2.embedding_litellm import (
    EmbeddingAuthenticationError,
    EmbeddingBadRequestError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
)
from ai_gateway.prompts.base import BasePromptRegistry
from ai_gateway.structured_logging import get_request_logger
from lib.context import current_model_metadata_context
from lib.context.auth import StarletteUser, get_current_user

__all__ = [
    "router",
]


log = structlog.stdlib.get_logger("embeddings")
request_log = get_request_logger("embeddings")

router = APIRouter()


CODE_EMBEDDINGS_PROMPT_ID = "embeddings_code"

CodeEmbeddingsOperation = Literal["index", "search"]

_PREDICTIONS_ADAPTER = TypeAdapter(list[EmbeddingsResponse.Prediction])

_EMBEDDING_ERROR_STATUS_CODES: dict[type[Exception], int] = {
    EmbeddingBadRequestError: status.HTTP_400_BAD_REQUEST,
    EmbeddingRateLimitError: status.HTTP_429_TOO_MANY_REQUESTS,
    EmbeddingAuthenticationError: status.HTTP_401_UNAUTHORIZED,
    EmbeddingTimeoutError: status.HTTP_504_GATEWAY_TIMEOUT,
}


@router.post("/code_embeddings", response_model=EmbeddingsResponse)
@router.post("/code_embeddings/index", response_model=EmbeddingsResponse)
@feature_category(GitLabFeatureCategory.SEMANTIC_CODE_SEARCH)
async def code_embeddings_index(
    payload: EmbeddingsRequest,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    prompt_registry: Annotated[BasePromptRegistry, Depends(get_prompt_registry)],
) -> EmbeddingsResponse:
    return await _generate_code_embeddings(
        payload=payload,
        current_user=current_user,
        prompt_registry=prompt_registry,
        embeddings_operation="index",
    )


@router.post("/code_embeddings/search", response_model=EmbeddingsResponse)
@feature_category(GitLabFeatureCategory.SEMANTIC_CODE_SEARCH)
async def code_embeddings_search(
    payload: EmbeddingsRequest,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    prompt_registry: Annotated[BasePromptRegistry, Depends(get_prompt_registry)],
) -> EmbeddingsResponse:
    return await _generate_code_embeddings(
        payload=payload,
        current_user=current_user,
        prompt_registry=prompt_registry,
        embeddings_operation="search",
    )


async def _generate_code_embeddings(
    payload: EmbeddingsRequest,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    embeddings_operation: CodeEmbeddingsOperation,
) -> EmbeddingsResponse:
    request_log.debug(
        "embeddings input:",
        provider=payload.model_metadata.provider,
        identifier=payload.model_metadata.identifier,
        dimensions=payload.dimensions,
        contents_count=len(payload.contents),
        embeddings_operation=embeddings_operation,
    )

    model_metadata = _validate_and_get_model_metadata(payload.model_metadata)
    # ModelConfigMiddleware checks the same model against the `embeddings_code` allowlist. In
    # `fallback` mode it serves the feature's default model instead of a model that is not allowed.
    model_metadata = current_model_metadata_context.get() or model_metadata

    try:
        prompt = prompt_registry.get_on_behalf(
            user=current_user,
            prompt_id=CODE_EMBEDDINGS_PROMPT_ID,
            model_metadata=model_metadata,
            internal_event_category=__name__,
            # An embeddings model may bill by characters, not per token,
            # so input_tokens alone cannot be used to cost embedding requests.
            internal_event_extra={
                "input_characters": _count_input_characters(payload.contents),
                "embeddings_operation": embeddings_operation,
            },
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e

    try:
        prompt_input: dict[str, Any] = {"contents": payload.contents}
        if payload.dimensions is not None:
            prompt_input["dimensions"] = payload.dimensions
        if payload.litellm_drop_params is not None:
            prompt_input["drop_params"] = payload.litellm_drop_params
        message = await prompt.ainvoke(input=prompt_input)
    except tuple(_EMBEDDING_ERROR_STATUS_CODES) as e:
        status_code = next(
            code
            for error_cls, code in _EMBEDDING_ERROR_STATUS_CODES.items()
            if isinstance(e, error_cls)
        )
        raise HTTPException(
            status_code=status_code,
            detail=str(e),
        ) from e

    try:
        predictions = _PREDICTIONS_ADAPTER.validate_python(message.content)
    except ValidationError as e:
        log.warning(
            "Invalid embedding predictions response",
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid response format from embedding model",
        ) from e

    return EmbeddingsResponse(
        model=EmbeddingsResponse.Model(
            engine=prompt.model_provider,
            name=prompt.reported_model_name,
            identifier=model_metadata.resolved_identifier,
        ),
        predictions=predictions,
    )


def _count_input_characters(contents: list[str]) -> int:
    return sum(len(part) for content in contents for part in content.split())


def _validate_and_get_model_metadata(
    payload_model_metadata: EmbeddingsRequest.ModelMetadata,
) -> TypeModelMetadata:
    _validate_allowed_providers(payload_model_metadata)
    _validate_litellm_provider_payload(payload_model_metadata)

    # We need to explicitly build the model_metadata to be passed to the Prompt Registry
    #   in order to return a 422 error response if the model_metadata params is invalid
    # Without this, the Prompt Registry will get the model_metadata from
    #   `current_model_metadata_context`, which is simply not set if params is invalid.
    # If model_metadata is not set when calling `get_on_behalf` AND not set in the context,
    #   Prompt Registry then falls back to the default model, which is something that should
    #   not be allowed for embeddings.
    try:
        metadata_dict = payload_model_metadata.model_dump()
        if payload_model_metadata.api_key is not None:
            metadata_dict["api_key"] = payload_model_metadata.api_key.get_secret_value()
        model_metadata = create_model_metadata(data=metadata_dict)

        if model_metadata is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No model metadata created",
            )

        return model_metadata
    except (ValueError, JSONDecodeError, UnicodeDecodeError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Error creating the model_metadata: {e!s}",
        ) from e


def _validate_allowed_providers(
    model_metadata: EmbeddingsRequest.ModelMetadata,
) -> None:
    allowed_providers = [KindModelProvider.GITLAB, KindModelProvider.LITELLM]
    if model_metadata.provider not in allowed_providers:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Allowed providers are: {'|'.join([p.value for p in allowed_providers])}.",
        )


def _validate_litellm_provider_payload(
    model_metadata: EmbeddingsRequest.ModelMetadata,
) -> None:
    if model_metadata.provider != KindModelProvider.LITELLM:
        return

    if not model_metadata.name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Model `name` must be set when using `litellm` provider.",
        )

    if model_metadata.name != EMBEDDING_MODEL_NAME:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Model `name` must be '{EMBEDDING_MODEL_NAME}' when using `litellm` provider.",
        )

    if not model_metadata.endpoint:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Model `endpoint` must be set when using `litellm` provider.",
        )
