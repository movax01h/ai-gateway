from dataclasses import dataclass
from time import time
from typing import Annotated, Any, AsyncIterator, Optional, Tuple

from dependency_injector.providers import Configuration, Factory
from fastapi import APIRouter, Depends, HTTPException, Request, status
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    GitLabFeatureCategory,
    GitLabUnitPrimitive,
    WrongUnitPrimitives,
)

from ai_gateway.api.client_disconnect import run_unless_disconnected
from ai_gateway.api.error_utils import capture_validation_errors
from ai_gateway.api.feature_category import feature_category
from ai_gateway.api.middleware.route import (
    has_sufficient_usage_quota,
    record_requested_model,
)
from ai_gateway.api.snowplow_context import get_snowplow_code_suggestion_context
from ai_gateway.api.v2.code.model_provider_handlers import (
    AnthropicHandler,
    FireworksHandler,
    LiteLlmHandler,
    VertexHandler,
)
from ai_gateway.api.v2.code.typing import (
    CompletionsRequestWithVersion,
    GenerationsRequestWithVersion,
    StreamSuggestionsResponse,
    SuggestionsRequest,
    SuggestionsResponse,
)
from ai_gateway.async_dependency_resolver import (
    get_code_suggestions_completions_agent_factory_provider,
    get_code_suggestions_completions_amazon_q_factory_provider,
    get_code_suggestions_generations_agent_factory_provider,
    get_code_suggestions_generations_anthropic_chat_factory_provider,
    get_code_suggestions_generations_litellm_factory_provider,
    get_config,
    get_container_application,
    get_internal_event_client,
    get_snowplow_instrumentator,
)
from ai_gateway.code_suggestions import (
    CodeCompletions,
    CodeGenerations,
    CodeSuggestionsChunk,
)
from ai_gateway.code_suggestions.base import CodeSuggestionsOutput
from ai_gateway.code_suggestions.fallback import build_rate_limit_fallback
from ai_gateway.code_suggestions.processing.ops import lang_from_filename
from ai_gateway.code_suggestions.processing.post.completions import (
    PostProcessor,
    PostProcessorOperation,
    create_custom_model_post_processor,
)
from ai_gateway.code_suggestions.retired_models import remap_retired_identifier
from ai_gateway.model_metadata import (
    IamRoleNotAllowedError,
    TypeModelMetadata,
    create_model_metadata,
)
from ai_gateway.model_selection import LLMDefinition
from ai_gateway.model_selection.boundary import (
    SELF_HOSTED_PROVIDER,
    check_model,
    check_self_hosted_model,
    record_uncatalogued_model,
    serves_custom_models,
)
from ai_gateway.models import KindLiteLlmModel, KindModelProvider
from ai_gateway.models.base import TokensConsumptionMetadata
from ai_gateway.prompts import BasePromptRegistry
from ai_gateway.structured_logging import get_request_logger
from ai_gateway.tracking import SnowplowEvent
from ai_gateway.tracking.errors import log_exception
from ai_gateway.tracking.instrumentator import SnowplowInstrumentator
from lib.context import StarletteUser, get_current_user
from lib.events import FeatureQualifiedNameStatic
from lib.feature_flags.context import current_feature_flag_context
from lib.internal_events import InternalEventsClient
from lib.prompts.caching import X_GITLAB_MODEL_PROMPT_CACHE_ENABLED
from lib.usage_quota import UsageQuotaEvent

__all__ = [
    "router",
]


@dataclass
class CompletionConfig:
    """Configuration for code completion providers."""

    handler_class: Optional[type] = None
    requires_prompt_registry: bool = False
    extra_kwargs: Optional[dict[str, Any]] = None
    unit_primitive: Optional[GitLabUnitPrimitive] = None

    def __post_init__(self):
        if self.extra_kwargs is None:
            self.extra_kwargs = {}


request_log = get_request_logger("codesuggestions")

router = APIRouter()

COMPLETIONS_AGENT_ID = "code_suggestions/completions"
GENERATIONS_AGENT_ID = "code_suggestions/generations"

LEGACY_COMPLETION_MODEL_TO_GITLAB_IDENTIFIER = {
    "vertex-ai/codestral-2501": "codestral_2508_vertex",  # Codestral 2501 is deprecated on VertexAI
    # https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/1761
    "vertex-ai/codestral-2508": "codestral_2508_vertex",  # Set from the model provider handler for default case
    "fireworks_ai/codestral-2501": "codestral_2501_fireworks",
    "fireworks_ai/codestral-2508": "codestral_2508_fireworks",
    # Both resolve through `AIGW_MODEL_SELECTION__IDENTIFIER_ALIASES`, like a pinned Sonnet 4.5.
    "anthropic/claude-sonnet-4-20250514": "claude_sonnet_4_5_20250929",
    "anthropic/claude-sonnet-4-5-20250929": "claude_sonnet_4_5_20250929",
}


async def get_prompt_registry():
    yield get_container_application().pkg_prompts.prompt_registry()


@router.post("/completions")
@router.post("/code/completions")
@feature_category(GitLabFeatureCategory.CODE_SUGGESTIONS)
@capture_validation_errors()
@record_requested_model()
@has_sufficient_usage_quota(
    feature_qualified_name=FeatureQualifiedNameStatic.CODE_SUGGESTIONS,
    event=UsageQuotaEvent.CODE_SUGGESTIONS_CODE_COMPLETIONS,
)
async def completions(
    request: Request,
    payload: CompletionsRequestWithVersion,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    prompt_registry: Annotated[BasePromptRegistry, Depends(get_prompt_registry)],
    config: Annotated[Configuration, Depends(get_config)],
    completions_amazon_q_factory: Annotated[
        Factory[CodeCompletions],
        Depends(get_code_suggestions_completions_amazon_q_factory_provider),
    ],
    completions_agent_factory: Annotated[
        Factory[CodeCompletions],
        Depends(get_code_suggestions_completions_agent_factory_provider),
    ],
    snowplow_instrumentator: Annotated[
        SnowplowInstrumentator,
        Depends(get_snowplow_instrumentator),
    ],
    internal_event_client: Annotated[
        InternalEventsClient,
        Depends(get_internal_event_client),
    ],
):
    region = config.google_cloud_platform.location()
    code_completions, kwargs = _build_code_completions(
        request,
        payload,
        current_user,
        prompt_registry,
        completions_agent_factory,
        completions_amazon_q_factory,
        internal_event_client,
        config.model_keys(),
        config,
    )

    snowplow_event_context = None

    try:
        language = lang_from_filename(payload.current_file.file_name)
        language_name = language.name if language else ""
        snowplow_event_context = get_snowplow_code_suggestion_context(
            req=request,
            prefix=payload.current_file.content_above_cursor,
            suffix=payload.current_file.content_below_cursor,
            language=language_name,
            global_user_id=current_user.global_user_id,
            region=region,
        )
        snowplow_instrumentator.watch(SnowplowEvent(context=snowplow_event_context))
    except Exception as e:
        log_exception(e)

    request_log.info(
        "code completion input:",
        model_name=payload.model_name,
        model_provider=payload.model_provider,
        prompt=payload.prompt if hasattr(payload, "prompt") else None,
        prefix=payload.current_file.content_above_cursor,
        suffix=payload.current_file.content_below_cursor,
        current_file_name=payload.current_file.file_name,
        stream=payload.stream,
    )

    suggestions = await run_unless_disconnected(
        request,
        _execute_code_completion(
            payload=payload,
            code_completions=code_completions,
            current_user=current_user,
            **kwargs,
        ),
        enabled=config.feature_flags.cancel_on_client_disconnect(),
    )

    if isinstance(suggestions[0], AsyncIterator):
        return await _handle_stream(suggestions[0])
    choices, tokens_consumption_metadata = _completion_suggestion_choices(suggestions)
    return SuggestionsResponse(
        id="id",
        created=int(time()),
        model=SuggestionsResponse.Model(
            engine=suggestions[0].model_metadata.engine,
            name=suggestions[0].model_metadata.name,
            lang=suggestions[0].lang,
            tokens_consumption_metadata=tokens_consumption_metadata,
            region=region,
        ),
        metadata=SuggestionsResponse.MetadataBase(
            enabled_feature_flags=list(current_feature_flag_context.get()),
        ),
        choices=choices,
    )


@router.post("/code/generations")
@feature_category(GitLabFeatureCategory.CODE_SUGGESTIONS)
@capture_validation_errors()
@record_requested_model()
@has_sufficient_usage_quota(
    feature_qualified_name=FeatureQualifiedNameStatic.CODE_SUGGESTIONS,
    event=UsageQuotaEvent.CODE_SUGGESTIONS_CODE_GENERATIONS,
)
async def generations(
    request: Request,
    payload: GenerationsRequestWithVersion,
    current_user: Annotated[StarletteUser, Depends(get_current_user)],
    prompt_registry: Annotated[BasePromptRegistry, Depends(get_prompt_registry)],
    config: Annotated[Configuration, Depends(get_config)],
    generations_anthropic_chat_factory: Annotated[
        Factory[CodeGenerations],
        Depends(get_code_suggestions_generations_anthropic_chat_factory_provider),
    ],
    generations_litellm_factory: Annotated[
        Factory[CodeGenerations],
        Depends(get_code_suggestions_generations_litellm_factory_provider),
    ],
    generations_agent_factory: Annotated[
        Factory[CodeGenerations],
        Depends(get_code_suggestions_generations_agent_factory_provider),
    ],
    snowplow_instrumentator: Annotated[
        SnowplowInstrumentator, Depends(get_snowplow_instrumentator)
    ],
    internal_event_client: Annotated[
        InternalEventsClient, Depends(get_internal_event_client)
    ],
):
    if not current_user.can(
        GitLabUnitPrimitive.GENERATE_CODE,
        disallowed_issuers=[CloudConnectorConfig().service_name],
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to access code generations",
        )

    snowplow_event_context = None

    try:
        language = lang_from_filename(payload.current_file.file_name)
        language_name = language.name if language else ""
        snowplow_event_context = get_snowplow_code_suggestion_context(
            req=request,
            prefix=payload.current_file.content_above_cursor,
            suffix=payload.current_file.content_below_cursor,
            language=language_name,
            global_user_id=current_user.global_user_id,
            region=config.google_cloud_platform.location(),
        )
        snowplow_instrumentator.watch(SnowplowEvent(context=snowplow_event_context))
    except Exception as e:
        log_exception(e)

    request_log.debug(
        "code creation input:",
        prompt=payload.prompt if hasattr(payload, "prompt") else None,
        prefix=payload.current_file.content_above_cursor,
        suffix=payload.current_file.content_below_cursor,
        current_file_name=payload.current_file.file_name,
        stream=payload.stream,
        endpoint=payload.model_endpoint,
        api_key="*" * 10 if payload.model_api_key else None,
    )

    code_generations = _build_code_generations(
        payload,
        current_user,
        prompt_registry,
        generations_anthropic_chat_factory,
        generations_litellm_factory,
        generations_agent_factory,
        internal_event_client,
        config,
    )

    if payload.prompt_version == 3:
        code_generations.with_prompt_prepared(payload.prompt)

    suggestion = await run_unless_disconnected(
        request,
        code_generations.execute(
            prefix=payload.current_file.content_above_cursor,
            file_name=payload.current_file.file_name,
            editor_lang=payload.current_file.language_identifier,
            model_provider=payload.model_provider,
            stream=payload.stream or False,
            user=current_user.cloud_connector_user,
        ),
        enabled=config.feature_flags.cancel_on_client_disconnect(),
    )

    if isinstance(suggestion, AsyncIterator):
        return await _handle_stream(suggestion)

    request_log.debug(
        "code creation suggestion:",
        suggestion=suggestion.text,
        score=suggestion.score,
        language=suggestion.lang,
    )

    return SuggestionsResponse(
        id="id",
        created=int(time()),
        model=SuggestionsResponse.Model(
            engine=suggestion.model_metadata.engine,
            name=suggestion.model_metadata.name,
            lang=suggestion.lang,
            region=config.google_cloud_platform.location(),
        ),
        metadata=SuggestionsResponse.MetadataBase(
            enabled_feature_flags=list(current_feature_flag_context.get()),
        ),
        choices=_generation_suggestion_choices(suggestion.text),
    )


def _resolve_code_generations_anthropic_chat(
    payload: SuggestionsRequest,
    generations_anthropic_chat_factory: Factory[CodeGenerations],
) -> CodeGenerations:
    return generations_anthropic_chat_factory(
        model__name=payload.model_name,
        model__stop_sequences=["</new_code>"],
    )


def _resolve_prompt_code_generations(
    payload: SuggestionsRequest,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    generations_agent_factory: Factory[CodeGenerations],
    config: Configuration,
) -> CodeGenerations:
    assert payload.prompt_id is not None

    has_model_info = (
        payload.model_name is not None and payload.model_provider is not None
    )

    if has_model_info:
        model_metadata = create_model_metadata(
            {
                "name": payload.model_name,
                "endpoint": payload.model_endpoint,
                "api_key": payload.model_api_key,
                "provider": "custom_openai",
                "identifier": payload.model_identifier,
            },
            mock_model_responses=config.mock_model_responses(),
        )
        prompt = prompt_registry.get_on_behalf(
            current_user,
            payload.prompt_id,
            model_metadata=model_metadata,
            internal_event_category=__name__,
        )
    else:
        prompt = prompt_registry.get_on_behalf(
            current_user,
            payload.prompt_id,
            model_metadata=None,  # Don't provide model_metadata
            internal_event_category=__name__,
        )

    return generations_agent_factory(model__prompt=prompt)


def _build_code_generations(
    payload: GenerationsRequestWithVersion,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    generations_anthropic_chat_factory: Factory[CodeGenerations],
    generations_litellm_factory: Factory[CodeGenerations],
    generations_agent_factory: Factory[CodeGenerations],
    internal_event_client: InternalEventsClient,
    config: Configuration,
) -> CodeGenerations:
    if payload.prompt_id:
        return _resolve_prompt_code_generations(
            payload,
            current_user,
            prompt_registry,
            generations_agent_factory,
            config,
        )

    tracking_event = f"request_{GitLabUnitPrimitive.GENERATE_CODE}"

    # If we didn't use the prompt registry, we have to track the internal event manually
    _track_code_suggestions_event(tracking_event, internal_event_client)

    # These branches build no Prompt, so the model boundary is checked and what ran is recorded here. Their models
    # have no catalog entry, so the record is the built model's own name, with its engine named as the catalog names
    # the provider.
    if payload.model_provider == KindModelProvider.ANTHROPIC:
        check_model(None, payload.model_name, uncatalogued=True)
        code_generations = _resolve_code_generations_anthropic_chat(
            payload,
            generations_anthropic_chat_factory,
        )
        _record_legacy_model(code_generations)
        return code_generations

    if payload.model_provider == KindModelProvider.LITELLM:
        check_self_hosted_model(None, payload.model_name, uncatalogued=True)
        code_generations = generations_litellm_factory(
            model__name=payload.model_name,
            model__endpoint=payload.model_endpoint,
            model__api_key=payload.model_api_key,
        )
        if serves_custom_models():
            _record_legacy_model(code_generations, SELF_HOSTED_PROVIDER)
        return code_generations

    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail="Unsupported model provider for code generations; provide a prompt_id, "
        "or use model_provider anthropic or litellm",
    )


_CATALOG_PROVIDER_BY_ENGINE = {
    KindModelProvider.ANTHROPIC.value: "Anthropic",
    KindModelProvider.VERTEX_AI.value: "Gemini Enterprise Agent Platform",
}


def _record_legacy_model(
    code_generations: CodeGenerations, provider: Optional[str] = None
) -> None:
    metadata = getattr(getattr(code_generations, "model", None), "metadata", None)
    record_uncatalogued_model(
        getattr(metadata, "name", None),
        provider
        or _CATALOG_PROVIDER_BY_ENGINE.get(getattr(metadata, "engine", None) or ""),
    )


def _resolve_agent_code_completions(
    payload: SuggestionsRequest,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    completions_agent_factory: Factory[CodeCompletions],
    model_keys: dict,
    using_cache: bool,
    config: Configuration,
    gitlab_identifier: Optional[str] = None,
    with_fallback: bool = False,
) -> CodeCompletions:
    # Use the GitLab identifier if provided (from model_provider: "gitlab")
    # Otherwise, try to map legacy provider/model_name to GitLab identifier
    name = gitlab_identifier or _get_gitlab_identifier(
        payload.model_provider, payload.model_name
    )

    model_metadata_data: dict[str, Any] = {
        "name": name,
        "provider": payload.model_provider or "text-completion-openai",
        "provider_keys": model_keys,
        "fireworks_api_base_url": config.fireworks_api_base_url(),
        "using_cache": using_cache,
        "session_id": current_user.global_user_id,
    }
    if payload.model_provider is not None and payload.model_provider.is_custom_provider:
        model_metadata_data.update(
            endpoint=payload.model_endpoint,
            api_key=payload.model_api_key,
            identifier=payload.model_identifier,
            iam_role=payload.model_iam_role,
        )

    try:
        model_metadata = create_model_metadata(
            model_metadata_data,
            mock_model_responses=config.mock_model_responses(),
        )
    except IamRoleNotAllowedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    # Create post processor based on model provider and name
    post_processor = _create_post_processor_for_model(
        payload.model_name,
        config,
        model_metadata,
    )

    try:
        prompt = prompt_registry.get_on_behalf(
            current_user,
            COMPLETIONS_AGENT_ID,
            model_metadata=model_metadata,
            internal_event_category=__name__,
        )
    except WrongUnitPrimitives:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to access code completions",
        )

    fallback_factory = None
    if with_fallback:
        fallback_factory = build_rate_limit_fallback(
            model_metadata,
            prompt_registry,
            current_user,
            fireworks_api_base_url=config.fireworks_api_base_url(),
            model_keys=model_keys,
            using_cache=using_cache,
            mock_model_responses=config.mock_model_responses(),
            excl_post_process=config.feature_flags.excl_post_process(),
            fireworks_score_thresholds=config.feature_flags.fireworks_score_threshold(),
        )

    return completions_agent_factory(
        model__prompt=prompt,
        model__llm_definition=model_metadata.llm_definition,
        post_processor=post_processor,
        model_metadata=model_metadata,
        fallback_factory=fallback_factory,
    )


def _get_gitlab_identifier(
    model_provider: Optional[KindModelProvider], model_name: Optional[str]
) -> Optional[str]:
    legacy_identifier = f"{model_provider}/{model_name}"

    return remap_retired_identifier(
        LEGACY_COMPLETION_MODEL_TO_GITLAB_IDENTIFIER.get(legacy_identifier, model_name)
    )


def _create_post_processor_for_model(
    model_name: Optional[str],
    config: Configuration,
    model_metadata: TypeModelMetadata,
) -> Optional[Factory]:
    """Create the appropriate post processor factory based on model provider and name."""

    # Vertex Codestral: apply STRIP_ASTERISKS
    if (
        model_metadata.provider == KindModelProvider.VERTEX_AI
        and "codestral" in model_metadata.llm_definition.family
    ):
        return Factory(
            PostProcessor,
            extras=[PostProcessorOperation.STRIP_ASTERISKS],
            exclude=config.feature_flags.excl_post_process(),
        )

    # Fireworks: apply FILTER_SCORE and FIX_TRUNCATION
    if model_metadata.provider == KindModelProvider.FIREWORKS:
        return Factory(
            PostProcessor,
            exclude=config.feature_flags.excl_post_process(),
            extras=[
                PostProcessorOperation.FILTER_SCORE,
                PostProcessorOperation.FIX_TRUNCATION,
            ],
            score_threshold=config.feature_flags.fireworks_score_threshold().get(
                model_name, None
            ),
        )

    if model_metadata.is_custom_model:
        return create_custom_model_post_processor(
            config.feature_flags.excl_post_process()
        )

    return None


def _get_provider_config(
    provider: Optional[KindModelProvider],
    payload: CompletionsRequestWithVersion,
) -> CompletionConfig:
    """Get the appropriate completion configuration for the given provider."""

    def _should_include_context(provider: Optional[KindModelProvider]) -> bool:
        """Determine if this provider should include context."""

        return provider not in [KindModelProvider.ANTHROPIC, KindModelProvider.AMAZON_Q]

    def _get_context_kwargs(provider: Optional[KindModelProvider]) -> dict[str, Any]:
        """Get context kwargs if needed for this provider."""

        if _should_include_context(provider) and payload.context:
            return {"code_context": [ctx.content for ctx in payload.context]}
        return {}

    if provider == KindModelProvider.ANTHROPIC:
        return CompletionConfig(
            requires_prompt_registry=True,
            handler_class=AnthropicHandler,
            extra_kwargs=_get_context_kwargs(provider),
        )

    if provider in (KindModelProvider.LITELLM, KindModelProvider.MISTRALAI):
        return CompletionConfig(
            handler_class=LiteLlmHandler,
            requires_prompt_registry=True,
            extra_kwargs=_get_context_kwargs(provider),
        )

    if provider == KindModelProvider.AMAZON_Q:
        return CompletionConfig(
            unit_primitive=GitLabUnitPrimitive.AMAZON_Q_INTEGRATION,
            extra_kwargs=_get_context_kwargs(provider),
        )

    if provider == KindModelProvider.FIREWORKS:
        return CompletionConfig(
            handler_class=FireworksHandler,
            requires_prompt_registry=True,
            extra_kwargs=_get_context_kwargs(provider),
        )

    return CompletionConfig(
        handler_class=VertexHandler,
        requires_prompt_registry=True,
        extra_kwargs=_get_context_kwargs(provider),
    )


def _completion_provider(llm_definition: LLMDefinition) -> KindModelProvider:
    # Bedrock serves several vendors. Claude there takes the same request shape as Claude on the Anthropic API.
    if llm_definition.provider == "Bedrock" and "claude" in llm_definition.family:
        return KindModelProvider.ANTHROPIC
    return KindModelProvider.from_definition_provider(llm_definition.provider)


def _build_code_completions(
    request: Request,
    payload: CompletionsRequestWithVersion,
    current_user: StarletteUser,
    prompt_registry: BasePromptRegistry,
    completions_agent_factory: Factory[CodeCompletions],
    completions_amazon_q_factory: Factory[CodeCompletions],
    internal_event_client: InternalEventsClient,
    model_keys: dict,
    config: Configuration,
) -> tuple[CodeCompletions, dict]:
    unit_primitive = GitLabUnitPrimitive.COMPLETE_CODE
    tracking_event = f"request_{unit_primitive}"

    # Check if prompt cache is enabled via header
    using_cache = (
        request.headers.get(X_GITLAB_MODEL_PROMPT_CACHE_ENABLED, "true").lower()
        == "true"
    )

    gitlab_identifier: Optional[str] = None
    is_gitlab_default = _is_gitlab_default(payload)
    if is_gitlab_default:
        payload.model_provider = KindModelProvider.GITLAB
        payload.model_name = None

    if payload.model_provider == KindModelProvider.GITLAB:
        model_metadata = create_model_metadata(
            {
                "provider": KindModelProvider.GITLAB,
                "identifier": remap_retired_identifier(payload.model_name),
                "feature_setting": "code_completions",
                "provider_keys": model_keys,
            },
            mock_model_responses=config.mock_model_responses(),
        )

        actual_provider = _completion_provider(model_metadata.llm_definition)
        gitlab_identifier = model_metadata.llm_definition.gitlab_identifier
        # Update payload with legacy model_provider/name for completions code
        payload.model_provider = actual_provider
        provider_model_name = (
            model_metadata.llm_definition.params.model or payload.model_name
        )

        # Result dict is discarded; only the payload mutations these handlers make matter here.
        if actual_provider == KindModelProvider.ANTHROPIC:
            AnthropicHandler(payload, request, {}).update_completion_params()
        elif actual_provider == KindModelProvider.FIREWORKS:
            payload.model_name = provider_model_name
            FireworksHandler(payload, request, {}).update_completion_params()
        elif actual_provider == KindModelProvider.VERTEX_AI:
            payload.model_name = provider_model_name
            VertexHandler(payload, request, {}).update_completion_params()

    provider_config = _get_provider_config(payload.model_provider, payload)

    kwargs: dict[str, Any] = {}

    if provider_config.handler_class:
        provider_config.handler_class(
            payload, request, kwargs
        ).update_completion_params()

    if provider_config.requires_prompt_registry:
        code_completions = _resolve_agent_code_completions(
            payload=payload,
            current_user=current_user,
            prompt_registry=prompt_registry,
            completions_agent_factory=completions_agent_factory,
            model_keys=model_keys,
            using_cache=using_cache,
            config=config,
            gitlab_identifier=gitlab_identifier,
            with_fallback=is_gitlab_default,
        )

        _track_code_suggestions_event(tracking_event, internal_event_client)
        return code_completions, kwargs

    # This is now only hit with Amazon Q
    code_completions = completions_amazon_q_factory(
        model__current_user=current_user,
        model__role_arn=payload.role_arn,
    )

    kwargs.update(provider_config.extra_kwargs or {})

    unit_primitive = provider_config.unit_primitive or GitLabUnitPrimitive.COMPLETE_CODE
    tracking_event = f"request_{unit_primitive}"
    if provider_config.unit_primitive == GitLabUnitPrimitive.AMAZON_Q_INTEGRATION:
        tracking_event = f"request_{unit_primitive}_complete_code"
    if not current_user.can(unit_primitive):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to access code completions",
        )

    _track_code_suggestions_event(tracking_event, internal_event_client)

    return code_completions, kwargs


def _completion_suggestion_choices(
    suggestions: list,
) -> Tuple[list[SuggestionsResponse.Choice], Optional[TokensConsumptionMetadata]]:
    if len(suggestions) == 0:
        return [], None
    choices: list[SuggestionsResponse.Choice] = []

    choices = []
    tokens_consumption_metadata = None
    for suggestion in suggestions:
        request_log.debug(
            "code completion suggestion:",
            suggestion=suggestion.text,
            score=suggestion.score,
            language=suggestion.lang,
        )
        if not suggestion.text:
            continue

        if tokens_consumption_metadata is None:
            # We take the first metadata from the suggestions since they are all the same
            if isinstance(suggestion, CodeSuggestionsOutput) and suggestion.metadata:
                tokens_consumption_metadata = (
                    suggestion.metadata.tokens_consumption_metadata
                )

        choices.append(
            SuggestionsResponse.Choice(
                text=suggestion.text,
            )
        )
    return choices, tokens_consumption_metadata


def _generation_suggestion_choices(text: str) -> list:
    return [SuggestionsResponse.Choice(text=text)] if text else []


def _is_gitlab_default(payload: CompletionsRequestWithVersion) -> bool:
    """Whether the request asks for the GitLab default model rather than an explicit one.

    Rails sends the legacy Fireworks pair for every user on "GitLab default", so that pair, a request with no model and
    a `gitlab` request without an identifier all mean "let default_models decide". Other legacy pairs stay explicit.
    """
    if payload.model_provider in (None, KindModelProvider.GITLAB):
        return payload.model_name is None

    return (
        payload.model_provider == KindModelProvider.FIREWORKS
        and payload.model_name == KindLiteLlmModel.CODESTRAL_2508
    )


async def _handle_stream(
    response: AsyncIterator[CodeSuggestionsChunk],
) -> StreamSuggestionsResponse:
    async def _stream_generator():
        async for result in response:
            yield result.text

    return StreamSuggestionsResponse(
        _stream_generator(), media_type="text/event-stream"
    )


async def _execute_code_completion(
    payload: CompletionsRequestWithVersion,
    code_completions: CodeCompletions,
    current_user: StarletteUser,
    **kwargs: Any,
) -> Any:
    output = await code_completions.execute(
        prefix=payload.current_file.content_above_cursor,
        suffix=payload.current_file.content_below_cursor,
        file_name=payload.current_file.file_name,
        editor_lang=payload.current_file.language_identifier,
        stream=payload.stream or False,  # Ensure stream is bool, not None
        user=current_user.cloud_connector_user,  # Pass the underlying CloudConnectorUser
        **kwargs,
    )

    if isinstance(code_completions, CodeCompletions):
        return [output]
    return output


def _track_code_suggestions_event(
    tracking_event: str, internal_event_client: InternalEventsClient
):
    internal_event_client.track_event(
        tracking_event,
        category=__name__,
    )
