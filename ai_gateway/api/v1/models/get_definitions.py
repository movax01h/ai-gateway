from typing import Callable

from fastapi import APIRouter, status
from gitlab_cloud_connector import GitLabFeatureCategory, GitLabUnitPrimitive
from pydantic import BaseModel
from starlette.responses import JSONResponse, Response

from ai_gateway.api.feature_category import feature_category
from ai_gateway.model_metadata import DEFAULT_MODEL_REF_PREFIX
from ai_gateway.model_selection import LLMDefinition, ModelSelectionConfig
from ai_gateway.model_selection.types import (
    DeprecationInfo,
    DevConfig,
    FeatureDeprecatedModel,
)
from lib.feature_flags import FeatureFlag, is_feature_enabled
from lib.jwt.model_boundary import MODEL_BOUNDARY_VERSION

router = APIRouter()

# A unit primitive with multiple default models gets a pseudo-model, `DEFAULT_MODEL_REF_PREFIX` + its feature setting.
# The pseudo-model represents the load-balanced default. Its provider is reported as
# "Multiple providers" since requests are distributed across providers transparently.
# A client that sends the pseudo-model back as its `identifier` gets the feature default (`drop_default_model_ref`).
# NOTE: Multiple default models should only be used for the same model across different providers,
# because a single model name (from the first default model) will be used when displaying the
# default model to the user.

# Provider label for the load-balanced pseudo-model.
_LOAD_BALANCED_PROVIDER = "Multiple providers"

# Description for the load-balanced pseudo-model. It replaces the underlying model's
# description to explain why no single provider is listed.
_LOAD_BALANCED_DESCRIPTION = (
    "GitLab balances requests across model providers to maintain availability."
)

# Flags that change the response body. Shared caches cannot tell the bodies apart, so any of them gives `no-store`,
# even if the edge bypass rule fails. `ai_model_catalog` selects another catalog version, which is part of the
# `_ResponseBodyCache` key.
_BODY_CHANGING_FLAGS = (FeatureFlag.AI_MODEL_RELEASE, FeatureFlag.AI_MODEL_CATALOG)
_CACHE_CONTROL_SHARED = "public, max-age=300"
_CACHE_CONTROL_PRIVATE = "private, no-store"


_BodyKey = tuple[ModelSelectionConfig, str, bool]


class _ResponseBodyCache:
    """Built response bodies, keyed by config object, catalog version and `ai_model_release` value.

    Holds both catalogs of a catalog rollout. When full, it empties and starts again, so no client header can grow it. A
    race builds the same bytes twice, which is harmless.
    """

    MAX_ENTRIES = 4

    def __init__(self) -> None:
        self._bodies: dict[_BodyKey, bytes] = {}

    def get(self, key: _BodyKey, build: Callable[[], bytes]) -> bytes:
        body = self._bodies.get(key)
        if body is None:
            if len(self._bodies) >= self.MAX_ENTRIES:
                self._bodies = {}
            body = self._bodies[key] = build()
        return body

    def clear(self) -> None:
        self._bodies = {}


_response_bodies = _ResponseBodyCache()


class _Provenance(BaseModel):
    developer: str
    developer_country: str


class _GetModelResponseModel(BaseModel):
    name: str
    identifier: str
    provider: str | None = None
    base_model: str | None = None
    family: str | None = None
    provenance: _Provenance | None = None
    deprecation: DeprecationInfo | None = None
    description: str | None = None
    cost_indicator: str | None = None
    requires_paid_credits: bool = True
    effort_levels: list[str] = []


def _origin_fields(
    selection_config: ModelSelectionConfig, definition: LLMDefinition | None
) -> dict:
    provenance = selection_config.provenance_for(
        definition.base_model if definition else None
    )
    if definition is None or provenance is None:
        return {}
    return {
        "base_model": definition.base_model,
        "family": provenance.family,
        "provenance": _Provenance(
            developer=provenance.developer,
            developer_country=provenance.developer_country,
        ),
    }


def _shared_origin_fields(
    selection_config: ModelSelectionConfig,
    definitions: list[LLMDefinition | None],
) -> dict:
    # A load-balanced default only has an origin when every model behind it has the same one.
    base_models = {d.base_model if d else None for d in definitions}
    if len(base_models) != 1:
        return {}
    return _origin_fields(selection_config, definitions[0])


class _GetModelResponseUnitPrimitive(BaseModel):
    feature_setting: str
    default_model: str  # deprecated, maintained for backward compatibility
    default_models: list[str]
    # Display only; inference never reads this. The field is `dict[str, str]`,
    # so a tag with several models reports its first.
    models_for_tags: dict[str, str]
    models_for_size_preference: dict[
        str, str
    ]  # deprecated alias for models_for_tags, maintained for backward compatibility
    selectable_models: list[str]
    beta_models: list[str]
    deprecated_models: list[FeatureDeprecatedModel]
    dev: DevConfig | None
    unit_primitives: list[GitLabUnitPrimitive]


class _GetModelResponse(BaseModel):
    models: list[_GetModelResponseModel]
    unit_primitives: list[_GetModelResponseUnitPrimitive]
    # GitLab sends a request that relies on the model boundary only to a gateway
    # that reports the claim shape it enforces.
    model_boundary_version: int = MODEL_BOUNDARY_VERSION


def _shared_effort_levels(definitions: list[LLMDefinition | None]) -> list[str]:
    """Levels every member of a load-balanced default lists, in the first member's order."""
    present = [definition for definition in definitions if definition is not None]
    if not present or len(present) != len(definitions):
        return []
    first, *rest = present
    return [
        level
        for level in first.effort_levels
        if all(level in definition.effort_levels for definition in rest)
    ]


@router.get(
    "/definitions",
    status_code=status.HTTP_200_OK,
    description="List of available large language models powering GitLab Duo features",
)
@feature_category(GitLabFeatureCategory.AI_ABSTRACTION_LAYER)
async def get_models() -> Response:
    shareable = not any(is_feature_enabled(flag) for flag in _BODY_CHANGING_FLAGS)
    return Response(
        content=_response_body(is_feature_enabled(FeatureFlag.AI_MODEL_RELEASE)),
        media_type="application/json",
        headers={
            "Cache-Control": (
                _CACHE_CONTROL_SHARED if shareable else _CACHE_CONTROL_PRIVATE
            )
        },
    )


def _response_body(release: bool) -> bytes:
    selection_config = ModelSelectionConfig.instance()
    return _response_bodies.get(
        (selection_config, selection_config.catalog_version, release),
        lambda: _build_response_body(selection_config),
    )


def _build_response_body(selection_config: ModelSelectionConfig) -> bytes:
    llm_definitions = selection_config.get_resolved_llm_definitions()
    unit_primitives = []
    # Collect pseudo-models to add for unit primitives with multiple default models.
    # Maps pseudo-model identifier to _GetModelResponseModel.
    pseudo_models: dict[str, _GetModelResponseModel] = {}

    for primitive in selection_config.get_resolved_unit_primitive_config_map().values():
        values = primitive.model_dump()
        # default_models is now a list of DefaultModelEntry dicts; extract identifiers
        # for the API response which expects a flat list of strings.
        values["default_models"] = primitive.default_model_identifiers
        default_models = values["default_models"]

        if len(default_models) > 1:
            # When there are multiple default models (load balancing across providers),
            # create a pseudo-model using the first model's name without a provider suffix.
            # This pseudo-model is used as the displayed default in the UI.
            first_model_id = default_models[0]
            first_definition = llm_definitions.get(first_model_id)
            pseudo_name = first_definition.name if first_definition else first_model_id
            # Use a feature-setting-scoped identifier for the pseudo-model
            pseudo_identifier = f"{DEFAULT_MODEL_REF_PREFIX}{primitive.feature_setting}"
            pseudo_models[pseudo_identifier] = _GetModelResponseModel(
                name=pseudo_name,
                identifier=pseudo_identifier,
                provider=_LOAD_BALANCED_PROVIDER,
                description=_LOAD_BALANCED_DESCRIPTION,
                **_shared_origin_fields(
                    selection_config,
                    [llm_definitions.get(model_id) for model_id in default_models],
                ),
                cost_indicator=(
                    first_definition.cost_indicator if first_definition else None
                ),
                requires_paid_credits=any(
                    (definition := llm_definitions.get(model_id)) is None
                    or definition.requires_paid_credits
                    for model_id in default_models
                ),
                effort_levels=_shared_effort_levels(
                    [llm_definitions.get(model_id) for model_id in default_models]
                ),
            )
            values["default_model"] = pseudo_identifier
            # Surface the pseudo-model in the dropdown as the prominent default row;
            # per-provider variants stay in the list so users can still pin one.
            values["selectable_models"] = [
                pseudo_identifier,
                *values["selectable_models"],
            ]
        else:
            values["default_model"] = default_models[0]

        values["models_for_tags"] = {
            tag: entry["models"][0] for tag, entry in values["models_for_tags"].items()
        }
        # Expose models_for_size_preference as a deprecated alias for models_for_tags
        # so existing consumers are not broken by the rename.
        values["models_for_size_preference"] = values["models_for_tags"]

        unit_primitives.append(_GetModelResponseUnitPrimitive(**values))

    # Build the models list: append " - [provider]" to names of models that have a provider.
    models = [
        _GetModelResponseModel(
            name=(
                f"{definition.name} - {definition.provider}"
                if definition.provider
                else definition.name
            ),
            identifier=definition.gitlab_identifier,
            provider=definition.provider,
            deprecation=definition.deprecation,
            description=definition.description,
            cost_indicator=definition.cost_indicator,
            requires_paid_credits=definition.requires_paid_credits,
            effort_levels=list(definition.effort_levels),
            **_origin_fields(selection_config, definition),
        )
        for definition in llm_definitions.values()
    ]

    # Append pseudo-models to the models list so clients can resolve the default_model identifier.
    models.extend(pseudo_models.values())

    response = _GetModelResponse(
        models=models,
        unit_primitives=unit_primitives,
    )

    return bytes(JSONResponse(content=response.model_dump(mode="json")).body)
