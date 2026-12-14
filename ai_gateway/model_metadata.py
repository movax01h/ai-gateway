import random
from abc import abstractmethod
from typing import Annotated, Any, Dict, Literal, Optional, override

import structlog
from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    UrlConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from ai_gateway.config import get_config
from ai_gateway.model_selection import (
    LLMDefinition,
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    paid_credit_models_gate_mode,
)
from ai_gateway.model_selection.boundary import (
    allows_model,
    check_model_metadata,
    rerouted_effort,
    route_named_model,
    tag_model_refusal,
)
from ai_gateway.model_selection.model_selection_config import DEFAULT_MODEL_REF_PREFIX
from ai_gateway.model_selection.models import ModelClassProvider
from lib.aws_assume_role import (
    IAM_ROLE_ARN_MAX_LENGTH,
    AssumeRoleError,
    get_assumed_role_credentials,
    validate_external_id,
    validate_iam_role_arn,
)
from lib.context import StarletteUser
from lib.context.model import model_boundary_ctx
from lib.jwt import trusted_instance_id

log = structlog.stdlib.get_logger("model_metadata")

PROVIDERS_WITHOUT_API_BASE = frozenset({"bedrock", "vertex_ai"})
BEDROCK_PROVIDERS = frozenset({"bedrock", "bedrock_converse"})


IAM_ROLE_USAGE_ERROR = "iam_role_usage"


def drop_default_model_ref(data: Any) -> None:
    """Remove a ``gitlab`` identifier that names the load-balanced default of ``/v1/models/definitions``.

    Clients send that identifier back when the user selects the default model. Without it, the request serves the
    default of its ``feature_setting``, which is what the user selected.

    Args:
        data: The ``model_metadata`` that the client sent. The function changes it in place.
    """
    if not isinstance(data, dict) or data.get("provider") != "gitlab":
        return

    identifier = data.get("identifier")
    if isinstance(identifier, str) and identifier.startswith(DEFAULT_MODEL_REF_PREFIX):
        del data["identifier"]


class IamRoleNotAllowedError(ValueError):
    """``iam_role`` was sent to a gateway that does not serve custom models."""

    def __init__(self) -> None:
        super().__init__("iam_role is only supported when custom models are enabled")


class BaseModelMetadata(BaseModel):
    llm_definition: LLMDefinition
    friendly_name: Optional[Annotated[str, StringConstraints(max_length=255)]] = None
    is_custom_model: bool = Field(
        default=False,
        exclude=True,
        description=(
            "The request supplies its own endpoint and credentials "
            "(GitLab Duo Self-Hosted), instead of GitLab-managed ones."
        ),
    )
    effort: Optional[str] = Field(
        default=None,
        description=(
            "Reasoning effort level the user picked. Passed through as sent: `effort_levels` "
            "only drives the picker, and the provider rejects a level it does not support."
        ),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._user = None

    @abstractmethod
    def to_params(self) -> Dict[str, Any]:
        pass

    @property
    def resolved_identifier(self) -> str:
        return self.llm_definition.gitlab_identifier

    def add_user(self, user: StarletteUser):
        self._user = user


class AmazonQModelMetadata(BaseModelMetadata):
    provider: Literal["amazon_q"]
    name: Literal["amazon_q"]
    role_arn: Annotated[str, StringConstraints(max_length=255)]

    @override
    def to_params(self) -> Dict[str, Any]:
        return {
            "role_arn": self.role_arn,
            "user": self._user,
        }


class FireworksModelMetadata(BaseModelMetadata):
    provider: Literal["fireworks_ai"]
    name: Annotated[str, StringConstraints(max_length=255)]
    endpoint: Optional[Annotated[AnyUrl, UrlConstraints(max_length=255)]] = None
    api_key: Optional[Annotated[str, StringConstraints(max_length=2000)]] = None
    model_identifier: Optional[str] = None
    using_cache: Optional[bool] = None
    session_id: Optional[str] = None

    @override
    def to_params(self) -> Dict[str, Any]:
        params = {}

        if self.model_identifier:
            params["model"] = self.model_identifier

        if self.api_key:
            params["api_key"] = self.api_key

        if self.endpoint:
            params["api_base"] = str(self.endpoint).removesuffix("/")

        if self.using_cache is not None:
            params["using_cache"] = str(self.using_cache)

        if self.session_id is not None:
            params["session_id"] = self.session_id

        if self.effort:
            params["reasoning_effort"] = self.effort

        return params


class ModelMetadata(BaseModelMetadata):
    name: Annotated[str, StringConstraints(max_length=255)]
    provider: Annotated[str, StringConstraints(max_length=255)]
    endpoint: Optional[Annotated[AnyUrl, UrlConstraints(max_length=255)]] = None
    api_key: Optional[Annotated[str, StringConstraints(max_length=2000)]] = None
    identifier: Optional[Annotated[str, StringConstraints(max_length=1000)]] = None
    iam_role: Optional[
        Annotated[str, StringConstraints(max_length=IAM_ROLE_ARN_MAX_LENGTH)]
    ] = Field(
        default=None,
        description=(
            "IAM role ARN to assume (STS AssumeRole). Only valid for Amazon Bedrock models, "
            "and cannot be combined with `api_key`."
        ),
    )

    @field_validator("iam_role")
    @classmethod
    def _validate_iam_role(cls, value: Optional[str]) -> Optional[str]:
        return validate_iam_role_arn(value) if value else None

    @model_validator(mode="after")
    def _validate_iam_role_usage(self) -> "ModelMetadata":
        if not self.iam_role:
            return self
        if self.api_key:
            raise PydanticCustomError(
                IAM_ROLE_USAGE_ERROR, "iam_role and api_key cannot both be set"
            )
        if self._resolved_provider() not in BEDROCK_PROVIDERS:
            raise PydanticCustomError(
                IAM_ROLE_USAGE_ERROR, "iam_role is only supported for Bedrock models"
            )
        return self

    @model_validator(mode="after")
    def _warn_openai_like_remap(self) -> "ModelMetadata":
        provider, _, model_name = (self.identifier or "").partition("/")
        if provider == "openai_like" and model_name:
            log.warning(
                "Remapping the 'openai_like' provider to 'openai'",
                identifier=self.identifier,
            )
        return self

    def _resolved_provider_and_model(self) -> tuple[Optional[str], Optional[str]]:
        if not self.identifier:
            return None, None

        segment_1, _, segment_2 = self.identifier.partition("/")
        if not segment_2:
            # litellm.embedding() does not allow 'custom_openai' as 'custom_llm_provider'
            # left blank to use the values defined in ai_gateway/model_selection/models.yml
            if (
                self.llm_definition.model_class_provider
                == ModelClassProvider.LITE_LLM_EMBEDDING
            ):
                return None, self.identifier

            return "custom_openai", self.identifier

        provider, model_name = segment_1, segment_2

        # LiteLLM sends `openai_like` extra_headers in the JSON body, dropping the user identity
        # header. Mapping to `openai` to send the same request with real headers.
        # See https://github.com/BerriAI/litellm/issues/44300.
        if provider == "openai_like":
            provider = "openai"

        return provider, model_name

    def _resolved_provider(self) -> Optional[str]:
        provider, _ = self._resolved_provider_and_model()
        return provider or getattr(
            self.llm_definition.params, "custom_llm_provider", None
        )

    @property
    @override
    def resolved_identifier(self) -> str:
        """The identifier with the provider actually used, e.g. `openai_like` becomes `openai`."""
        provider, model_name = self._resolved_provider_and_model()
        if not model_name:
            return self.llm_definition.gitlab_identifier
        if provider:
            return f"{provider}/{model_name}"

        return model_name

    @override
    def to_params(self) -> Dict[str, Any]:
        """Retrieve model parameters for a given identifier.

        This function also allows setting custom provider details based on the identifier, like fetching endpoints based
        on AIGW location.
        """
        params: Dict[str, Any] = self.llm_definition.prompt_params.model_dump(
            exclude_none=True
        )

        if self.endpoint:
            params["api_base"] = str(self.endpoint).removesuffix("/")

        provider, model_name = self._resolved_provider_and_model()
        if provider:
            params["custom_llm_provider"] = provider
            if provider in PROVIDERS_WITHOUT_API_BASE:
                params.pop("api_base", None)
        if model_name:
            params["model"] = model_name

        managed_provider = getattr(
            self.llm_definition.params, "custom_llm_provider", None
        )
        if managed_provider in PROVIDERS_WITHOUT_API_BASE:
            params.pop("api_base", None)

        if self.api_key:
            params["api_key"] = self.api_key
        # Set a default dummy key to avoid LiteLLM errors
        # See https://gitlab.com/gitlab-org/gitlab/-/issues/520512
        elif params.get("custom_llm_provider", "") == "custom_openai":
            params["api_key"] = "dummy_key"

        effective_provider = params.get("custom_llm_provider") or managed_provider
        if effective_provider in BEDROCK_PROVIDERS:
            self._add_bedrock_credentials(params)

        # Bound after the prompt's own params, so the user's level wins. Every
        # client maps `reasoning_effort` to its provider's reasoning parameter.
        if self.effort:
            params["reasoning_effort"] = self.effort

        return params

    def _external_id_for(self, iam_role: str) -> str:
        """Derive the STS ExternalId from the verified JWT's instance identity, never from the request body."""
        claims = getattr(self._user, "claims", None)
        if getattr(claims, "gitlab_realm", None) == "saas":
            raise AssumeRoleError(
                "Assuming a request-supplied IAM role is not supported on GitLab.com",
                role_arn=iam_role,
                error_code="UnsupportedRealm",
            )
        instance_id = trusted_instance_id(claims)
        if not instance_id:
            raise AssumeRoleError(
                "Cannot assume the requested IAM role without a verified GitLab instance ID",
                role_arn=iam_role,
                error_code="MissingInstanceId",
            )
        try:
            return validate_external_id(instance_id)
        except ValueError as exc:
            raise AssumeRoleError(
                "Cannot assume the requested IAM role: the GitLab instance ID is not a valid ExternalId",
                role_arn=iam_role,
                error_code="InvalidInstanceId",
            ) from exc

    def _add_bedrock_credentials(self, params: Dict[str, Any]) -> None:
        if not self.iam_role:
            return

        credentials = get_assumed_role_credentials(
            self.iam_role,
            external_id=self._external_id_for(self.iam_role),
        )
        params.update(credentials.to_litellm_params())


TypeModelMetadata = AmazonQModelMetadata | ModelMetadata | FireworksModelMetadata


class ModelMetadataByTag(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    default: TypeModelMetadata
    by_tag: Dict[str, TypeModelMetadata] = Field(default_factory=dict)
    # Set only when `default` was resolved from the feature setting rather than a
    # pinned `identifier`. Per-request routing may rewrite `default` in that case.
    feature_setting: Optional[str] = None

    def get(self, model_tags: list[str] | str | None = None) -> TypeModelMetadata:
        """Return the model metadata matching the requested tags.

        Args:
            model_tags: One or more tag strings used to select a model. When a list is
                provided, the first tag that maps to a configured model wins (first-match
                semantics). If no tag matches, the ``default`` model is returned. When
                ``None``, the default model is returned.

        Returns:
            The ``TypeModelMetadata`` for the first matching tag, or ``default`` when no
            tag matches or ``model_tags`` is ``None``.

        Raises:
            ModelBoundaryRefusal: The request's model boundary refuses the matching tag's model. A run checks only the
                tags its flow declares before it starts, so this stops any other tag here, where a step uses it.
        """
        if model_tags is None:
            return self.default
        if isinstance(model_tags, str):
            model_tags = [model_tags]
        for tag in model_tags:
            tag_metadata = self.by_tag.get(tag)
            if tag_metadata is not None:
                try:
                    check_model_metadata(tag_metadata)
                except ModelBoundaryRefusal as refusal:
                    raise tag_model_refusal(
                        refusal, tag_metadata.llm_definition, self.feature_setting
                    ) from refusal
                return tag_metadata
        return self.default

    def add_user(self, user: StarletteUser) -> None:
        self.default.add_user(user)
        for metadata in self.by_tag.values():
            metadata.add_user(user)


# Backward-compatible alias — prefer ModelMetadataByTag in new code.
ModelMetadataBySize = ModelMetadataByTag


def build_model_metadata_by_tag(
    feature_setting: str | None,
    mock_model_responses: bool = False,
    provider_keys: Optional[Dict[str, Any]] = None,
    fireworks_api_base_url: str = "",
) -> Dict[str, TypeModelMetadata]:
    """Build the tag -> ModelMetadata map for a feature setting from its `models_for_tags` config.

    Returns an empty dict when `feature_setting` is `None` or has no `models_for_tags` entry,
    in which case tag lookups fall back to the `default` model.

    Each tag's model is resolved through `resolve_provider_aware_metadata` - the same
    provider-detection logic used for the default model - so a tag pointing at a Fireworks- or
    Mistral-backed model gets its API key wired in instead of silently being treated as a
    gitlab-provider model.

    A tag whose configured model cannot be resolved is skipped (and logged) rather than raising, so
    one bad `models_for_tags` entry can never drop the whole model-metadata context - callers still
    get the default and every other resolvable tag.
    """
    by_tag: Dict[str, TypeModelMetadata] = {}
    if not feature_setting:
        return by_tag

    configs = ModelSelectionConfig.instance()
    unit_primitive_config = configs.get_unit_primitive_config_map().get(feature_setting)
    if unit_primitive_config:
        gate_mode = paid_credit_models_gate_mode()
        for tag, entry in unit_primitive_config.models_for_tags.items():
            paid_ids = (
                set(configs.paid_credit_models_for(entry.models))
                if gate_mode
                else set()
            )
            paid = [model_id for model_id in entry.models if model_id in paid_ids]
            # Only the enforce gate filters. The log gate names what enforce would drop.
            candidates = (
                [model_id for model_id in entry.models if model_id not in paid_ids]
                if gate_mode == "enforce"
                else entry.models
            )
            if paid:
                log.info(
                    "Dropping model tag candidates",
                    feature_setting=feature_setting,
                    tag=tag,
                    model_ids=paid,
                    reason="requires_paid_credits",
                    mode=gate_mode,
                    fell_back_to_default=not candidates,
                )
            if not candidates:
                continue
            # A boundary narrows the pick to the candidates it allows, as for a default pick (pick_default_model).
            # When it allows none, the pick stands, and the run's check of the tag refuses it. With no boundary the
            # pick is as it was.
            allowed = (
                [
                    model_id
                    for model_id in candidates
                    if _allowed_by_boundary(configs, model_id)
                ]
                if model_boundary_ctx.get() is not None
                else candidates
            )
            # The interceptor builds this once per gRPC call, so a tag's model
            # stays stable for the whole flow.
            model_id = random.choice(allowed or candidates)
            try:
                llm_def = configs.get_model(model_id)
                by_tag[tag] = resolve_provider_aware_metadata(
                    llm_def,
                    provider_keys=provider_keys or {},
                    fireworks_api_base_url=fireworks_api_base_url,
                    mock_model_responses=mock_model_responses,
                )
            except ValueError as err:
                log.warning(
                    "Skipping unresolvable model tag",
                    feature_setting=feature_setting,
                    tag=tag,
                    model_id=model_id,
                    error=str(err),
                )

    return by_tag


def _allowed_by_boundary(configs: ModelSelectionConfig, model_id: str) -> bool:
    try:
        return allows_model(configs.get_model(model_id))
    except ValueError:
        return False


def create_model_metadata_by_tag(
    data: dict[str, Any] | None, mock_model_responses: bool = False
) -> ModelMetadataByTag:
    """Create a ModelMetadataByTag from request data, enriching with tag-based model config from YAML.

    If the data contains a ``feature_setting``, looks up ``models_for_tags`` in the YAML config and
    creates ``ModelMetadata`` objects for each tag key.
    """
    if not isinstance(data, dict) or "provider" not in data:
        raise ValueError("Argument error: provider must be present.")

    # Read these before create_model_metadata pops feature_setting from data.
    feature_setting = data.get("feature_setting")
    provider_keys = data.get("provider_keys")
    fireworks_api_base_url = data.get("fireworks_api_base_url", "")

    default_metadata = create_model_metadata(data, mock_model_responses)

    by_tag = build_model_metadata_by_tag(
        feature_setting,
        mock_model_responses,
        provider_keys=provider_keys,
        fireworks_api_base_url=fireworks_api_base_url,
    )

    return ModelMetadataByTag(default=default_metadata, by_tag=by_tag)


def _create_fireworks_metadata(
    data: dict[str, Any], mock_model_responses: bool
) -> FireworksModelMetadata:
    configs = ModelSelectionConfig.instance()
    llm_definition = configs.get_model(data["name"]) if data.get("name") else None

    if not llm_definition:
        raise ValueError(f"No LLM definition found for Fireworks model {data['name']}.")

    # Fireworks models using a router have a separate `identifier` distinct from
    # `model` (e.g. Codestral: model="codestral-2501", identifier=the router path).
    # Models deployed directly (no router indirection) only have `model`, which IS
    # the Fireworks deployment path. Fall back to it so every Fireworks model works
    # without requiring a redundant `identifier` field in models.yml.
    model_identifier = getattr(llm_definition.params, "identifier", None) or getattr(
        llm_definition.params, "model", None
    )

    if not model_identifier and not mock_model_responses:
        raise ValueError(
            f"Fireworks model identifier is missing for model {data['name']}."
        )

    provider_keys = data.get("provider_keys", {})

    return FireworksModelMetadata(
        provider="fireworks_ai",
        name=data["name"],
        endpoint=data.get("fireworks_api_base_url"),
        api_key=provider_keys.get("fireworks_provider_api_key"),
        model_identifier=model_identifier or "",
        using_cache=data.get("using_cache"),
        session_id=data.get("session_id"),
        effort=data.get("effort"),
        llm_definition=llm_definition,
        friendly_name=llm_definition.name,
    )


def _create_mistral_metadata(data: dict[str, Any]) -> ModelMetadata:
    configs = ModelSelectionConfig.instance()
    llm_definition = configs.get_model(data["name"]) if data.get("name") else None

    if not llm_definition:
        raise ValueError(f"No LLM definition found for Mistral model {data['name']}.")

    model = llm_definition.params.model
    if not model:
        raise ValueError(
            f"Mistral model `{data['name']}` is missing `params.model` in models.yml."
        )

    provider_keys = data.get("provider_keys", {})

    return ModelMetadata(
        llm_definition=llm_definition,
        friendly_name=llm_definition.name,
        provider="mistral",
        name=data["name"],
        api_key=provider_keys.get("mistral_api_key"),
        # identifier uses LiteLLM's "provider/model" convention expected by
        # ModelMetadata.to_params
        identifier=f"mistral/{model.removeprefix('mistral/')}",
        effort=data.get("effort"),
    )


def _is_custom_wire_provider(provider: str) -> bool:
    # Imported lazily: ai_gateway.models pulls in this module at package init.
    from ai_gateway.models.base import KindModelProvider

    try:
        return KindModelProvider(provider).is_custom_provider
    except ValueError:
        return True


# Fields copied from a matched models.yml entry onto a self-hosted family entry.
# Never copy `gitlab_identifier` (prompt selection), `params.model` or
# `params.custom_llm_provider` (routing comes from the customer identifier), or
# `prompt_params` (they would override prompt-definition params).
MATCHED_DEFINITION_FIELDS = (
    "max_context_tokens",
    "strip_reasoning",
    "uses_cache_breakpoints",
    "use_model_max_tokens",
)
MATCHED_PARAMS_FIELDS = ("max_tokens", "temperature", "top_p", "top_k")


def _apply_matched_definition(
    configs: ModelSelectionConfig, family: LLMDefinition, identifier: str
) -> LLMDefinition:
    """Copy limits, capabilities, and tuning from the models.yml entry that matches the identifier.

    Returns the family definition without changes when no entry matches.
    """
    matched = configs.find_by_identifier(identifier)
    if matched is None:
        log.info(
            "No models.yml match for self-hosted identifier",
            identifier=identifier,
            family=family.gitlab_identifier,
        )
        return family

    # A params field that the matched entry does not set keeps the family value.
    params_update = {
        field: value
        for field in MATCHED_PARAMS_FIELDS
        if (value := getattr(matched.params, field)) is not None
    }
    # A top-level field is copied only when the matched entry sets it in YAML.
    update: dict[str, Any] = {
        field: getattr(matched, field)
        for field in MATCHED_DEFINITION_FIELDS
        if field in matched.model_fields_set
    }
    update["params"] = family.params.model_copy(update=params_update)

    log.info(
        "Matched self-hosted identifier to models.yml entry",
        identifier=identifier,
        family=family.gitlab_identifier,
        matched=matched.gitlab_identifier,
    )
    return family.model_copy(update=update)


def _create_gitlab_metadata(data: dict[str, Any]) -> ModelMetadata:
    configs = ModelSelectionConfig.instance()

    if data["provider"] == "gitlab" and data.get("identifier"):
        # GitLab clients name a GitLab-managed model by its GitLab identifier only. Ignore a `name` next to it, so the
        # model always comes from models.yml and a client value never becomes the wire model.
        data.pop("name", None)
    elif data.get("name") and not get_config().custom_models.enabled:
        # A gateway without custom models serves GitLab-managed models only, so `name` selects the model. Ignore a raw
        # `identifier` next to it: it is the operator's model on a self-hosted gateway, and would otherwise become the
        # wire model of a GitLab-managed one.
        data.pop("identifier", None)

    if name := data.get("name"):
        llm_definition = configs.get_model(name)
        # Self-hosted requests send `name` (the family) with the operator's `identifier`. A `gitlab` request sends a
        # bare `name` only when the Duo Workflow Service resume replays a checkpointed model.
        if identifier := data.get("identifier"):
            llm_definition = _apply_matched_definition(
                configs, llm_definition, identifier
            )
    else:
        # When there's no name it means we're in presence of a GitLab-provider metadata, which may pass a
        # "feature_setting" or "identifier" to deduce the model from them. These values are not expected in the rest
        # of the code (and in the case of `identifier`, it has a different purpose that non-gitlab identifiers), so
        # we pop them before any comparisons.
        feature_setting = data.pop("feature_setting", None)
        identifier = data.pop("identifier", None)

        if identifier:
            named = configs.get_model(identifier)
            llm_definition = route_named_model(named, feature_setting)
            if llm_definition is not named:
                data["effort"] = rerouted_effort(llm_definition, data.get("effort"))
        elif feature_setting:
            llm_definition = configs.get_model_for_feature(feature_setting)
            if model_boundary_ctx.get() is not None:
                # The boundary may have picked another default, whose variant may not offer the level.
                data["effort"] = rerouted_effort(llm_definition, data.get("effort"))
        else:
            raise ValueError(
                "Argument error: either identifier or feature_setting must be present."
            )

        data["name"] = llm_definition.gitlab_identifier

    return ModelMetadata(
        llm_definition=llm_definition,
        friendly_name=llm_definition.name,
        is_custom_model=_is_custom_wire_provider(data["provider"]),
        **data,
    )


def resolve_provider_aware_metadata(
    llm_def: LLMDefinition,
    provider_keys: Dict[str, Any],
    fireworks_api_base_url: str,
    mock_model_responses: bool = False,
    session_id: Optional[str] = None,
    using_cache: Optional[bool] = None,
    effort: Optional[str] = None,
) -> TypeModelMetadata:
    """Build metadata for an already-resolved LLM definition, dispatching by its actual provider.

    Shared by every caller that resolves a model server-side (default model or a ``model_tags``
    entry) so Fireworks-/Mistral-backed models always get their provider key injected, instead of
    each caller re-implementing (and potentially forgetting) the same provider check.
    """
    custom_llm_provider = getattr(llm_def.params, "custom_llm_provider", None)

    if custom_llm_provider == "fireworks_ai":
        return _create_fireworks_metadata(
            {
                "name": llm_def.gitlab_identifier,
                "fireworks_api_base_url": fireworks_api_base_url,
                "provider_keys": provider_keys,
                "session_id": session_id,
                "using_cache": using_cache,
                "effort": effort,
            },
            mock_model_responses,
        )

    if custom_llm_provider == "mistral":
        return _create_mistral_metadata(
            {
                "name": llm_def.gitlab_identifier,
                "provider_keys": provider_keys,
                "effort": effort,
            }
        )

    return ModelMetadata(
        llm_definition=llm_def,
        friendly_name=llm_def.name,
        provider="gitlab",
        name=llm_def.gitlab_identifier,
        effort=effort,
    )


def create_model_metadata(
    data: dict[str, Any] | None, mock_model_responses: bool = False
) -> TypeModelMetadata:
    if not isinstance(data, dict) or "provider" not in data:
        raise ValueError("Argument error: provider must be present.")

    if data.get("iam_role") and not get_config().custom_models.enabled:
        raise IamRoleNotAllowedError()

    drop_default_model_ref(data)
    configs = ModelSelectionConfig.instance()
    data.pop("is_custom_model", None)
    provider = data["provider"]

    if provider == "amazon_q":
        llm_definition = configs.get_model("amazon_q")
        return AmazonQModelMetadata(
            llm_definition=llm_definition,
            friendly_name=llm_definition.name,
            **data,
        )

    if provider == "fireworks_ai":
        return _create_fireworks_metadata(data, mock_model_responses)
    if provider == "mistral":
        return _create_mistral_metadata(data)

    return _create_gitlab_metadata(data)


def build_default_code_completions_metadata(
    fireworks_api_base_url: str,
    model_keys: Dict[str, Any],
    user: StarletteUser,
    using_cache: bool = True,
    mock_model_responses: bool = False,
) -> TypeModelMetadata:
    """Build the default model_metadata for ``code_completions``.

    Args:
        fireworks_api_base_url: The Fireworks API base URL from operator configuration.
        model_keys: Provider key mapping (e.g. ``{"fireworks_provider_api_key": "..."}``) used to
            extract the Fireworks API key.
        user: The authenticated Starlette user; ``global_user_id`` is used as the Fireworks session ID.
        using_cache: Whether prompt caching is enabled for this request. Defaults to ``True``.
        mock_model_responses: When ``True``, allows an empty model identifier for local testing.

    Returns:
        Metadata for the picked default model. Fireworks- and Mistral-backed models carry their
        provider key and endpoint; any other model returns generic ``gitlab`` metadata.
    """
    llm_def = ModelSelectionConfig.instance().get_model_for_feature("code_completions")

    return resolve_provider_aware_metadata(
        llm_def,
        provider_keys=model_keys,
        fireworks_api_base_url=fireworks_api_base_url,
        mock_model_responses=mock_model_responses,
        session_id=user.global_user_id,
        using_cache=using_cache,
    )


def build_fallback_code_completions_metadata(
    model_metadata: TypeModelMetadata,
    fireworks_api_base_url: str,
    model_keys: Dict[str, Any],
    user: StarletteUser,
    using_cache: bool = True,
    mock_model_responses: bool = False,
) -> Optional[TypeModelMetadata]:
    """Draw another weighted ``code_completions`` default to serve a request after a rate limit error.

    A Fireworks primary gets no fallback: Fireworks retries its own rate limits for up to two minutes before the error
    reaches the gateway.
    """
    primary_provider = getattr(
        model_metadata.llm_definition.params, "custom_llm_provider", None
    )
    if primary_provider == "fireworks_ai":
        return None

    configs = ModelSelectionConfig.instance()
    completions = configs.get_resolved_unit_primitive_config_map()["code_completions"]
    identifiers = completions.default_model_identifiers
    weights = completions.default_model_weights or [1.0] * len(identifiers)
    bounded = model_boundary_ctx.get() is not None
    candidates = {
        identifier: weight
        for identifier, weight in zip(identifiers, weights)
        if weight > 0
        and identifier != model_metadata.name
        and (not bounded or allows_model(configs.get_model(identifier)))
    }
    if not candidates:
        return None

    chosen = random.choices(list(candidates), weights=list(candidates.values()), k=1)[0]

    return resolve_provider_aware_metadata(
        configs.get_model(chosen),
        provider_keys=model_keys,
        fireworks_api_base_url=fireworks_api_base_url,
        mock_model_responses=mock_model_responses,
        session_id=user.global_user_id,
        using_cache=using_cache,
    )


def build_default_feature_setting_metadata(
    feature_setting: Optional[str],
    model_keys: Dict[str, Any],
    fireworks_api_base_url: str,
    identifier: Optional[str] = None,
    user: Optional[StarletteUser] = None,
    mock_model_responses: bool = False,
    effort: Optional[str] = None,
) -> TypeModelMetadata:
    """Build default metadata for a gitlab-provider request, injecting server-side provider configuration when the
    resolved model is Fireworks- or Mistral-backed.

    Resolution precedence:
    1. ``identifier``: the user's explicit model selection (dropdown).
    2. ``feature_setting``: YAML default for the feature.

    ``effort`` is the user's reasoning effort level, passed through as sent.

    Dispatches directly to the typed metadata creators based on
    ``llm_def.params.custom_llm_provider`` so the provider decision is made exactly once.
    """
    configs = ModelSelectionConfig.instance()

    if identifier:
        llm_def = configs.get_model(identifier)
    elif feature_setting:
        llm_def = configs.get_model_for_feature(feature_setting)
        if model_boundary_ctx.get() is not None:
            # The boundary may have picked another default, whose variant may not offer the level.
            effort = rerouted_effort(llm_def, effort)
    else:
        raise ValueError("Either identifier or feature_setting must be provided.")

    return resolve_provider_aware_metadata(
        llm_def,
        provider_keys=model_keys,
        fireworks_api_base_url=fireworks_api_base_url,
        mock_model_responses=mock_model_responses,
        session_id=user.global_user_id if user else None,
        effort=effort,
    )


_COMPLETION_CONTEXT_CAPPED_PROVIDERS = frozenset({"fireworks_ai", "vertex_ai"})
_COMPLETION_CONTEXT_MAX_PERCENT = 0.3


def completion_context_max_percent_for_model_metadata(
    model_metadata: TypeModelMetadata,
) -> Optional[float]:
    """Return the completion context cap (0.3) for Fireworks/Vertex models, otherwise None (use the engine default).

    Bounds the amount of context sent for these models so latency and cost stay in check.
    """
    custom_llm_provider = getattr(
        model_metadata.llm_definition.params, "custom_llm_provider", None
    )

    if custom_llm_provider in _COMPLETION_CONTEXT_CAPPED_PROVIDERS:
        return _COMPLETION_CONTEXT_MAX_PERCENT

    return None
