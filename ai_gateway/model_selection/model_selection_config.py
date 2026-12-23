import functools
import operator
import random
import re
import threading
from itertools import chain
from pathlib import Path
from typing import Annotated, Any, Callable, Iterable, Literal, Optional, TypeVar, cast

import structlog
import yaml
from gitlab_cloud_connector import GitLabUnitPrimitive
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from ai_gateway.catalog import (
    CatalogDocuments,
    CatalogProvider,
    FileCatalogProvider,
    catalog_provider_from_config,
)
from ai_gateway.catalog.metrics import record_catalog_version
from ai_gateway.config import (
    ModelReleaseFeatureAttachment,
    ModelReleasesPayload,
    get_config,
)
from ai_gateway.model_selection.identifier_matching import (
    MatchKey,
    normalize_identifier,
)
from ai_gateway.model_selection.keyword_bm25 import KeywordBM25
from ai_gateway.model_selection.models import (
    BaseModelParams,
    ChatAmazonQParams,
    ChatAnthropicParams,
    ChatGoogleGenAIParams,
    ChatLiteLLMParams,
    ChatOpenAIParams,
    CompletionLiteLLMParams,
    EmbeddingLiteLLMParams,
    ModelClassProvider,
)
from ai_gateway.model_selection.types import (
    EFFORT_LEVELS,
    DefaultModelEntry,
    DeprecationInfo,
    DevConfig,
    EffortLevel,
    FeatureDeprecatedModel,
)
from lib.context.model import (
    model_boundary_ctx,
    paid_credit_models_allowed_ctx,
    restricted_access_ctx,
)
from lib.feature_flags import FeatureFlag, is_feature_enabled
from lib.jwt.model_boundary import MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED

log = structlog.stdlib.get_logger(__name__)


class RestrictedModelAccessError(Exception):
    """A restricted model was requested outside the flows it is restricted to.

    Deliberately not a ``ValueError``: callers that catch ``ValueError`` fall back to
    another model silently, and a denial must never be swallowed that way.
    """

    def __init__(self, message: str = "Model not available for this flow") -> None:
        super().__init__(message)


class PaidCreditsModelAccessError(RestrictedModelAccessError):
    """A model marked requires_paid_credits was requested by a trial without purchased credits.

    A RestrictedModelAccessError, so every handler that reports a restricted model denial reports this one the same way.
    """

    def __init__(self) -> None:
        super().__init__("Model requires purchased GitLab Credits")


def _safe_error_details(exc: Exception) -> list[dict]:
    """Build error details safe to log — no input values, only field paths and error types."""
    if isinstance(exc, ValidationError):
        return [
            {
                "loc": ".".join(str(p) for p in e["loc"]),
                "type": e["type"],
                "msg": e["msg"],
            }
            for e in exc.errors()
        ]
    return [{"type": type(exc).__name__, "msg": str(exc)}]


def _partition_known(ids: list[str], known: set[str]) -> tuple[list[str], list[str]]:
    """Split ids into (known, unknown) without mutating the input."""
    valid = [m for m in ids if m in known]
    dropped = [m for m in ids if m not in known]
    return valid, dropped


BASE_PATH = Path(__file__).parent
MODELS_CONFIG_PATH = BASE_PATH / "models.yml"
UNIT_PRIMITIVE_CONFIG_PATH = BASE_PATH / "unit_primitives.yml"
MODEL_RESTRICTIONS_CONFIG_PATH = BASE_PATH / "model_restrictions.yml"
MODEL_PROVENANCE_CONFIG_PATH = BASE_PATH / "model_provenance.yml"

# These `family` tags pick the completion prompt format, which depends on the provider's endpoint
# (text on Vertex, FIM on Fireworks), not on the model, so variants of one base model may differ on them.
_PROVIDER_FORMAT_FAMILY_TAGS = frozenset({"completion_text", "completion_fim"})

# These entries' `family` lists differ from their siblings' in models.yml, and fixing that changes which prompt folder
# they resolve, so it is left to a models.yml change. Remove an entry once its list matches: a test fails when it does.
_FAMILY_CHECK_EXEMPT_IDENTIFIERS = frozenset({"gpt_5_1_alias"})

# The `flows` map of unit_primitives.yml: the name of each flow, without its version, and its features.
_FLOW_FEATURES_ADAPTER = TypeAdapter(dict[str, list[str]])


class PromptParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stop: list[str] | None = None
    # NOTE: In langchain, some providers accept the timeout when initializing the client. However, support
    # and naming is inconsistent between them. Therefore, we bind the timeout to the prompt instead.
    # See https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/1035#note_2020952732 # pylint: disable=line-too-long
    timeout: float | None = None
    vertex_location: str | None = None
    cache_control_injection_points: list[dict] | None = None
    # Bedrock expects the inference profile / model ARN to be passed at
    # invocation time via model_id, not at client initialization.
    # See https://docs.litellm.ai/docs/providers/bedrock#set-via-model_id
    model_id: str | None = None

    # Anthropic-only params, stripped for other providers in Prompt.__init__
    # (see ANTHROPIC_ONLY_MODEL_KWARGS in ai_gateway/prompts/base.py).
    context_management: dict | None = None
    thinking: dict[str, Any] | None = None
    output_config: dict[str, Any] | None = None


class ModelProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    developer: str = Field(min_length=1)
    developer_country: str = Field(pattern=r"^[A-Z]{2}$")
    family: str = Field(min_length=1)


# A display name for every developer country in model_provenance.yml, for the model boundary's refusals.
# validate() fails on a country with no name here.
DEVELOPER_COUNTRY_NAMES: dict[str, str] = {
    "CN": "China",
    "FR": "France",
    "US": "United States",
}

# `/v1/models/definitions` lists `__default__<feature_setting>` as the default model of a feature with more than one
# default model. It is not a model in models.yml: it stands for the feature's load-balanced default.
DEFAULT_MODEL_REF_PREFIX = "__default__"


class BaseLLMDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    gitlab_identifier: str
    base_model: Optional[str] = None
    prompt_params: PromptParams = PromptParams()
    max_context_tokens: int
    provider: Optional[str] = None
    description: str | None = None
    cost_indicator: Literal["$", "$$", "$$$", "$$$$"] | None = None
    params: BaseModelParams
    family: list[str] = []
    tags: list[str] = Field(
        default_factory=list,
        description="Semantic tags for this model (e.g. 'small', 'large', 'reasoning'). Used as metadata; resolution is driven by models_for_tags in unit_primitives.yml.",
    )
    deprecation: Optional[DeprecationInfo] = None
    proxy_provider: str | Annotated[list[StrictStr], Field(strict=True)] | None = None
    # Claude 4.6+ rejects requests ending with an assistant turn (prefill).
    # Opt in by setting to true for models that still accept prefill.
    supports_assistant_prefill: bool = False
    # Some reasoning models (e.g. Qwen) leak <think>...</think> reasoning into responses.
    # When true, the ReAct parser strips that block before it reaches the user.
    strip_reasoning: bool = False
    # Whether this deployment accepts image input; absent means ask litellm's registry.
    # Set per deployment, with a dated comment naming the evidence.
    supports_vision: Optional[bool] = None
    # Claude caches the prompt up to explicit breakpoints placed on messages, so it gets the static security policy as
    # its own system message, where the breakpoint goes. All other models get one merged system message.
    uses_cache_breakpoints: bool = False
    # Default deny: a model requires purchased GitLab credits unless it sets this to
    # false. Clients show a "Requires paid credits" indicator and block chat input.
    requires_paid_credits: bool = True
    # Some models return an empty 404 on streaming requests when max_tokens is at the
    # model's max. Opt in to use this model's max_tokens from models.yml
    use_model_max_tokens: bool = False
    # Reasoning effort levels a user may pick for this model, in ascending order.
    # Empty means the picker offers no effort choice for it.
    effort_levels: list[EffortLevel] = Field(default_factory=list)

    # The boundary note reads the set-aside value as a catalog ref unless it is the reserved one, so no model, including
    # a release injected at runtime, may be named that.
    @field_validator("gitlab_identifier")
    @classmethod
    def _not_the_reserved_set_aside_value(cls, identifier: str) -> str:
        if identifier == MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED:
            raise ValueError(
                f"gitlab_identifier {identifier!r} is reserved for the model boundary's self-hosted set-aside value"
            )
        return identifier

    @field_validator("effort_levels")
    @classmethod
    def _effort_levels_ascending_and_unique(
        cls, levels: list[EffortLevel]
    ) -> list[EffortLevel]:
        ranks = [EFFORT_LEVELS.index(level) for level in levels]
        if ranks != sorted(set(ranks)):
            raise ValueError(
                f"effort_levels must be unique and ascending, in the order {list(EFFORT_LEVELS)}"
            )
        return levels

    def supports_proxy_provider(self, provider: str) -> bool:
        """Return whether this definition is available through a proxy protocol."""
        if isinstance(self.proxy_provider, list):
            return provider in self.proxy_provider

        return self.proxy_provider == provider


class ChatLiteLLMDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.LITE_LLM] = (
        ModelClassProvider.LITE_LLM
    )
    params: ChatLiteLLMParams = ChatLiteLLMParams()


class ChatAnthropicDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.ANTHROPIC] = (
        ModelClassProvider.ANTHROPIC
    )
    params: ChatAnthropicParams = ChatAnthropicParams()


class ChatAmazonQDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.AMAZON_Q] = (
        ModelClassProvider.AMAZON_Q
    )
    params: ChatAmazonQParams = ChatAmazonQParams()


class ChatOpenAIDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.OPENAI] = ModelClassProvider.OPENAI
    params: ChatOpenAIParams = ChatOpenAIParams()


class ChatGoogleGenAIDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.GOOGLE_GENAI] = (
        ModelClassProvider.GOOGLE_GENAI
    )
    params: ChatGoogleGenAIParams = ChatGoogleGenAIParams()


class CompletionLiteLLMDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.LITE_LLM_COMPLETION] = (
        ModelClassProvider.LITE_LLM_COMPLETION
    )
    params: CompletionLiteLLMParams


class EmbeddingLiteLLMDefinition(BaseLLMDefinition):
    model_class_provider: Literal[ModelClassProvider.LITE_LLM_EMBEDDING] = (
        ModelClassProvider.LITE_LLM_EMBEDDING
    )
    params: EmbeddingLiteLLMParams


LLMDefinition = Annotated[
    ChatLiteLLMDefinition
    | ChatAnthropicDefinition
    | ChatAmazonQDefinition
    | ChatOpenAIDefinition
    | ChatGoogleGenAIDefinition
    | CompletionLiteLLMDefinition
    | EmbeddingLiteLLMDefinition,
    Field(discriminator="model_class_provider"),
]


def normalize_model_name(name: str) -> str:
    """A proxy model name in the catalog's spelling: every character but ASCII letters and digits becomes "_"."""
    return re.sub(r"[^a-zA-Z0-9]", "_", name)


def base_model_of(definition: LLMDefinition) -> str:
    """The base model a catalog entry is a variant of: its ``base_model``, or its own identifier when it has none."""
    return definition.base_model or definition.gitlab_identifier


_MODEL_CLASS_MATCH_PROVIDERS: dict[ModelClassProvider, str] = {
    ModelClassProvider.ANTHROPIC: "anthropic",
    ModelClassProvider.GOOGLE_GENAI: "vertex_ai",
    ModelClassProvider.OPENAI: "openai",
}


def _match_identifier(definition: LLMDefinition) -> Optional[str]:
    """Return the self-hosted style identifier (``<provider>/<model>``) for a definition.

    The provider comes from the model class when it calls one provider directly (see
    ``_MODEL_CLASS_MATCH_PROVIDERS``), else from ``params.custom_llm_provider``.
    """
    provider = _MODEL_CLASS_MATCH_PROVIDERS.get(
        definition.model_class_provider
    ) or getattr(definition.params, "custom_llm_provider", None)

    model = definition.params.model
    if not provider or not model:
        return None

    # Bedrock entries include the provider in `params.model`, Vertex entries do not.
    return f"{provider}/{model.removeprefix(f'{provider}/')}"


def _definition_matches(
    llm_def: LLMDefinition, ids: set[str], model_strings: list[str]
) -> bool:
    """Whether ``ids`` or ``model_strings`` name ``llm_def``; see restricted_flows_for."""
    if llm_def.gitlab_identifier in ids:
        return True
    model = (llm_def.params.model or "").lower()
    return bool(model) and any(
        re.search(rf"(?:^|[/.:@]){re.escape(model)}(?=$|[@:_-])", m)
        for m in model_strings
    )


def _build_match_index(
    definitions: Iterable[LLMDefinition],
) -> dict[MatchKey, LLMDefinition]:
    index: dict[MatchKey, LLMDefinition] = {}
    for definition in definitions:
        identifier = _match_identifier(definition)
        key = normalize_identifier(identifier) if identifier else None
        if key:
            # When two definitions give the same key, the first one wins.
            index.setdefault(key, definition)
    return index


class ModelRestriction(BaseModel):
    """A model usable only by the given feature settings; see model_restrictions.yml.

    ``feature_settings`` are feature setting names; for a flow, that is its flow config id
    (e.g. "bl_security"). The model is usable only by a request authorized for one of
    them (restricted_access_ctx) and is denied everywhere else; see
    ensure_restricted_model_access.
    """

    model_config = ConfigDict(extra="forbid")

    identifier: str
    feature_settings: list[str]


class ModelTagEntry(BaseModel):
    """Which models serve a tag, and the goal keywords that select it.

    `small: <id>` and `small: {models: [<id>], keywords: [...]}` build the same object.
    """

    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(min_length=1)
    keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_model_id(cls, data: Any) -> Any:
        """Wrap the `tag: model_id` spelling into `{"models": [model_id]}`."""
        if isinstance(data, str):
            return {"models": [data]}
        return data


class UnitPrimitiveConfig(BaseModel):
    feature_setting: str
    unit_primitives: list[GitLabUnitPrimitive]
    default_models: list[DefaultModelEntry] = Field(min_length=1)
    models_for_tags: dict[str, ModelTagEntry] = Field(default_factory=dict)
    selectable_models: list[str] = Field(default_factory=list)
    beta_models: list[str] = Field(default_factory=list)
    deprecated_models: list[FeatureDeprecatedModel] = Field(default_factory=list)
    dev: DevConfig | None = None

    @field_validator("default_models", mode="before")
    @classmethod
    def coerce_default_models(cls, v: Any) -> Any:
        """Coerce plain strings in default_models to DefaultModelEntry dicts."""
        if not isinstance(v, list):
            return v

        return [
            {"identifier": entry} if isinstance(entry, str) else entry for entry in v
        ]

    @model_validator(mode="after")
    def validate_weights_all_or_none(self) -> "UnitPrimitiveConfig":
        """Weights must be specified for all entries or for no entries."""
        weights = [entry.weight for entry in self.default_models]
        has_weight = [w is not None for w in weights]
        if any(has_weight) and not all(has_weight):
            missing = [
                self.default_models[i].identifier
                for i, present in enumerate(has_weight)
                if not present
            ]
            raise ValueError(
                f"Feature '{self.feature_setting}': weight must be specified for all "
                f"default_models entries or none. Missing weight for: {missing}"
            )
        if all(has_weight) and sum(w for w in weights if w is not None) <= 0:
            raise ValueError(
                f"Feature '{self.feature_setting}': at least one default_models weight must be above 0"
            )
        return self

    @property
    def default_model_identifiers(self) -> list[str]:
        """Return the list of model identifiers from default_models."""
        return [entry.identifier for entry in self.default_models]

    @property
    def default_model_weights(self) -> list[float] | None:
        """Return weights if all entries have weights, otherwise None."""
        weights = [entry.weight for entry in self.default_models]
        if all(w is not None for w in weights):
            return weights  # type: ignore[return-value]
        return None

    @property
    def catalog_default_ref(self) -> str:
        """The default as ``/v1/models/definitions`` reports it: the model, or the pseudo-model of a pool."""
        identifiers = self.default_model_identifiers
        if len(identifiers) > 1:
            return f"{DEFAULT_MODEL_REF_PREFIX}{self.feature_setting}"
        return identifiers[0]

    @property
    def non_dev_model_identifiers(self) -> frozenset[str]:
        """Return the model identifiers the feature serves to anyone: its default, selectable, beta and tag models.

        A model listed only in ``dev.selectable_models`` is left out: it runs only for a GitLab team member who picks
        it.
        """
        return frozenset(
            chain(
                self.default_model_identifiers,
                self.selectable_models,
                self.beta_models,
                (
                    model_id
                    for entry in self.models_for_tags.values()
                    for model_id in entry.models
                ),
            )
        )

    @property
    def allowed_model_identifiers(self) -> frozenset[str]:
        """Return every model identifier the feature may serve: its default, selectable, beta, dev and tag models."""
        return self.non_dev_model_identifiers | frozenset(
            self.dev.selectable_models if self.dev else []
        )


def shipped_catalog_paths() -> tuple[Path, Path, Path]:
    """Return the paths of the catalog files shipped in the image, in single-file catalog order."""
    return (
        MODELS_CONFIG_PATH,
        UNIT_PRIMITIVE_CONFIG_PATH,
        MODEL_RESTRICTIONS_CONFIG_PATH,
    )


def shipped_catalog_provider() -> FileCatalogProvider:
    """Return the provider for the catalog files shipped in the image."""
    return FileCatalogProvider(*shipped_catalog_paths())


class _CatalogSnapshot:
    """Everything ModelSelectionConfig derives from one catalog version.

    A snapshot is built in full before it is published and is not changed afterwards: a new catalog version replaces
    the whole snapshot. Only the match indexes are filled in lazily; building one twice in a race gives the same
    result.
    """

    def __init__(
        self,
        version: str,
        llm_definitions: dict[str, LLMDefinition],
        unit_primitive_configs: dict[str, UnitPrimitiveConfig],
        flow_features: dict[str, tuple[str, ...]],
        model_restrictions: list[ModelRestriction],
    ) -> None:
        self.version = version
        self.llm_definitions = llm_definitions
        self.unit_primitive_configs = unit_primitive_configs
        self.flow_features = flow_features
        self.model_restrictions = model_restrictions
        self.match_index: Optional[dict[MatchKey, LLMDefinition]] = None
        self.resolved_match_index: Optional[dict[MatchKey, LLMDefinition]] = None


_Method = TypeVar("_Method", bound=Callable[..., Any])


def _one_snapshot(method: _Method) -> _Method:
    """Run a method that reads the catalog several times against one snapshot.

    Without this, a catalog swapped in halfway through could give it, for example, the feature lists of one version and
    the model definitions of the next.
    """

    @functools.wraps(method)
    def wrapper(self: "ModelSelectionConfig", *args: Any, **kwargs: Any) -> Any:
        if self._pinned:
            return method(self, *args, **kwargs)
        return method(self._pinned_to(self._current()), *args, **kwargs)

    return cast(_Method, wrapper)


_Result = TypeVar("_Result")


def _strictest_of_rollout_catalogs(
    combine: Callable[[_Result, _Result], _Result],
) -> Callable[[Callable[..., _Result]], Callable[..., _Result]]:
    """Run an access check against both catalogs during a feature flag rollout, and combine the results.

    During a rollout, ``FeatureFlag.AI_MODEL_CATALOG`` picks the catalog per request, and that flag comes from a
    request header. Checks that deny access read both catalogs instead, so the flag cannot pick a weaker one:
    ``combine`` keeps the stricter of the two results. Outside a rollout, the check reads one snapshot, as with
    ``_one_snapshot``.
    """

    def decorator(method: Callable[..., _Result]) -> Callable[..., _Result]:
        @functools.wraps(method)
        def wrapper(self: "ModelSelectionConfig", *args: Any, **kwargs: Any) -> _Result:
            if self._pinned:
                return method(self, *args, **kwargs)
            return functools.reduce(
                combine,
                (
                    method(self._pinned_to(snapshot), *args, **kwargs)
                    for snapshot in self._access_check_snapshots()
                ),
            )

        return wrapper

    return decorator


def _intersect_allowed_flows(
    first: Optional[frozenset[str]], second: Optional[frozenset[str]]
) -> Optional[frozenset[str]]:
    """Combine two ``restricted_flows_for`` results: restricted if either restricts, to flows both allow."""
    if first is None:
        return second
    if second is None:
        return first
    return first & second


def _union_sorted(first: list[str], second: list[str]) -> list[str]:
    return sorted({*first, *second})


def _provenance_entry(base_model: str, data: Any) -> ModelProvenance:
    """One ``model_provenance.yml`` entry, or an error that names its base model."""
    try:
        return ModelProvenance(**data)
    except (TypeError, ValidationError) as error:
        raise ValueError(
            f"model_provenance.yml: the entry for '{base_model}' is invalid: {error}"
        ) from error


class ModelSelectionConfig:
    _instance: Optional["ModelSelectionConfig"] = None

    def __init__(
        self,
        default_models_override: dict[str, list[str]],
        model_params_override: dict[str, dict] | None = None,
        prompt_params_override: dict[str, dict] | None = None,
        model_releases: Optional[str] = None,
        models_for_tags_override: dict[str, dict[str, str]] | None = None,
        catalog_provider: Optional[CatalogProvider] = None,
        rollout_fallback_provider: Optional[CatalogProvider] = None,
    ) -> None:
        """Create a model selection config.

        Args:
            catalog_provider: Where the catalog is read from. Defaults to the files shipped in the image.
            rollout_fallback_provider: For a feature flag rollout of ``catalog_provider``: the catalog for every
                request without ``FeatureFlag.AI_MODEL_CATALOG``, and for any use outside a request.
        """
        self._catalog_provider: CatalogProvider = (
            catalog_provider or shipped_catalog_provider()
        )
        self._rollout_fallback_provider = rollout_fallback_provider
        # Replaced as a whole, never changed in place; see _CatalogSnapshot.
        self._snapshot: Optional[_CatalogSnapshot] = None
        self._rollout_fallback_snapshot: Optional[_CatalogSnapshot] = None
        self._snapshot_lock = threading.Lock()
        # True on a view from _pinned_to, which always reads the same snapshot.
        self._pinned = False
        self._model_provenance: Optional[dict[str, ModelProvenance]] = None
        self._default_models_override: dict[str, list[str]] = default_models_override
        self._models_for_tags_override: dict[str, dict[str, str]] = (
            models_for_tags_override or {}
        )
        self._model_params_override: dict[str, dict] = model_params_override or {}
        self._prompt_params_override: dict[str, dict] = prompt_params_override or {}
        self._env_llm_definitions: dict[str, LLMDefinition] = {}
        self._env_feature_attachments: dict[str, ModelReleaseFeatureAttachment] = {}
        if model_releases:
            self._load_env_releases(model_releases)

    @classmethod
    def instance(cls) -> "ModelSelectionConfig":
        """Get the singleton instance of ModelSelectionConfig.

        Returns:
            The singleton ModelSelectionConfig instance.
        """
        if cls._instance is None:
            cfg = get_config()
            model_releases = cfg.model_selection.model_releases
            catalog = cfg.model_selection.catalog
            rollout = catalog.feature_flag_rollout and catalog.storage != "file"
            cls._instance = cls(
                default_models_override=cfg.model_selection.default_models,
                model_params_override=cfg.model_selection.model_params,
                prompt_params_override=cfg.model_selection.prompt_params,
                model_releases=(
                    model_releases.get_secret_value() if model_releases else None
                ),
                models_for_tags_override=cfg.model_selection.models_for_tags,
                catalog_provider=catalog_provider_from_config(
                    catalog, shipped_catalog_provider()
                ),
                rollout_fallback_provider=(
                    shipped_catalog_provider() if rollout else None
                ),
            )
        return cls._instance

    @property
    def catalog_storage(self) -> str:
        """The storage the catalog is read from (``file`` or ``env``)."""
        return self._catalog_provider.storage

    @property
    def catalog_version(self) -> str:
        """The version of the catalog in use, loading it first if needed."""
        return self._current().version

    def _current(self) -> _CatalogSnapshot:
        """Return the snapshot for the current request, loading the catalog on first use.

        During a feature flag rollout, that is the configured catalog only with ``FeatureFlag.AI_MODEL_CATALOG``.
        """
        if self._pinned:
            return cast(_CatalogSnapshot, self._snapshot)
        if self._rollout_fallback_provider is not None and not is_feature_enabled(
            FeatureFlag.AI_MODEL_CATALOG
        ):
            return self._rollout_fallback_current(self._rollout_fallback_provider)
        return self._configured_current()

    def _access_check_snapshots(self) -> list[_CatalogSnapshot]:
        """Return the snapshots an access check reads: both catalogs during a rollout, else the current one."""
        if self._rollout_fallback_provider is None:
            return [self._current()]
        return [
            self._configured_current(),
            self._rollout_fallback_current(self._rollout_fallback_provider),
        ]

    def _configured_current(self) -> _CatalogSnapshot:
        """Return the snapshot of the configured catalog, loading it on first use."""
        snapshot = self._snapshot
        if snapshot is not None:
            return snapshot
        with self._snapshot_lock:
            if self._snapshot is None:
                self._snapshot = self._load_snapshot(self._catalog_provider)
            return self._snapshot

    def _rollout_fallback_current(self, provider: CatalogProvider) -> _CatalogSnapshot:
        snapshot = self._rollout_fallback_snapshot
        if snapshot is not None:
            return snapshot
        with self._snapshot_lock:
            if self._rollout_fallback_snapshot is None:
                self._rollout_fallback_snapshot = self._load_snapshot(provider)
            return self._rollout_fallback_snapshot

    def _load_snapshot(self, provider: CatalogProvider) -> _CatalogSnapshot:
        """Load and build a snapshot that goes into use right away."""
        snapshot = self._build_snapshot(provider.load())
        record_catalog_version(provider.storage, snapshot.version)
        return snapshot

    def load_at_startup(self) -> None:
        """Load and check a catalog that is not shipped in the image, before the service takes traffic.

        With storage ``env``, this loads the catalog and runs validate() on it, with the env overrides
        applied. A failure raises, so the process does not start: the deployment stops, and the previous revision
        keeps serving. During a feature flag rollout, it also loads the shipped files. With storage ``file``, the
        catalog keeps loading on first use; this repository's CI checks the shipped files.
        """
        if self._catalog_provider.storage == "file":
            return
        self.refresh(validate=True)
        if self._rollout_fallback_provider is not None:
            self._rollout_fallback_current(self._rollout_fallback_provider)

    def _apply_env_overrides(self, model_data: dict[str, Any]) -> dict[str, Any]:
        """Merge the `model_params` and `prompt_params` env overrides into a raw model entry.

        Catalog entries and env-injected releases both go through this, so a release that shadows a catalog entry keeps
        the credentials and settings that the operator set for its identifier.
        """
        identifier = model_data.get("gitlab_identifier")
        for key, overrides in (
            ("params", self._model_params_override),
            ("prompt_params", self._prompt_params_override),
        ):
            if identifier in overrides:
                model_data = {
                    **model_data,
                    key: {**model_data.get(key, {}), **overrides[identifier]},
                }
        return model_data

    def _build_snapshot(self, documents: CatalogDocuments) -> _CatalogSnapshot:
        """Validate one catalog version and apply the env overrides to it.

        Raises:
            ValidationError: If an entry does not match its model.
            KeyError: If a required key is missing.
        """
        llm_definitions: dict[str, LLMDefinition] = {}
        for model_data in documents.models["models"]:
            identifier = model_data["gitlab_identifier"]
            model_data = self._apply_env_overrides(model_data)
            llm_definitions[identifier] = TypeAdapter(LLMDefinition).validate_python(
                model_data
            )

        unit_primitive_configs = {
            data["feature_setting"]: UnitPrimitiveConfig(**data)
            for data in documents.unit_primitives["configurable_unit_primitives"]
        }
        for feature_setting, models in self._default_models_override.items():
            if feature_setting in unit_primitive_configs:
                unit_primitive_configs[feature_setting].default_models = [
                    DefaultModelEntry(identifier=m) for m in models
                ]

        wildcard_tags = self._models_for_tags_override.get("*")
        if wildcard_tags is not None:
            for config in unit_primitive_configs.values():
                config.models_for_tags = self._build_tag_entries(wildcard_tags)

        for feature_setting, tags in self._models_for_tags_override.items():
            if feature_setting in unit_primitive_configs:
                unit_primitive_configs[
                    feature_setting
                ].models_for_tags = self._build_tag_entries(tags)

        flows = _FLOW_FEATURES_ADAPTER.validate_python(
            documents.unit_primitives.get("flows") or {}
        )

        model_restrictions = [
            ModelRestriction(**data)
            for data in documents.model_restrictions.get("restricted_models") or []
        ]

        return _CatalogSnapshot(
            version=documents.version,
            llm_definitions=llm_definitions,
            unit_primitive_configs=unit_primitive_configs,
            flow_features={flow: tuple(features) for flow, features in flows.items()},
            model_restrictions=model_restrictions,
        )

    def _pinned_to(self, snapshot: _CatalogSnapshot) -> "ModelSelectionConfig":
        """Return a view of this config that reads only ``snapshot``.

        The view shares everything else with this config: the overrides, the env-injected releases and any method
        replaced on the instance.
        """
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view._snapshot = snapshot
        view._pinned = True
        return view

    def get_llm_definitions(self) -> dict[str, LLMDefinition]:
        return self._current().llm_definitions

    def _load_env_releases(self, model_releases: str) -> None:
        try:
            payload = ModelReleasesPayload.model_validate_json(model_releases)
        # catches json.JSONDecodeError, ValidationError, and anything else
        except Exception as exc:  # pylint: disable=broad-except
            log.error(
                "AIGW_MODEL_SELECTION__MODEL_RELEASES failed to parse; env-injected models will not be available",
                errors=_safe_error_details(exc),
            )
            return

        for model_data in payload.models:
            identifier = model_data.get("gitlab_identifier", "<unknown>")
            try:
                definition: LLMDefinition = TypeAdapter(LLMDefinition).validate_python(
                    self._apply_env_overrides(model_data)
                )
                self._env_llm_definitions[definition.gitlab_identifier] = definition
            # catches all Pydantic validation errors to allow warm startup
            except Exception as exc:  # pylint: disable=broad-except
                log.error(
                    "Env-injected model definition failed validation; skipping",
                    gitlab_identifier=identifier,
                    validation_errors=_safe_error_details(exc),
                )
        self._env_feature_attachments = dict(payload.feature_attachments)

    def get_resolved_llm_definitions(self) -> dict[str, LLMDefinition]:
        """Get LLM definitions, merged with env-injected releases when enabled.

        Env-injected model definitions apply only when
        ``FeatureFlag.AI_MODEL_RELEASE`` is enabled for the current request,
        and take precedence over ``models.yml`` entries with the same
        ``gitlab_identifier``.

        Returns:
            Mapping of gitlab_identifier to LLMDefinition.
        """
        base = self.get_llm_definitions()
        if (
            not is_feature_enabled(FeatureFlag.AI_MODEL_RELEASE)
            or not self._env_llm_definitions
        ):
            return base
        return {**base, **self._env_llm_definitions}

    def get_unit_primitive_config_map(self) -> dict[str, UnitPrimitiveConfig]:
        return self._current().unit_primitive_configs

    @staticmethod
    def _build_tag_entries(tags: dict[str, str]) -> dict[str, ModelTagEntry]:
        """Build a fresh entry per tag, so no two features share a mutable map.

        The override names one model per tag, so any goal keywords the YAML declared for that tag do not survive it.
        """
        return {tag: ModelTagEntry(models=[model]) for tag, model in tags.items()}

    def get_flow_features(self) -> dict[str, tuple[str, ...]]:
        """Return the features of each flow that this gateway ships, from the ``flows`` map of ``unit_primitives.yml``.

        The key is the name of the flow without its version, for example ``code_review`` for ``code_review/v1``. The
        first feature is the main feature of the flow.

        Returns:
            Mapping of flow name to its features, main feature first. Empty when the file has no ``flows`` map.
        """
        return self._current().flow_features

    def get_model_restrictions(self) -> list[ModelRestriction]:
        return self._current().model_restrictions

    def get_model_provenance(self) -> dict[str, ModelProvenance]:
        if self._model_provenance is None:
            try:
                with open(MODEL_PROVENANCE_CONFIG_PATH, "r") as f:
                    config_data = yaml.safe_load(f) or {}
            except FileNotFoundError:
                log.error("model_provenance.yml not found; no model has provenance")
                config_data = {}

            self._model_provenance = {
                base_model: _provenance_entry(base_model, data)
                for base_model, data in config_data.items()
            }

        return self._model_provenance

    def provenance_for(self, base_model: Optional[str]) -> Optional[ModelProvenance]:
        """Return who developed a base model, or None when it can't be read.

        None covers a missing ``base_model`` and one with no entry in model_provenance.yml.
        Callers that exclude by developer country must treat None as excluded.
        """
        if not base_model:
            return None
        return self.get_model_provenance().get(base_model)

    def _restricted_flows_by_identifier(self) -> dict[str, frozenset[str]]:
        # validate() rejects duplicate identifiers; should one slip through, only the
        # feature settings every entry allows are kept (fail closed).
        flows: dict[str, frozenset[str]] = {}
        for restriction in self.get_model_restrictions():
            entry = frozenset(restriction.feature_settings)
            flows[restriction.identifier] = (
                flows.get(restriction.identifier, entry) & entry
            )
        return flows

    def get_unit_primitive_config(self) -> Iterable[UnitPrimitiveConfig]:
        return self.get_unit_primitive_config_map().values()

    @_one_snapshot
    def get_resolved_unit_primitive_config_map(self) -> dict[str, UnitPrimitiveConfig]:
        """Get unit primitive configs, merged with env-injected attachments when enabled.

        Env-injected feature attachments (``selectable_models``,
        ``beta_models``, ``default_models``) apply only when
        ``FeatureFlag.AI_MODEL_RELEASE`` is enabled for the current request,
        and take precedence over ``unit_primitives.yml`` entries for the same
        feature_setting.

        Returns:
            Mapping of feature_setting to UnitPrimitiveConfig.
        """
        base = self.get_unit_primitive_config_map()
        if (
            not is_feature_enabled(FeatureFlag.AI_MODEL_RELEASE)
            or not self._env_feature_attachments
        ):
            return base
        result = dict(base)
        known_ids = set(self.get_resolved_llm_definitions().keys())
        for feature_setting, attachment in self._env_feature_attachments.items():
            if feature_setting not in result:
                continue
            upc = result[feature_setting]
            updates: dict = {}
            if attachment.selectable_models:
                valid, dropped = _partition_known(
                    attachment.selectable_models, known_ids
                )
                for m in dropped:
                    log.warning(
                        "Env attachment references unresolvable model; dropping",
                        gitlab_identifier=m,
                        feature_setting=feature_setting,
                        list="selectable_models",
                    )
                existing = set(upc.selectable_models)
                updates["selectable_models"] = [
                    *upc.selectable_models,
                    *[m for m in valid if m not in existing],
                ]
            if attachment.beta_models:
                valid, dropped = _partition_known(attachment.beta_models, known_ids)
                for m in dropped:
                    log.warning(
                        "Env attachment references unresolvable model; dropping",
                        gitlab_identifier=m,
                        feature_setting=feature_setting,
                        list="beta_models",
                    )
                existing_beta = set(upc.beta_models)
                updates["beta_models"] = [
                    *upc.beta_models,
                    *[m for m in valid if m not in existing_beta],
                ]
            if attachment.default_models:
                valid, dropped = _partition_known(attachment.default_models, known_ids)
                for m in dropped:
                    log.warning(
                        "Env attachment references unresolvable model; dropping",
                        gitlab_identifier=m,
                        feature_setting=feature_setting,
                        list="default_models",
                    )
                if valid:
                    updates["default_models"] = [
                        DefaultModelEntry(identifier=m) for m in valid
                    ]
            if updates:
                result[feature_setting] = upc.model_copy(update=updates)
        return result

    def _validate_model_ids_exist(
        self,
        unit_primitive_configs: Iterable[UnitPrimitiveConfig],
        models_ids: set,
    ) -> list[str]:
        errors: set[str] = set()
        for unit_primitive_config in unit_primitive_configs:
            ids = chain(
                unit_primitive_config.default_model_identifiers,
                chain.from_iterable(
                    entry.models
                    for entry in unit_primitive_config.models_for_tags.values()
                ),
                unit_primitive_config.selectable_models,
                unit_primitive_config.beta_models,
                (dm.identifier for dm in unit_primitive_config.deprecated_models),
                (
                    unit_primitive_config.dev.selectable_models
                    if unit_primitive_config.dev
                    else []
                ),
            )
            errors.update(model_id for model_id in ids if model_id not in models_ids)
        if errors:
            return [
                f"The following models ids are used but are not defined in models.yml: {', '.join(errors)}"
            ]
        return []

    def _validate_flow_features(
        self, unit_primitive_configs: Iterable[UnitPrimitiveConfig]
    ) -> list[str]:
        feature_settings = {config.feature_setting for config in unit_primitive_configs}
        errors: list[str] = []
        for flow, features in self.get_flow_features().items():
            if not features:
                errors.append(f"Flow '{flow}' in the flows map lists no feature")
            if len(set(features)) != len(features):
                errors.append(
                    f"Flow '{flow}' in the flows map lists a feature more than once"
                )
            errors.extend(
                f"Flow '{flow}' in the flows map lists '{feature}', which is not a feature setting"
                for feature in features
                if feature not in feature_settings
            )

        # The Duo Workflow Service serves a flat-rate flow the models of the one feature in its entry.
        # lib.billing_events imports this module, so import it here.
        from lib.billing_events import (  # pylint: disable=import-outside-toplevel
            BILL_ONCE_PER_WORKFLOW_FEATURES,
        )

        flows = self.get_flow_features()
        errors.extend(
            f"Flat-rate flow '{flow}' must list exactly one feature in the flows map"
            for flow in sorted(BILL_ONCE_PER_WORKFLOW_FEATURES)
            if len(flows.get(flow, ())) != 1
        )
        return errors

    def _validate_default_models_are_selectable(
        self, unit_primitive_configs: Iterable[UnitPrimitiveConfig]
    ) -> list[str]:
        errors = [
            f"Feature '{upc.feature_setting}' has default model "
            f"'{default_model}' that is not in selectable_models."
            for upc in unit_primitive_configs
            for default_model in upc.default_model_identifiers
            if upc.selectable_models and default_model not in upc.selectable_models
        ]
        if errors:
            return [
                "Default models must be included in selectable_models:\n"
                + "\n".join(f"  - {error}" for error in errors)
            ]
        return []

    def _validate_default_models_available_without_paid_credits(
        self,
        unit_primitive_configs: Iterable[UnitPrimitiveConfig],
        models: dict,
        models_ids: set,
    ) -> list[str]:
        errors = [
            f"Feature '{upc.feature_setting}' has default model "
            f"'{model_id}' that requires paid credits."
            for upc in unit_primitive_configs
            for model_id in upc.default_model_identifiers
            if model_id in models_ids and models[model_id].requires_paid_credits
        ]
        if errors:
            return [
                "Default models must set requires_paid_credits: false:\n"
                + "\n".join(f"  - {error}" for error in errors)
            ]
        return []

    def _validate_deprecated_models_are_selectable(
        self, unit_primitive_configs: Iterable[UnitPrimitiveConfig]
    ) -> list[str]:
        errors = [
            f"Feature '{upc.feature_setting}' has deprecated model "
            f"'{deprecated_model.identifier}' that is not in selectable_models."
            for upc in unit_primitive_configs
            for deprecated_model in upc.deprecated_models
            if deprecated_model.identifier not in upc.selectable_models
        ]
        if errors:
            return [
                "Feature-deprecated models must be included in selectable_models:\n"
                + "\n".join(f"  - {error}" for error in errors)
            ]
        return []

    def _validate_selectable_model_required_fields(
        self,
        unit_primitive_configs: Iterable[UnitPrimitiveConfig],
        models: dict,
        models_ids: set,
    ) -> list[str]:
        errors = []
        for upc in unit_primitive_configs:
            for model_id in upc.selectable_models:
                if model_id not in models_ids:
                    continue
                if models[model_id].cost_indicator is None:
                    errors.append(
                        f"Feature '{upc.feature_setting}' has selectable model "
                        f"'{model_id}' without a cost_indicator."
                    )
                if models[model_id].description is None:
                    errors.append(
                        f"Feature '{upc.feature_setting}' has selectable model "
                        f"'{model_id}' without a description."
                    )
        if errors:
            return [
                "Selectable models are missing required fields:\n"
                + "\n".join(f"  - {error}" for error in errors)
            ]
        return []

    def _validate_paid_credit_models(
        self,
        unit_primitive_configs: Iterable[UnitPrimitiveConfig],
        models: dict[str, LLMDefinition],
    ) -> list[str]:
        paid = {i for i, d in models.items() if d.requires_paid_credits}
        errors = [
            f"Tag '{tag}' of '{config.feature_setting}' needs a model that does not "
            "require paid credits"
            for config in unit_primitive_configs
            for tag, entry in config.models_for_tags.items()
            if paid.issuperset(entry.models)
        ]
        errors.extend(
            f"Model '{identifier}' does not require paid credits but its model name "
            f"matches paid model(s) {matched}"
            for identifier, llm_def in chain(
                models.items(), self._env_llm_definitions.items()
            )
            if not llm_def.requires_paid_credits
            and (matched := self.paid_credit_models_for(models=[llm_def.params.model]))
        )
        return errors

    def _validate_restricted_models(
        self,
        unit_primitive_configs: Iterable[UnitPrimitiveConfig],
        models: dict[str, LLMDefinition],
    ) -> list[str]:
        restrictions = self.get_model_restrictions()
        # A restriction may name a model that only an env-injected release defines
        # (AIGW_MODEL_SELECTION__MODEL_RELEASES), so identifiers loaded from it are
        # accepted too. The feature-list checks below cover unit_primitives.yml only.
        known = models.keys() | self._env_llm_definitions.keys()
        identifiers = [r.identifier for r in restrictions]
        errors = [
            f"Restricted model '{r.identifier}' is not defined in models.yml"
            for r in restrictions
            if r.identifier not in known
        ]
        errors.extend(
            f"Restricted model '{r.identifier}': feature_settings is empty or has empty or "
            "duplicate entries"
            for r in restrictions
            if not r.feature_settings
            or any(not setting.strip() for setting in r.feature_settings)
            or len(set(r.feature_settings)) != len(r.feature_settings)
        )
        errors.extend(
            f"Restricted model '{i}' is listed more than once in model_restrictions.yml"
            for i in sorted({i for i in identifiers if identifiers.count(i) > 1})
        )
        flows_by_identifier = self._restricted_flows_by_identifier()

        def matching_restricted(ids: Iterable[str]) -> list[str]:
            # Match like the runtime check, so variants of a restricted model count.
            return sorted(
                i
                for i in ids
                if self.restricted_flows_for(
                    [i],
                    [
                        d.params.model
                        if (d := models.get(i) or self._env_llm_definitions.get(i))
                        else None
                    ],
                )
                is not None
            )

        for config in unit_primitive_configs:
            # A restricted model may be listed only by the features whose
            # feature_setting is one of its feature_settings.
            restricted = {
                i
                for i, flows in flows_by_identifier.items()
                if config.feature_setting not in flows
            }
            for list_name, ids in {
                "default_models": config.default_model_identifiers,
                "selectable_models": config.selectable_models,
                "beta_models": config.beta_models,
                "dev.selectable_models": config.dev.selectable_models
                if config.dev
                else [],
                "models_for_tags": [
                    m for e in config.models_for_tags.values() for m in e.models
                ],
            }.items():
                errors.extend(
                    f"Restricted model '{model_id}' cannot be offered by "
                    f"'{config.feature_setting}': remove it from {list_name}"
                    for model_id in sorted(restricted.intersection(ids))
                )
            # A shared default would deny callers without access only on some runs.
            defaults = config.default_model_identifiers
            if len(defaults) > 1 and (shared := matching_restricted(defaults)):
                errors.append(
                    f"Restricted model(s) {shared} cannot share "
                    f"default_models with other models in '{config.feature_setting}'"
                )
            errors.extend(
                f"Restricted model(s) {shared} cannot share tag '{tag}' "
                f"with other models in '{config.feature_setting}'"
                for tag, entry in config.models_for_tags.items()
                if len(entry.models) > 1
                and (shared := matching_restricted(entry.models))
            )
        # A fallback is another model reached by the same request, so restrictions apply to it too.
        params_sources = (
            "models.yml, AIGW_MODEL_SELECTION__MODEL_PARAMS "
            "or AIGW_MODEL_SELECTION__MODEL_RELEASES"
        )
        errors.extend(
            f"Restricted model '{d.gitlab_identifier}' cannot set fallbacks: "
            f"remove fallbacks from its params ({params_sources})"
            for d, _ in self._restricted_definitions()
            if getattr(d.params, "fallbacks", None) is not None
        )
        errors.extend(
            f"Model '{d.gitlab_identifier}' cannot list restricted model '{m}' in fallbacks: "
            f"remove it from the fallbacks in its params ({params_sources})"
            for d in chain(models.values(), self._env_llm_definitions.values())
            for m in fallback_models(d.params)
            if self.restricted_flows_for(models=[m]) is not None
        )
        return errors

    def _validate_model_provenance(self, models: dict[str, LLMDefinition]) -> list[str]:
        hosted = [d for d in models.values() if d.provider]
        provenance = self.get_model_provenance()
        errors = [
            f"Model '{d.gitlab_identifier}' has a provider but no base_model: "
            "add base_model to its models.yml entry"
            for d in hosted
            if not d.base_model
        ]

        variants: dict[str, list[LLMDefinition]] = {}
        for d in hosted:
            if d.base_model:
                variants.setdefault(d.base_model, []).append(d)

        errors.extend(
            f"base_model '{base_model}' has no entry in model_provenance.yml"
            for base_model in sorted(variants.keys() - provenance.keys())
        )
        errors.extend(
            f"model_provenance.yml entry '{base_model}' matches no base_model in models.yml"
            for base_model in sorted(provenance.keys() - variants.keys())
        )

        for base_model, definitions in sorted(variants.items()):
            families = {
                d.gitlab_identifier: frozenset(d.family) - _PROVIDER_FORMAT_FAMILY_TAGS
                for d in definitions
                if d.gitlab_identifier not in _FAMILY_CHECK_EXEMPT_IDENTIFIERS
            }
            if len(set(families.values())) > 1:
                detail = ", ".join(
                    f"{identifier}: {sorted(tags)}"
                    for identifier, tags in sorted(families.items())
                )
                errors.append(
                    f"Variants of base_model '{base_model}' disagree on family ({detail})"
                )
        errors.extend(
            f"model_provenance.yml entry '{base_model}' has developer_country "
            f"'{entry.developer_country}' with no name in DEVELOPER_COUNTRY_NAMES"
            for base_model, entry in sorted(provenance.items())
            if entry.developer_country not in DEVELOPER_COUNTRY_NAMES
        )
        return errors

    @_one_snapshot
    def validate(self) -> None:
        unit_primitive_configs = list(self.get_unit_primitive_config())
        models = self.get_llm_definitions()
        models_ids = set(models.keys())

        error_messages = [
            *self._validate_model_ids_exist(unit_primitive_configs, models_ids),
            *self._validate_default_models_are_selectable(unit_primitive_configs),
            *self._validate_default_models_available_without_paid_credits(
                unit_primitive_configs, models, models_ids
            ),
            *self._validate_deprecated_models_are_selectable(unit_primitive_configs),
            *self._validate_selectable_model_required_fields(
                unit_primitive_configs, models, models_ids
            ),
            *self._validate_restricted_models(unit_primitive_configs, models),
            *self._validate_paid_credit_models(unit_primitive_configs, models),
            *self._validate_flow_features(unit_primitive_configs),
            *self._validate_model_provenance(models),
        ]

        if error_messages:
            raise ValueError("\n".join(error_messages))

    def refresh(self, validate: bool = False) -> None:
        """Reload the catalog from its storage and swap it in as one step.

        The new snapshot is built in full, and checked with validate() when ``validate`` is true, before it replaces
        the current one. A call already running keeps reading the snapshot it started with. If loading or checking
        fails, the current snapshot stays in place and the error is raised.

        Args:
            validate: Also run validate() on the new catalog before swapping it in.
        """
        snapshot = self._build_snapshot(self._catalog_provider.load())
        if validate:
            self._pinned_to(snapshot).validate()
        with self._snapshot_lock:
            self._snapshot = snapshot
            self._model_provenance = None
        record_catalog_version(self.catalog_storage, snapshot.version)
        log.info(
            "Model catalog loaded",
            catalog_storage=self.catalog_storage,
            catalog_version=snapshot.version,
        )

    def get_proxy_models_for_provider(self, provider: str) -> list[str]:
        """Get list of allowed model names for a provider's proxy endpoint.

        Restricted models (model_restrictions.yml) are never exposed on the proxy. The models come from the catalog
        of the current request, and the restriction check reads both catalogs during a rollout, so a model either
        catalog restricts is left out.

        Args:
            provider: The provider name (e.g., "anthropic", "openai")

        Returns:
            List of model names allowed for proxy
        """
        # Not @_one_snapshot: on a pinned view, restricted_flows_for would read only that snapshot. The model list is
        # still read from one snapshot, by the single get_llm_definitions() call.
        models = [
            llm_def.params.model
            for llm_def in self.get_llm_definitions().values()
            if llm_def.supports_proxy_provider(provider) and llm_def.params.model
        ]
        return [
            model
            for model in models
            if self.restricted_flows_for(models=[model]) is None
        ]

    def _restricted_definitions(self) -> list[tuple[LLMDefinition, frozenset[str]]]:
        # Env-injected releases are included whether or not their feature flag is on:
        # a restriction must hold even where the definition itself is not served.
        flows_by_identifier = self._restricted_flows_by_identifier()
        return [
            (llm_def, flows_by_identifier[llm_def.gitlab_identifier])
            for llm_def in chain(
                self.get_llm_definitions().values(),
                self._env_llm_definitions.values(),
            )
            if llm_def.gitlab_identifier in flows_by_identifier
        ]

    @_strictest_of_rollout_catalogs(_intersect_allowed_flows)
    def restricted_flows_for(
        self,
        identifiers: Iterable[Optional[str]] = (),
        models: Iterable[Optional[str]] = (),
    ) -> Optional[frozenset[str]]:
        """Return the flows a model may be used by, or None when it is not restricted.

        A model is restricted when one of ``identifiers`` is the ``gitlab_identifier`` of a
        restricted definition, or one of ``models`` (provider model strings) contains a
        restricted definition's ``params.model``:

        - preceded by the start of the string, ``/``, ``.``, ``:`` or ``@`` (so provider and
            region prefixes such as ``anthropic/``, ``vertex_ai/`` or ``us.anthropic.`` are
            caught), and
        - followed by the end of the string, ``@``, ``:``, ``-`` or ``_``, so any
            date, version or alias suffix matches (``<model>@20261001``, ``<model>-v1:0``,
            ``<model>-2026-10-01``, ``<model>-latest``). This fails closed: a sibling
            ``<model>-mini`` is restricted too, while ``<model>.1`` or ``<model>0`` is not.

        A restricted definition's ``params.model`` must therefore be the base upstream
        model name, with no date or preview suffix.

        When several restricted definitions match, only flows allowed by all of them are
        returned.
        """
        ids = {i for i in identifiers if i}
        model_strings = [m.lower() for m in models if m]
        allowed: Optional[frozenset[str]] = None
        for llm_def, flows in self._restricted_definitions():
            if _definition_matches(llm_def, ids, model_strings):
                allowed = flows if allowed is None else allowed & flows
        return allowed

    @_strictest_of_rollout_catalogs(_union_sorted)
    def paid_credit_models_for(
        self,
        identifiers: Iterable[Optional[str]] = (),
        models: Iterable[Optional[str]] = (),
    ) -> list[str]:
        """Return the identifiers of the requires_paid_credits definitions the given names match.

        Matches like restricted_flows_for, so a provider prefix or a date, version or alias suffix on a model string
        still names the paid model.
        """
        ids = {i for i in identifiers if i}
        model_strings = [m.lower() for m in models if m]
        return sorted(
            {
                llm_def.gitlab_identifier
                for llm_def in self._paid_credit_definitions()
                if _definition_matches(llm_def, ids, model_strings)
            }
        )

    def _paid_credit_definitions(self) -> list[LLMDefinition]:
        return [
            llm_def
            for llm_def in chain(
                self.get_llm_definitions().values(),
                self._env_llm_definitions.values(),
            )
            if llm_def.requires_paid_credits
        ]

    @_strictest_of_rollout_catalogs(operator.or_)
    def all_restricted_flows(self) -> frozenset[str]:
        """Return every flow id that some restricted model is restricted to, in either catalog during a rollout."""
        return frozenset(
            flow for _, flows in self._restricted_definitions() for flow in flows
        )

    def get_model(self, model_id: str) -> LLMDefinition:
        if is_feature_enabled(FeatureFlag.AI_MODEL_RELEASE):
            if model := self._env_llm_definitions.get(model_id):
                return model
        if model := self.get_llm_definitions().get(model_id, None):
            return model
        raise ValueError(f"Invalid model identifier: {model_id}")

    @_one_snapshot
    def find_by_identifier(self, identifier: str) -> Optional[LLMDefinition]:
        """Find the definition whose model matches a self-hosted identifier.

        Args:
            identifier: A self-hosted identifier, for example ``bedrock/eu.anthropic.claude-sonnet-4-6``.

        Returns:
            The matching definition, or ``None`` when the identifier cannot be matched.
        """
        key = normalize_identifier(identifier)
        if key is None:
            return None

        # Env-injected definitions apply per request, so keep a separate index that
        # includes them, the same way `get_resolved_llm_definitions` does.
        snapshot = self._current()
        if self._env_llm_definitions and is_feature_enabled(
            FeatureFlag.AI_MODEL_RELEASE
        ):
            if snapshot.resolved_match_index is None:
                snapshot.resolved_match_index = _build_match_index(
                    self.get_resolved_llm_definitions().values()
                )
            return snapshot.resolved_match_index.get(key)

        if snapshot.match_index is None:
            snapshot.match_index = _build_match_index(
                self.get_llm_definitions().values()
            )
        return snapshot.match_index.get(key)

    @_one_snapshot
    def get_model_for_feature(self, feature_setting_name: str) -> LLMDefinition:
        if feature_setting := self.get_resolved_unit_primitive_config_map().get(
            feature_setting_name, None
        ):
            if (boundary := model_boundary_ctx.get()) is not None:
                # Imported here: the boundary module reads this config.
                from ai_gateway.model_selection.boundary import pick_default_model

                return pick_default_model(self, feature_setting, boundary)
            identifiers = feature_setting.default_model_identifiers
            weights = feature_setting.default_model_weights
            chosen = random.choices(identifiers, weights=weights, k=1)[0]
            return self.get_model(chosen)
        raise ValueError(f"Invalid feature setting: {feature_setting_name}")

    @_one_snapshot
    def allowed_models_for_feature(self, feature_setting_name: str) -> frozenset[str]:
        """Return every model identifier a feature may serve.

        The set is the union of the feature's default, selectable, beta, dev and tag models, read
        from the resolved config so env-injected releases count when their flag is on.

        Raises:
            ValueError: If the feature setting does not exist.
        """
        config = self.get_resolved_unit_primitive_config_map().get(feature_setting_name)
        if config is None:
            raise ValueError(f"Invalid feature setting: {feature_setting_name}")
        return config.allowed_model_identifiers

    @_one_snapshot
    def resolve_tag_for_goal(
        self, feature_setting_name: str, goal: str
    ) -> Optional[tuple[str, list[str]]]:
        """Return the first tag the goal matches and every one of its keywords found in the goal, or None.

        Tags are checked in declaration order. Keywords are scored with BM25 (see `keyword_bm25.py`).

        Design: https://gitlab.com/gitlab-org/gitlab/-/work_items/627658
        """
        unit_primitive_config = self.get_resolved_unit_primitive_config_map().get(
            feature_setting_name
        )
        if unit_primitive_config is None or not goal:
            return None

        tagged = [
            (tag, keyword)
            for tag, entry in unit_primitive_config.models_for_tags.items()
            for keyword in entry.keywords
        ]
        if not tagged:
            return None
        matches = _keyword_scorer(tuple(keyword for _, keyword in tagged)).matches(goal)
        hits = [pair for pair, hit in zip(tagged, matches) if hit]
        if not hits:
            return None
        tag = hits[0][0]
        return tag, [keyword for hit_tag, keyword in hits if hit_tag == tag]


@functools.lru_cache(maxsize=64)
def _keyword_scorer(keywords: tuple[str, ...]) -> KeywordBM25:
    # Keywords come from static YAML, so build the BM25 statistics once per keyword list.
    return KeywordBM25(list(keywords))


def fallback_models(params: Any) -> list[str]:
    """Model names in an explicit ``fallbacks`` list on ``params``; ``"default"`` names none."""
    fallbacks = getattr(params, "fallbacks", None)
    if not isinstance(fallbacks, list):
        return []
    return [f["model"] for f in fallbacks if isinstance(f, dict) and f.get("model")]


def ensure_restricted_model_access(
    identifiers: Iterable[Optional[str]] = (),
    models: Iterable[Optional[str]] = (),
) -> None:
    """Raise RestrictedModelAccessError unless the request may use the given model.

    Default-deny: a restricted model is usable only when ``restricted_access_ctx``
    names one of the flows it is restricted to.
    """
    identifiers = [i for i in identifiers if i]
    allowed = ModelSelectionConfig.instance().restricted_flows_for(identifiers, models)
    if allowed is None:
        return
    authorized_flow = restricted_access_ctx.get()
    if authorized_flow is None or authorized_flow not in allowed:
        log.warning(
            "Restricted model denied",
            identifiers=identifiers,
            authorized_flow=authorized_flow,
            allowed_flows=sorted(allowed),
        )
        raise RestrictedModelAccessError()


def paid_credit_models_gate_mode() -> Optional[Literal["log", "enforce"]]:
    """Return how paid models are gated for this request, or None when they are not gated."""
    if paid_credit_models_allowed_ctx.get() is not False:
        return None
    mode = get_config().model_selection.paid_credit_models_gate_mode
    return None if mode == "off" else mode


def ensure_paid_credits_model_access(
    identifiers: Iterable[Optional[str]] = (),
    models: Iterable[Optional[str]] = (),
) -> None:
    """Raise PaidCreditsModelAccessError if a trial without credits requests a paid model.

    Applies only when the token's signed ``gitlab_paid_credit_models_allowed`` claim is
    false (``paid_credit_models_allowed_ctx``). The ``paid_credit_models_gate_mode`` setting
    decides whether a denial is only logged or also raised.
    """
    mode = paid_credit_models_gate_mode()
    if mode is None:
        return
    identifiers = [i for i in identifiers if i]
    models = [m for m in models if m]
    paid = ModelSelectionConfig.instance().paid_credit_models_for(identifiers, models)
    if not paid:
        return
    log.warning(
        "Paid credits model denied",
        identifiers=identifiers,
        paid_models=paid,
        mode=mode,
    )
    if mode == "enforce":
        raise PaidCreditsModelAccessError()


def validate_model_selection_config():
    ModelSelectionConfig.instance().validate()


def load_model_catalog() -> None:
    """Load and check the model catalog at startup; see ``ModelSelectionConfig.load_at_startup``."""
    ModelSelectionConfig.instance().load_at_startup()
