"""The model boundary's decision: may this request run this model, and if not, which rule refuses it.

The boundary is resolved once per request, after authentication, into ``model_boundary_ctx``
(``lib.jwt.model_boundary``). With no boundary every function here changes nothing.

Check order (prototype design choice 3): where models run, then family, model, provenance (developer country) and
provider. The first rule that fails names the refusal, and within a rule the first level in ``levels`` that holds
the value is the one named. A self-hosted model is checked against the self-hosted switch only, because the blocks
cover GitLab-hosted models. Where the catalog doesn't record a model's family, developer country or provider, a
block of that kind refuses it. A request on a ``/v1/proxy/*`` route is never re-routed, because the client chose the
provider (``check_proxy_model``).

A provider block refuses only when no other provider variant of the same base model passes. Otherwise the request
runs on that variant, and ``model_boundary_reroute_ctx`` records it.

What ran is recorded where the model is finally chosen (``record_served_model``), so that the response can say so.
When the boundary changed what ran, ``boundary_note`` says what ran and why, for Agentic Chat.
"""

import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeGuard

import structlog

from ai_gateway.config import get_config
from ai_gateway.model_selection.errors import ModelBoundaryRefusal, ModelSelectionError
from ai_gateway.model_selection.model_selection_config import (
    DEVELOPER_COUNTRY_NAMES,
    LLMDefinition,
    ModelProvenance,
    ModelSelectionConfig,
    RestrictedModelAccessError,
    UnitPrimitiveConfig,
    base_model_of,
    ensure_restricted_model_access,
    paid_credit_models_gate_mode,
)
from lib.context.model import (
    ServedModel,
    mark_model_boundary_checked,
    model_boundary_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_reroute_ctx,
    served_model_record_ctx,
)
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED,
    BoundaryLevel,
    ModelBoundary,
    allowed_identifiers,
)

__all__ = [
    "RULE_EMPTY",
    "RULE_FAMILY",
    "RULE_GITLAB_HOSTED",
    "RULE_MALFORMED",
    "RULE_MODEL",
    "RULE_PROVENANCE",
    "RULE_PROVIDER",
    "RULE_SELF_HOSTED",
    "BoundaryDefaultSwap",
    "BoundaryReroute",
    "allows_model",
    "boundary_note",
    "check_model",
    "check_model_metadata",
    "check_proxy_model",
    "check_self_hosted_model",
    "keep_reroute",
    "pick_default_model",
    "record_served_definition",
    "record_served_model",
    "record_uncatalogued_model",
    "rerouted_effort",
    "route_named_model",
    "served_model_of",
    "tag_model_refusal",
]

log = structlog.stdlib.get_logger("model_boundary")

RULE_GITLAB_HOSTED = "boundary.gitlab_hosted"
RULE_SELF_HOSTED = "boundary.self_hosted"
RULE_FAMILY = "boundary.family"
RULE_MODEL = "boundary.model"
RULE_PROVENANCE = "boundary.provenance"
RULE_PROVIDER = "boundary.provider"
RULE_EMPTY = "boundary.empty"
RULE_MALFORMED = "boundary.malformed"
_BLOCK_RULES = (RULE_FAMILY, RULE_MODEL, RULE_PROVENANCE, RULE_PROVIDER)

_REASONS = {
    "cost": " because of its cost",
    "no_zdr": " because it doesn't offer zero data retention",
    "other": "",
}

# How a tag model's refusal names the feature that can't run without it.
_FEATURE_NAMES = {"duo_agent_platform_agentic_chat": "Agentic Chat"}


SELF_HOSTED_PROVIDER = "self-hosted"

# Header values are a catalog identifier or provider, or a name that matches this. A self-hosted identifier comes from
# the request, so this pattern only bounds its shape: request text that matches it, trailing space included, passes.
_HEADER_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._:/@+-]{0,127}")


@dataclass(frozen=True)
class BoundaryReroute:
    """The request named ``requested_model`` and runs on ``served_model``, because the level blocks its provider."""

    requested_model: str
    served_model: str
    set_by: str
    policy_version: int


@dataclass(frozen=True)
class BoundaryDefaultSwap:
    """The whole default pool of ``feature_setting`` is refused, so ``served_model`` answers instead.

    ``default_model`` is the pool's first member, and ``set_by`` the level whose rule refuses it.
    """

    feature_setting: str
    default_model: str
    served_model: str
    set_by: str


def _who(set_by: str, sentence_start: bool = True) -> str:
    if set_by == "instance":
        return "This instance" if sentence_start else "this instance"
    return set_by


def _holding(boundary: ModelBoundary, kind: str, value: str) -> Optional[BoundaryLevel]:
    return next((lvl for lvl in boundary.levels if value in getattr(lvl, kind)), None)


def _any_holding(boundary: ModelBoundary, kind: str) -> Optional[BoundaryLevel]:
    return next((lvl for lvl in boundary.levels if getattr(lvl, kind)), None)


def _refusal(
    rule: str, level: BoundaryLevel, requested: Optional[str], message: str
) -> ModelBoundaryRefusal:
    return ModelBoundaryRefusal(
        rule, level.set_by, level.policy_version, requested, message
    )


def _hosting_refusal(
    boundary: ModelBoundary, rule: str, requested: Optional[str], kind: str
) -> ModelBoundaryRefusal:
    instance = boundary.instance_level()
    return ModelBoundaryRefusal(
        rule,
        "instance",
        instance.policy_version if instance else 0,
        requested,
        f"This instance has turned off {kind} models. Ask your administrator to turn them on.",
    )


def _malformed(requested: Optional[str]) -> ModelBoundaryRefusal:
    return ModelBoundaryRefusal(
        RULE_MALFORMED,
        None,
        0,
        requested,
        "The model boundary for this request can't be read, so the request was stopped.",
    )


def _display_name(definition: Optional[LLMDefinition], requested: Optional[str]) -> str:
    if definition is None:
        return requested or "this model"
    return definition.name.split(" - ")[0]


def _family_rule(
    boundary: ModelBoundary,
    provenance: Optional[ModelProvenance],
    name: str,
    requested: Optional[str],
) -> Optional[ModelBoundaryRefusal]:
    if not (level := _any_holding(boundary, "families")):
        return None
    if provenance is None:
        return _refusal(
            RULE_FAMILY,
            level,
            requested,
            f"{_who(level.set_by)} limits models by family, and GitLab doesn't know which family {name} belongs to, "
            "so it isn't allowed. Choose another model.",
        )
    if level := _holding(boundary, "families", provenance.family):
        return _refusal(
            RULE_FAMILY,
            level,
            requested,
            f"{_who(level.set_by)} doesn't allow {provenance.family} models. Choose a model from another family, "
            f"or ask whoever manages Model governance for {_who(level.set_by, sentence_start=False)} to allow them.",
        )
    return None


def _model_rule(
    boundary: ModelBoundary,
    base: Optional[str],
    name: str,
    requested: Optional[str],
    uncatalogued: bool = False,
) -> Optional[ModelBoundaryRefusal]:
    if not base:
        if uncatalogued and (level := _any_holding(boundary, "models")):
            return _refusal(
                RULE_MODEL,
                level,
                requested,
                f"{_who(level.set_by)} limits models, and {name} isn't in GitLab's model catalog, "
                "so it isn't allowed. Choose another model.",
            )
        return None
    if not (level := _holding(boundary, "models", base)):
        return None
    reason = _REASONS[level.reasons.get(base, "other")]
    return _refusal(
        RULE_MODEL,
        level,
        requested,
        f"{_who(level.set_by)} doesn't allow {name}{reason}. Choose another model, "
        f"or ask whoever manages Model governance for {_who(level.set_by, sentence_start=False)} to allow it.",
    )


def _provenance_rule(
    boundary: ModelBoundary,
    provenance: Optional[ModelProvenance],
    name: str,
    requested: Optional[str],
) -> Optional[ModelBoundaryRefusal]:
    if not (level := _any_holding(boundary, "countries")):
        return None
    if provenance is None or provenance.developer_country is None:
        return _refusal(
            RULE_PROVENANCE,
            level,
            requested,
            f"{_who(level.set_by)} limits models by developer country, and GitLab doesn't know where "
            f"the developer of {name} is based, so it isn't allowed. Choose another model.",
        )
    country = provenance.developer_country
    if level := _holding(boundary, "countries", country):
        return _refusal(
            RULE_PROVENANCE,
            level,
            requested,
            f"{_who(level.set_by)} doesn't allow models from developers based in "
            f"{DEVELOPER_COUNTRY_NAMES.get(country, country)}, so {name} isn't available. Choose another model.",
        )
    return None


def _provider_rule(
    boundary: ModelBoundary,
    provider: Optional[str],
    name: str,
    requested: Optional[str],
) -> Optional[ModelBoundaryRefusal]:
    if not (level := _any_holding(boundary, "providers")):
        return None
    if provider is None:
        return _refusal(
            RULE_PROVIDER,
            level,
            requested,
            f"{_who(level.set_by)} limits providers, and GitLab doesn't know which provider serves {name}, "
            "so it isn't allowed. Choose another model.",
        )
    if level := _holding(boundary, "providers", provider):
        return _refusal(
            RULE_PROVIDER,
            level,
            requested,
            f"{_who(level.set_by)} doesn't allow {provider}, and no other allowed provider offers {name}. "
            f"Choose another model, or ask whoever manages Model governance for {_who(level.set_by, sentence_start=False)} "
            "to allow a provider.",
        )
    return None


def _blocking_rule(
    boundary: ModelBoundary,
    definition: Optional[LLMDefinition],
    requested: Optional[str],
    uncatalogued: bool = False,
) -> Optional[ModelBoundaryRefusal]:
    """The first block that refuses a GitLab-hosted model, or None.

    ``definition`` None is an unknown entry.
    """
    provenance = ModelSelectionConfig.instance().provenance_for(
        definition.base_model if definition else None
    )
    name = _display_name(definition, requested)
    base = base_model_of(definition) if definition else None
    provider = definition.provider if definition else None
    return (
        _family_rule(boundary, provenance, name, requested)
        or _model_rule(boundary, base, name, requested, uncatalogued)
        or _provenance_rule(boundary, provenance, name, requested)
        or _provider_rule(boundary, provider, name, requested)
    )


def _refusal_for(
    boundary: ModelBoundary,
    definition: Optional[LLMDefinition],
    requested: Optional[str],
    self_hosted: bool = False,
    uncatalogued: bool = False,
) -> Optional[ModelBoundaryRefusal]:
    if boundary.malformed:
        return _malformed(requested)
    if self_hosted:
        if boundary.self_hosted_models_allowed:
            return None
        return _hosting_refusal(boundary, RULE_SELF_HOSTED, requested, "self-hosted")
    if not boundary.gitlab_hosted_models_allowed:
        return _hosting_refusal(
            boundary, RULE_GITLAB_HOSTED, requested, "GitLab-hosted"
        )
    return _blocking_rule(boundary, definition, requested, uncatalogued)


def allows_model(definition: LLMDefinition) -> bool:
    """Whether the request's boundary lets it run this GitLab-hosted model as it is (no re-route)."""
    boundary = model_boundary_ctx.get()
    return (
        boundary is None
        or _refusal_for(boundary, definition, definition.gitlab_identifier) is None
    )


def check_model(
    definition: Optional[LLMDefinition],
    requested: Optional[str],
    self_hosted: bool = False,
    uncatalogued: bool = False,
) -> None:
    """Raise the refusal when the request's boundary doesn't let it run this model.

    Args:
        definition: The catalog entry that runs, or None when the model has no entry.
        requested: The model reference the client sent, for the refusal body.
        self_hosted: The request runs a self-hosted model.
        uncatalogued: The route runs a model outside the catalog (the legacy code-generation branches), so any
            models block refuses it: a block can't be matched against it.

    Raises:
        ModelBoundaryRefusal: The first rule that refuses the model.
    """
    boundary = model_boundary_ctx.get()
    if boundary is None:
        return
    mark_model_boundary_checked()
    if refusal := _refusal_for(
        boundary, definition, requested, self_hosted, uncatalogued
    ):
        raise refusal


def check_model_metadata(
    model_metadata: Optional[Any], requested: Optional[str] = None
) -> None:
    """``check_model`` for resolved model metadata. ``requested`` names the model when there is no metadata.

    Amazon Q is outside the boundary: it runs on the customer's own AWS role. No check runs, so its response doesn't
    confirm the boundary.
    """
    # Imported here: ai_gateway.model_metadata imports this module.
    from ai_gateway.model_metadata import AmazonQModelMetadata

    if model_metadata is None:
        check_model(None, requested)
        return
    if isinstance(model_metadata, AmazonQModelMetadata):
        return
    if getattr(model_metadata, "is_custom_model", False):
        requested = getattr(model_metadata, "identifier", None) or getattr(
            model_metadata, "name", None
        )
        check_self_hosted_model(model_metadata.llm_definition, requested)
        return
    definition = model_metadata.llm_definition
    check_model(definition, definition.gitlab_identifier)


def check_self_hosted_model(
    definition: Optional[LLMDefinition],
    requested: Optional[str],
    uncatalogued: bool = False,
) -> None:
    """``check_model`` for a request the client labels self-hosted.

    The label comes from the client. A gateway that serves no custom models runs the request on GitLab's keys, so there
    it is a GitLab-hosted model to the boundary as well.
    """
    check_model(None, requested, self_hosted=True)
    if not get_config().custom_models.enabled:
        check_model(definition, requested, uncatalogued=uncatalogued)


def _passes_named_checks(
    config: ModelSelectionConfig, boundary: ModelBoundary, definition: LLMDefinition
) -> bool:
    """A re-route target must pass what a request naming it would: the allowlist claim and restricted access.

    While the paid credits gate applies (mode "log" or "enforce"), a target that requires paid credits doesn't pass
    either: a re-route is a new pick, and the run's start checks only the models it had before it.
    """
    refs = boundary.allowed_model_refs
    if refs is not None and definition.gitlab_identifier not in allowed_identifiers(
        refs
    ):
        return False
    try:
        ensure_restricted_model_access(
            identifiers=[definition.gitlab_identifier], models=[definition.params.model]
        )
    except RestrictedModelAccessError:
        return False
    if paid_credit_models_gate_mode() is not None and config.paid_credit_models_for(
        [definition.gitlab_identifier]
    ):
        return False
    return True


def _same_base_variants(
    definition: LLMDefinition, feature_setting: Optional[str]
) -> list[LLMDefinition]:
    """Other variants of the definition's base model: the feature's selectable list first, then the catalog.

    For a known feature only the variants the feature may serve count, because the feature allowlist would swap any
    other for the feature's default, which can be another base model. A variant listed only in the feature's
    ``dev.selectable_models`` doesn't count either: it runs only for a GitLab team member who picks it, never as the
    replacement for a blocked provider.
    """
    if not definition.base_model:
        return []
    config = ModelSelectionConfig.instance()
    definitions = config.get_resolved_llm_definitions()
    feature = config.get_resolved_unit_primitive_config_map().get(feature_setting or "")
    ordered = [*(feature.selectable_models if feature else []), *definitions]
    variants: dict[str, LLMDefinition] = {}
    for identifier in ordered:
        candidate = definitions.get(identifier)
        if (
            candidate is not None
            and candidate.base_model == definition.base_model
            and identifier != definition.gitlab_identifier
            and (feature is None or identifier in feature.non_dev_model_identifiers)
        ):
            variants.setdefault(identifier, candidate)
    return list(variants.values())


def check_proxy_model(definition: Optional[LLMDefinition], requested: str) -> None:
    """``check_model`` for a request on a ``/v1/proxy/*`` route, which is never re-routed to another provider.

    The client chose the provider by calling the route with its body, so a provider block refuses the request, and
    the message says the request can't use another provider.

    Args:
        definition: The catalog entry the name resolves to on this route, or None when it resolves to none (or to
            several base models). Any block refuses a name with no entry, and the message says GitLab can't check it
            on this route.
        requested: The model reference for the refusal body.

    Raises:
        ModelBoundaryRefusal: The first rule that refuses the model.
    """
    boundary = model_boundary_ctx.get()
    if boundary is None:
        return
    mark_model_boundary_checked()
    refusal = _refusal_for(
        boundary, definition, requested, uncatalogued=definition is None
    )
    if refusal is None:
        return
    if definition is None and refusal.rule in _BLOCK_RULES:
        raise _not_checkable_on_this_route(refusal, requested)
    if (
        refusal.rule == RULE_PROVIDER
        and definition is not None
        and definition.provider is not None
    ):
        raise _cannot_use_another_provider(refusal, definition, requested)
    raise refusal


def _not_checkable_on_this_route(
    refusal: ModelBoundaryRefusal, requested: str
) -> ModelBoundaryRefusal:
    """A block on a name with no entry on this route: GitLab can't check it here, so it isn't allowed."""
    return ModelBoundaryRefusal(
        refusal.rule,
        refusal.set_by,
        refusal.policy_version,
        requested,
        f"{_who(refusal.set_by or '')} limits which models can run, and GitLab can't check {requested} on this "
        "route, so it isn't allowed while models are limited. Choose another model.",
    )


def _cannot_use_another_provider(
    refusal: ModelBoundaryRefusal, definition: LLMDefinition, requested: str
) -> ModelBoundaryRefusal:
    """A provider block on a proxy request, which can't move to another provider."""
    return ModelBoundaryRefusal(
        refusal.rule,
        refusal.set_by,
        refusal.policy_version,
        requested,
        f"{_who(refusal.set_by or '')} doesn't allow {definition.provider}, and this request can't use "
        f"another provider for {_display_name(definition, requested)}. Choose another model.",
    )


def route_named_model(
    definition: LLMDefinition, feature_setting: Optional[str]
) -> LLMDefinition:
    """The variant a request that names a GitLab-managed model runs on.

    That is the named variant, or, when only its provider is blocked, the first other variant of the same base model
    that passes: in the feature's selectable list in catalog order, then any other variant the feature serves to anyone,
    which leaves out its dev-only models (or, with no feature, anywhere in the catalog). It never switches to another
    base model.

    Raises:
        ModelBoundaryRefusal: The first rule that refuses the named variant, when no re-route applies.
    """
    boundary = model_boundary_ctx.get()
    if boundary is None:
        return definition
    mark_model_boundary_checked()
    requested = definition.gitlab_identifier
    refusal = _refusal_for(boundary, definition, requested)
    if refusal is None:
        return definition
    if refusal.rule != RULE_PROVIDER or definition.provider is None:
        raise refusal

    for target in _same_base_variants(definition, feature_setting):
        if _refusal_for(
            boundary, target, target.gitlab_identifier
        ) is None and _passes_named_checks(
            ModelSelectionConfig.instance(), boundary, target
        ):
            model_boundary_reroute_ctx.set(
                BoundaryReroute(
                    requested_model=requested,
                    served_model=target.gitlab_identifier,
                    set_by=refusal.set_by or "",
                    policy_version=refusal.policy_version,
                )
            )
            # The same fields as a refusal's, so a log search finds a re-route beside the refusals.
            log.info(
                "Model boundary re-routed the request to another provider",
                model_boundary_outcome="rerouted",
                model_boundary_rule=refusal.rule,
                model_boundary_set_by=refusal.set_by,
                model_boundary_policy_version=refusal.policy_version,
                model_boundary_requested_model=requested,
                model_boundary_served_model=target.gitlab_identifier,
            )
            return target
    raise refusal


def rerouted_effort(target: LLMDefinition, effort: Optional[str]) -> Optional[str]:
    """The effort level a re-routed request keeps: the person's level when the variant it runs on offers it.

    The provider rejects a level it doesn't support, so a level the variant doesn't list is dropped and the provider's
    default applies.
    """
    return effort if effort in target.effort_levels else None


def pick_default_model(
    config: ModelSelectionConfig, feature: UnitPrimitiveConfig, boundary: ModelBoundary
) -> LLMDefinition:
    """The feature's default under the request's boundary, for a request that names no model.

    1. The weighted pool without its refused members, picked by weight.
    2. When the whole pool is refused, the first model in the feature's selectable list that is allowed and passes
        ``_passes_named_checks``, which also skips a model that requires paid credits while the paid credits gate
        applies to the request. The replacement pick is new, so "log"'s observe-only purpose does not apply, and
        skipping keeps the replacement consistent with the one Rails shows on the Model selection page. Default
        models never require paid credits (validated).
    3. When nothing is allowed, a ``boundary.empty`` refusal naming the first level.
    """
    mark_model_boundary_checked()
    requested = feature.catalog_default_ref
    if boundary.malformed:
        raise _malformed(requested)
    if not boundary.gitlab_hosted_models_allowed:
        raise _hosting_refusal(boundary, RULE_GITLAB_HOSTED, requested, "GitLab-hosted")

    identifiers = feature.default_model_identifiers
    weights = feature.default_model_weights or [1.0] * len(identifiers)
    pool = [
        (identifier, weight)
        for identifier, weight in zip(identifiers, weights)
        if weight > 0 and allows_model(config.get_model(identifier))
    ]
    if pool:
        chosen = random.choices(
            [identifier for identifier, _ in pool],
            weights=[weight for _, weight in pool],
            k=1,
        )[0]
        return config.get_model(chosen)

    definitions = config.get_resolved_llm_definitions()
    for identifier in feature.selectable_models:
        if (
            (candidate := definitions.get(identifier))
            and allows_model(candidate)
            and _passes_named_checks(config, boundary, candidate)
        ):
            _record_default_swap(config, feature, boundary, candidate)
            return candidate

    level = boundary.levels[0]
    raise _refusal(
        RULE_EMPTY,
        level,
        requested,
        f"No model allowed in {_who(level.set_by, sentence_start=False)} can answer this request. "
        f"Ask whoever manages Model governance for {_who(level.set_by, sentence_start=False)} "
        "to allow more models.",
    )


def _record_default_swap(
    config: ModelSelectionConfig,
    feature: UnitPrimitiveConfig,
    boundary: ModelBoundary,
    served: LLMDefinition,
) -> None:
    default = next(iter(feature.default_model_identifiers), None)
    definition = config.get_resolved_llm_definitions().get(default or "")
    refusal = _refusal_for(boundary, definition, default)
    if default is None or refusal is None or refusal.set_by is None:
        return
    model_boundary_default_swap_ctx.set(
        BoundaryDefaultSwap(
            feature_setting=feature.feature_setting,
            default_model=default,
            served_model=served.gitlab_identifier,
            set_by=refusal.set_by,
        )
    )
    # The same fields as a refusal's and a re-route's, so a log search finds the swap beside them.
    log.info(
        "Model boundary set the default model aside",
        model_boundary_outcome="default_swapped",
        model_boundary_rule=refusal.rule,
        model_boundary_set_by=refusal.set_by,
        model_boundary_policy_version=refusal.policy_version,
        model_boundary_requested_model=default,
        model_boundary_served_model=served.gitlab_identifier,
        model_boundary_feature_setting=feature.feature_setting,
    )


def tag_model_refusal(
    refusal: ModelBoundaryRefusal,
    definition: Optional[LLMDefinition],
    feature_setting: Optional[str],
) -> ModelBoundaryRefusal:
    """The refusal of a whole run whose feature uses a blocked model for some of its steps (a tag model).

    The tag model is never swapped for another model, so the feature can't run. The message is built here, not from the
    refusal's own, because the person can't pick the tag model.
    """
    name = _display_name(definition, refusal.requested_model)
    feature = _FEATURE_NAMES.get(feature_setting or "", "This flow")
    steps = f"{feature} uses {name} for some of its steps, so it can't run."
    if refusal.set_by is None:
        message = f"{refusal.message} {steps}"
    elif refusal.rule in (RULE_GITLAB_HOSTED, RULE_SELF_HOSTED):
        # The switch's sentence, why the run stops, then the switch's ask.
        first, _, ask = refusal.message.partition(". ")
        message = f"{first}. {steps} {ask}".rstrip()
    elif refusal.rule == RULE_MODEL:
        message = (
            f"{_who(refusal.set_by)} doesn't allow {name}. {steps} Ask whoever manages Model governance for "
            f"{_who(refusal.set_by, sentence_start=False)} to allow {name}."
        )
    else:
        # The rule's own first sentence and its own ask, if it has one: allowing the one model wouldn't help when a
        # family, a provider or a developer country is blocked. "Choose another model" goes, since it can't be chosen.
        first, sep, _rest = refusal.message.partition(". ")
        message = f"{first if sep else first.rstrip('.')}. {steps}"
        _, asks, ask = refusal.message.partition(
            "ask whoever manages Model governance for "
        )
        if asks:
            message += f" Ask whoever manages Model governance for {ask}"
    return ModelBoundaryRefusal(
        refusal.rule,
        refusal.set_by,
        refusal.policy_version,
        refusal.requested_model,
        message,
    )


def keep_reroute(check: Callable[..., Optional[Any]]) -> Callable[..., Optional[Any]]:
    """The feature allowlist ``check``, for metadata that a provider re-route may have produced.

    The re-route picks its variant from the client's ``feature_setting``, but a prompt route checks the allowlist of
    the prompt version's ``models_from``, and the embeddings route that of its own feature. When that allowlist would
    replace or refuse the re-routed variant, the request is refused with the provider block instead, so that what
    runs is never another model than the one the re-route chose.

    The returned function takes ``check``'s arguments, the metadata second, and raises ``ModelBoundaryRefusal`` when
    the re-routed variant doesn't pass the allowlist.
    """

    def checked(request: Any, metadata: Optional[Any], **kwargs: Any) -> Optional[Any]:
        reroute = model_boundary_reroute_ctx.get()
        served = _identifier_of(metadata)
        if reroute is None or served is None or reroute.served_model != served:
            return check(request, metadata, **kwargs)
        try:
            kept = check(request, metadata, **kwargs)
        except ModelBoundaryRefusal:
            raise
        except ModelSelectionError as error:
            raise _reroute_refusal(reroute) from error
        if _identifier_of(kept) != served:
            raise _reroute_refusal(reroute)
        return kept

    return checked


def _identifier_of(metadata: Optional[Any]) -> Optional[str]:
    definition = getattr(metadata, "llm_definition", None)
    return getattr(definition, "gitlab_identifier", None)


def _reroute_refusal(reroute: BoundaryReroute) -> ModelBoundaryRefusal:
    boundary = model_boundary_ctx.get()
    definition = (
        ModelSelectionConfig.instance()
        .get_resolved_llm_definitions()
        .get(reroute.requested_model)
    )
    refusal = (
        _refusal_for(boundary, definition, reroute.requested_model)
        if boundary is not None
        else None
    )
    model_boundary_reroute_ctx.set(None)
    if refusal is None:
        return _malformed(reroute.requested_model)
    if refusal.rule == RULE_PROVIDER and definition is not None and definition.provider:
        # The re-route found an allowed variant on another provider; this request couldn't keep it.
        return _cannot_use_another_provider(
            refusal, definition, reroute.requested_model
        )
    return refusal


def served_model_of(model_metadata: Optional[Any]) -> Optional[ServedModel]:
    """What runs for resolved model metadata, or None when it can't be told (or Amazon Q, outside the boundary).

    A GitLab-managed model is its catalog identifier and catalog provider. A self-hosted model is the identifier Rails
    sent, or its family when there is none, on the ``self-hosted`` provider.
    """
    # Imported here: ai_gateway.model_metadata imports this module.
    from ai_gateway.model_metadata import AmazonQModelMetadata

    if model_metadata is None or isinstance(model_metadata, AmazonQModelMetadata):
        return None
    definition = getattr(model_metadata, "llm_definition", None)
    if getattr(model_metadata, "is_custom_model", False):
        if not serves_custom_models():
            return None
        identifier = getattr(model_metadata, "identifier", None)
        if not _is_header_value(identifier):
            identifier = getattr(definition, "gitlab_identifier", None)
        return _served(identifier, SELF_HOSTED_PROVIDER)
    return _served_definition(definition)


def serves_custom_models() -> bool:
    """Whether a client's self-hosted label holds here: a gateway that serves no custom models runs on GitLab's keys."""
    return get_config().custom_models.enabled


def record_served_model(model_metadata: Optional[Any]) -> None:
    """Record what runs for this request, from the metadata it runs with.

    It never raises.
    """
    _record(lambda: served_model_of(model_metadata))


def record_served_definition(definition: Optional[LLMDefinition]) -> None:
    """Record a catalog entry as what runs for this request, as a ``/v1/proxy/*`` route does.

    It never raises.
    """
    _record(lambda: _served_definition(definition))


def record_uncatalogued_model(name: Optional[str], provider: Optional[str]) -> None:
    """Record a model outside the catalog, such as a legacy code-generation branch's.

    A self-hosted identifier comes from the request; the header-value pattern only bounds its shape.
    """
    _record(lambda: _served(name, provider))


def forget_served_model() -> None:
    """Record that no model answers this request, for a branch that returns without calling the one it chose."""
    _record(lambda: None)


def _record(served: Callable[[], Optional[ServedModel]]) -> None:
    record = served_model_record_ctx.get()
    if record is None or model_boundary_ctx.get() is None:
        return
    try:
        record.served = served()
    except Exception as error:  # pylint: disable=broad-except
        # The response still goes out without the headers: reporting what ran must never change what runs.
        record.served = None
        log.warning("Could not record the model that ran", error=str(error))


def _served_definition(definition: Optional[LLMDefinition]) -> Optional[ServedModel]:
    if definition is None:
        return None
    return _served(definition.gitlab_identifier, definition.provider)


def _served(
    identifier: Optional[str], provider: Optional[str]
) -> Optional[ServedModel]:
    if not (_is_header_value(identifier) and _is_header_value(provider)):
        return None
    return ServedModel(identifier=identifier, provider=provider)


def _is_header_value(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(_HEADER_VALUE.fullmatch(value))


def boundary_note(
    feature_setting: Optional[str],
    ran: Optional[LLMDefinition],
    set_aside_ref: Optional[str] = None,
    named: bool = False,
) -> Optional[str]:
    """The sentence Agentic Chat shows with the answer when the boundary changed what ran, or None.

    Each case needs its record to name the model that runs, so a record of a choice that didn't stick says nothing.

    Args:
        feature_setting: The feature the run serves.
        ran: The catalog entry of the model that runs, from where it was finally chosen.
        set_aside_ref: The model an administrator chose that Rails set aside, for the GitLab default or, on a request
            that names a model, for another provider of it. It decides nothing: the note names it only when it is in
            the catalog and this boundary blocks it. Or the reserved value for a self-hosted model that Where models
            run set aside, which the note states only when this boundary turns self-hosted models off.
        named: Whether the request names the model that runs.
    """
    boundary = model_boundary_ctx.get()
    if boundary is None or boundary.malformed or ran is None:
        return None
    definitions = ModelSelectionConfig.instance().get_resolved_llm_definitions()
    return (
        _default_swap_note(feature_setting, ran, definitions)
        or _reroute_note(ran, definitions)
        or (
            _rails_reroute_note(boundary, ran, set_aside_ref, definitions)
            if named
            else (
                _set_aside_note(
                    boundary, feature_setting, ran, set_aside_ref, definitions
                )
                or _self_hosted_set_aside_note(
                    boundary, feature_setting, ran, set_aside_ref
                )
            )
        )
    )


def _default_swap_note(
    feature_setting: Optional[str],
    ran: LLMDefinition,
    definitions: dict[str, LLMDefinition],
) -> Optional[str]:
    swap = model_boundary_default_swap_ctx.get()
    if not swap or swap.served_model != ran.gitlab_identifier:
        return None
    if swap.feature_setting != feature_setting:
        return None
    default = _display_name(definitions.get(swap.default_model), swap.default_model)
    return (
        f"Answered by {_display_name(ran, ran.gitlab_identifier)}. "
        f"{_who(swap.set_by)} doesn't allow {default}, the GitLab default."
    )


def _reroute_note(
    ran: LLMDefinition, definitions: dict[str, LLMDefinition]
) -> Optional[str]:
    reroute = model_boundary_reroute_ctx.get()
    if not reroute or reroute.served_model != ran.gitlab_identifier:
        return None
    requested = definitions.get(reroute.requested_model)
    if requested is None or not requested.provider or not ran.provider:
        return None
    return _reroute_sentence(ran, reroute.set_by, requested.provider)


def _rails_reroute_note(
    boundary: ModelBoundary,
    ran: LLMDefinition,
    set_aside_ref: Optional[str],
    definitions: dict[str, LLMDefinition],
) -> Optional[str]:
    """Case 1 for a model Rails re-routed: the request names the variant that runs and sends the choice it set aside.

    The note shows only when this boundary confirms the re-route: the choice is another variant of the same base model,
    refused for its provider, and what runs is allowed.
    """
    configured = definitions.get(set_aside_ref or "")
    if configured is None or configured.gitlab_identifier == ran.gitlab_identifier:
        return None
    if not configured.base_model or configured.base_model != ran.base_model:
        return None
    if not configured.provider or not ran.provider:
        return None
    refusal = _refusal_for(boundary, configured, set_aside_ref)
    if refusal is None or refusal.rule != RULE_PROVIDER or refusal.set_by is None:
        return None
    if _refusal_for(boundary, ran, ran.gitlab_identifier) is not None:
        return None
    return _reroute_sentence(ran, refusal.set_by, configured.provider)


def _reroute_sentence(ran: LLMDefinition, set_by: str, blocked_provider: str) -> str:
    return (
        f"Answered by {_display_name(ran, ran.gitlab_identifier)} on {ran.provider}. "
        f"{_who(set_by)} doesn't allow {blocked_provider}."
    )


def _set_aside_note(
    boundary: ModelBoundary,
    feature_setting: Optional[str],
    ran: LLMDefinition,
    set_aside_ref: Optional[str],
    definitions: dict[str, LLMDefinition],
) -> Optional[str]:
    feature = (
        ModelSelectionConfig.instance()
        .get_resolved_unit_primitive_config_map()
        .get(feature_setting or "")
    )
    feature_name = _FEATURE_NAMES.get(feature_setting or "")
    configured = definitions.get(set_aside_ref or "")
    if not (feature and feature_name and configured):
        return None
    if ran.gitlab_identifier not in feature.default_model_identifiers:
        return None
    refusal = _refusal_for(boundary, configured, set_aside_ref)
    if refusal is None or refusal.set_by is None:
        return None
    return (
        f"Answered by {_display_name(ran, ran.gitlab_identifier)}, the GitLab default. "
        f"{_who(refusal.set_by)} doesn't allow {_display_name(configured, set_aside_ref)}, "
        f"the model chosen for {feature_name}."
    )


def _self_hosted_set_aside_note(
    boundary: ModelBoundary,
    feature_setting: Optional[str],
    ran: LLMDefinition,
    set_aside_ref: Optional[str],
) -> Optional[str]:
    """Case 4: Where models run set the feature's self-hosted model aside, and the GitLab default ran.

    Rails sends the reserved value, and this boundary has to confirm that self-hosted models are off.
    """
    if set_aside_ref != MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED:
        return None
    if boundary.self_hosted_models_allowed:
        return None
    feature = (
        ModelSelectionConfig.instance()
        .get_resolved_unit_primitive_config_map()
        .get(feature_setting or "")
    )
    if not (feature and _FEATURE_NAMES.get(feature_setting or "")):
        return None
    if ran.gitlab_identifier not in feature.default_model_identifiers:
        return None
    return (
        f"Answered by {_display_name(ran, ran.gitlab_identifier)}. "
        "Self-hosted models are off for this instance."
    )
