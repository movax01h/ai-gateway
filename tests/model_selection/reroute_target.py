from typing import Optional

from ai_gateway.model_selection import LLMDefinition
from ai_gateway.model_selection.model_selection_config import ModelSelectionConfig


def first_other_variant(
    named: str,
    feature_setting: str,
    blocked_providers: set[str],
    config: Optional[ModelSelectionConfig] = None,
) -> LLMDefinition:
    """The variant a provider re-route of ``named`` lands on, read from the catalog the tests run with.

    It applies the rule ``route_named_model`` states, without calling it: the first other variant of the same base model
    in the feature's selectable list that the feature allows and whose provider isn't blocked. Tests that assert a
    re-route target use it, so a catalog change on ``main`` that reorders the list doesn't break them.
    """
    config = config or ModelSelectionConfig.instance()
    definitions = config.get_resolved_llm_definitions()
    feature = config.get_resolved_unit_primitive_config_map()[feature_setting]
    base_model = definitions[named].base_model
    for identifier in feature.selectable_models:
        candidate = definitions.get(identifier)
        if (
            candidate is not None
            and identifier != named
            and candidate.base_model == base_model
            and identifier in feature.allowed_model_identifiers
            and candidate.provider not in blocked_providers
        ):
            return candidate
    raise AssertionError(
        f"{feature_setting} lists no other selectable variant of {named} outside {sorted(blocked_providers)}"
    )
