# pylint: disable=too-many-lines  # large but cohesive test module for model selection config
import functools
import importlib.resources
import json
import re
import threading
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, patch

import pytest
import structlog.testing
import yaml
from gitlab_cloud_connector import GitLabUnitPrimitive
from prometheus_client import REGISTRY
from pydantic import SecretStr, ValidationError
from pyfakefs.fake_filesystem import FakeFilesystem

from ai_gateway.catalog import CatalogDocuments, CatalogLoadError, CatalogProvider
from ai_gateway.config import ConfigModelCatalog
from ai_gateway.model_selection import ModelProvenance
from ai_gateway.model_selection import model_selection_config as module
from ai_gateway.model_selection.model_selection_config import (
    MODEL_RESTRICTIONS_CONFIG_PATH,
    ChatAnthropicDefinition,
    ChatLiteLLMDefinition,
    EmbeddingLiteLLMDefinition,
    ModelRestriction,
    ModelSelectionConfig,
    ModelTagEntry,
    UnitPrimitiveConfig,
    load_model_catalog,
)
from ai_gateway.model_selection.models import MAX_MODEL_RETRIES
from ai_gateway.model_selection.types import (
    EFFORT_LEVELS,
    DefaultModelEntry,
    DevConfig,
)
from lib.feature_flags.context import current_feature_flag_context


# editorconfig-checker-disable
@pytest.fixture(name="mock_fs")
def mock_fs_fixture(fs: FakeFilesystem):
    print(Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection")
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: gitlab-model-1
                requires_paid_credits: false
                model_class_provider: litellm
                max_context_tokens: 200000
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
                  custom_llm_provider: value1
              - name: Model Two
                gitlab_identifier: gitlab-model-2
                requires_paid_credits: false
                model_class_provider: anthropic
                max_context_tokens: 200000
                cost_indicator: "$"
                description: "Model two description."
                params:
                  model: provider-model-2
              - name: Embedding Model
                gitlab_identifier: gitlab-embedding-model
                model_class_provider: litellm_embedding
                max_context_tokens: 200000
                params:
                  custom_llm_provider: openai
                  model: embedding-model-001
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                  - "ask_epic"
                default_models:
                  - "gitlab-model-1"
                selectable_models:
                  - "gitlab-model-1"
                beta_models:
                  - "gitlab-model-2"
              - feature_setting: "multiple_defaults"
                unit_primitives:
                  - "duo_chat"
                default_models:
                  - "gitlab-model-1"
                  - "gitlab-model-2"
                selectable_models:
                  - "gitlab-model-1"
                  - "gitlab-model-2"
            """),
    )


# editorconfig-checker-enable


@pytest.fixture(autouse=True)
def empty_model_restrictions(request):
    """Give every test that fakes the filesystem an empty model_restrictions.yml."""
    if "fs" in request.fixturenames:
        request.getfixturevalue("fs").create_file(
            MODEL_RESTRICTIONS_CONFIG_PATH, contents="restricted_models: []\n"
        )


@pytest.fixture(autouse=True)
def no_flat_rate_flows():
    """Expect no flat-rate flow in the flows map of the test catalogs.

    tests/duo_workflow_service/test_model_scope.py checks the flat-rate flows of the shipped catalog.
    """
    with patch("lib.billing_events.BILL_ONCE_PER_WORKFLOW_FEATURES", frozenset()):
        yield


@pytest.mark.usefixtures("mock_fs")
def test_load_llm_definitions(selection_config):
    assert selection_config.get_llm_definitions() == {
        "gitlab-model-1": ChatLiteLLMDefinition(
            name="Model One",
            gitlab_identifier="gitlab-model-1",
            requires_paid_credits=False,
            max_context_tokens=200000,
            cost_indicator="$",
            description="Model one description.",
            params={"model": "provider-model-1", "custom_llm_provider": "value1"},
        ),
        "gitlab-model-2": ChatAnthropicDefinition(
            name="Model Two",
            gitlab_identifier="gitlab-model-2",
            requires_paid_credits=False,
            max_context_tokens=200000,
            cost_indicator="$",
            description="Model two description.",
            params={"model": "provider-model-2"},
        ),
        "gitlab-embedding-model": EmbeddingLiteLLMDefinition(
            name="Embedding Model",
            gitlab_identifier="gitlab-embedding-model",
            max_context_tokens=200000,
            params={"model": "embedding-model-001", "custom_llm_provider": "openai"},
        ),
    }


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ({"supports_vision": True}, True),
        ({"supports_vision": False}, False),
        ({}, None),
    ],
    ids=["declared-true", "declared-false", "absent"],
)
def test_supports_vision_reads_the_declared_value_or_none(declared, expected):
    # Absent is a distinct state from false: it means "ask litellm's registry",
    # while false means images are stripped before the request.
    definition = ChatLiteLLMDefinition.model_validate(
        {
            "name": "Model",
            "gitlab_identifier": "gitlab-model",
            "max_context_tokens": 1000,
            "params": {"model": "provider-model"},
            **declared,
        }
    )

    assert definition.supports_vision is expected


@pytest.mark.usefixtures("mock_fs")
def test_get_unit_primitive_config(selection_config):
    assert list(selection_config.get_unit_primitive_config()) == [
        UnitPrimitiveConfig(
            feature_setting="test_config",
            unit_primitives=[
                GitLabUnitPrimitive.ASK_COMMIT,
                GitLabUnitPrimitive.ASK_EPIC,
            ],
            default_models=[DefaultModelEntry(identifier="gitlab-model-1")],
            selectable_models=["gitlab-model-1"],
            beta_models=["gitlab-model-2"],
            dev=None,
        ),
        UnitPrimitiveConfig(
            feature_setting="multiple_defaults",
            unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
            default_models=[
                DefaultModelEntry(identifier="gitlab-model-1"),
                DefaultModelEntry(identifier="gitlab-model-2"),
            ],
            selectable_models=["gitlab-model-1", "gitlab-model-2"],
            beta_models=[],
        ),
    ]


@pytest.mark.usefixtures("mock_fs")
def test_get_unit_primitive_config_map(selection_config):
    assert selection_config.get_unit_primitive_config_map() == {
        "test_config": UnitPrimitiveConfig(
            feature_setting="test_config",
            unit_primitives=[
                GitLabUnitPrimitive.ASK_COMMIT,
                GitLabUnitPrimitive.ASK_EPIC,
            ],
            default_models=[DefaultModelEntry(identifier="gitlab-model-1")],
            selectable_models=["gitlab-model-1"],
            beta_models=["gitlab-model-2"],
            dev=None,
        ),
        "multiple_defaults": UnitPrimitiveConfig(
            feature_setting="multiple_defaults",
            unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
            default_models=[
                DefaultModelEntry(identifier="gitlab-model-1"),
                DefaultModelEntry(identifier="gitlab-model-2"),
            ],
            selectable_models=["gitlab-model-1", "gitlab-model-2"],
            beta_models=[],
        ),
    }


@pytest.mark.usefixtures("mock_fs")
def test_is_singleton():
    config_instance_1 = ModelSelectionConfig.instance()
    config_instance_2 = ModelSelectionConfig.instance()

    assert config_instance_1 is config_instance_2


@pytest.mark.usefixtures("mock_fs")
def test_default_models_override_replaces_yaml_defaults():
    """Test that default_models_override replaces default_models for matching feature settings."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={"test_config": ["gitlab-model-2"]}
    )

    unit_primitive_map = config.get_unit_primitive_config_map()

    assert unit_primitive_map["test_config"].default_model_identifiers == [
        "gitlab-model-2"
    ]
    # Unaffected feature settings should retain their YAML defaults.
    assert unit_primitive_map["multiple_defaults"].default_model_identifiers == [
        "gitlab-model-1",
        "gitlab-model-2",
    ]


@pytest.mark.usefixtures("mock_fs")
def test_default_models_override_ignores_unknown_feature_settings():
    """Test that unknown feature settings in the override are silently ignored."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={"nonexistent_feature": ["gitlab-model-1"]}
    )

    unit_primitive_map = config.get_unit_primitive_config_map()

    # All feature settings should retain their YAML defaults.
    assert unit_primitive_map["test_config"].default_model_identifiers == [
        "gitlab-model-1"
    ]
    assert unit_primitive_map["multiple_defaults"].default_model_identifiers == [
        "gitlab-model-1",
        "gitlab-model-2",
    ]


@pytest.mark.usefixtures("mock_fs")
def test_default_models_override_empty_dict_is_noop():
    """Test that an empty override dict leaves all defaults unchanged."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(default_models_override={})

    unit_primitive_map = config.get_unit_primitive_config_map()

    assert unit_primitive_map["test_config"].default_model_identifiers == [
        "gitlab-model-1"
    ]


@pytest.mark.usefixtures("mock_fs")
@pytest.mark.parametrize(
    ("models_for_tags_override", "expected_tags"),
    [
        pytest.param(
            None,
            {"test_config": {}, "multiple_defaults": {}},
            id="omitted_leaves_yaml_tags",
        ),
        pytest.param(
            {"test_config": {"small": "gitlab-model-2"}},
            {
                "test_config": {"small": ModelTagEntry(models=["gitlab-model-2"])},
                "multiple_defaults": {},
            },
            id="feature_key_replaces_yaml_tags",
        ),
        pytest.param(
            {"*": {"small": "gitlab-model-1"}},
            {
                "test_config": {"small": ModelTagEntry(models=["gitlab-model-1"])},
                "multiple_defaults": {
                    "small": ModelTagEntry(models=["gitlab-model-1"])
                },
            },
            id="wildcard_applies_to_all_features",
        ),
        pytest.param(
            {"*": {"small": "gitlab-model-1"}, "test_config": {}},
            {
                "test_config": {},
                "multiple_defaults": {
                    "small": ModelTagEntry(models=["gitlab-model-1"])
                },
            },
            id="feature_key_wins_over_wildcard",
        ),
        pytest.param(
            {"nonexistent": {"small": "gitlab-model-1"}},
            {"test_config": {}, "multiple_defaults": {}},
            id="unknown_feature_setting_is_ignored",
        ),
    ],
)
def test_models_for_tags_override(models_for_tags_override, expected_tags):
    """Test how models_for_tags_override is applied on top of the YAML tags."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        models_for_tags_override=models_for_tags_override,
    )

    unit_primitive_map = config.get_unit_primitive_config_map()

    for feature_setting, tags in expected_tags.items():
        assert unit_primitive_map[feature_setting].models_for_tags == tags


@pytest.mark.usefixtures("mock_fs")
def test_wildcard_override_gives_each_feature_its_own_entry():
    """A wildcard reaches every feature, so the entries have to be distinct objects.

    Sharing one would let a later mutation of a tag on one feature surface on all of them.
    """
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        models_for_tags_override={"*": {"small": "gitlab-model-1"}},
    )

    unit_primitive_map = config.get_unit_primitive_config_map()

    first = unit_primitive_map["test_config"].models_for_tags["small"]
    second = unit_primitive_map["multiple_defaults"].models_for_tags["small"]

    assert first == second
    assert first is not second

    first.models.append("gitlab-model-2")

    assert second.models == ["gitlab-model-1"]


@pytest.mark.usefixtures("mock_fs")
def test_instance_uses_get_config_for_overrides():
    """Test that ModelSelectionConfig.instance() reads overrides from get_config()."""
    ModelSelectionConfig._instance = None
    mock_config = MagicMock()
    mock_config.model_selection.default_models = {"test_config": ["gitlab-model-2"]}
    mock_config.model_selection.models_for_tags = {
        "test_config": {"small": "gitlab-model-1"}
    }
    mock_config.model_selection.model_params = {}
    mock_config.model_selection.prompt_params = {}

    with patch(
        "ai_gateway.model_selection.model_selection_config.get_config",
        return_value=mock_config,
    ):
        instance = ModelSelectionConfig.instance()

    assert instance._default_models_override == {"test_config": ["gitlab-model-2"]}
    unit_primitive_map = instance.get_unit_primitive_config_map()
    assert unit_primitive_map["test_config"].default_model_identifiers == [
        "gitlab-model-2"
    ]
    assert unit_primitive_map["test_config"].models_for_tags == {
        "small": ModelTagEntry(models=["gitlab-model-1"])
    }


@pytest.mark.usefixtures("mock_fs")
def test_model_params_override_merges_params():
    """Test that model_params_override merges params into the corresponding model definition."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        model_params_override={"gitlab-model-1": {"model": "overridden-model-id"}},
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].params.model == "overridden-model-id"
    # Other params should remain unchanged
    assert llm_definitions["gitlab-model-1"].params.custom_llm_provider == "value1"
    # Unaffected models should retain their original params
    assert llm_definitions["gitlab-model-2"].params.model == "provider-model-2"


@pytest.mark.usefixtures("mock_fs")
def test_model_params_override_rejects_max_retries_above_cap():
    """Test that AIGW_MODEL_SELECTION__MODEL_PARAMS cannot raise max_retries above the cap."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        model_params_override={
            "gitlab-model-1": {"max_retries": MAX_MODEL_RETRIES + 1}
        },
    )

    with pytest.raises(ValidationError, match="max_retries"):
        config.get_llm_definitions()


@pytest.mark.usefixtures("mock_fs")
def test_model_params_override_ignores_unknown_identifiers():
    """Test that unknown gitlab_identifiers in model_params_override are silently ignored."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        model_params_override={"nonexistent-model": {"model": "some-arn"}},
    )

    llm_definitions = config.get_llm_definitions()

    # All models should retain their original params
    assert llm_definitions["gitlab-model-1"].params.model == "provider-model-1"
    assert llm_definitions["gitlab-model-2"].params.model == "provider-model-2"


@pytest.mark.usefixtures("mock_fs")
def test_model_params_override_empty_dict_is_noop():
    """Test that an empty model_params_override leaves all model params unchanged."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        model_params_override={},
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].params.model == "provider-model-1"
    assert llm_definitions["gitlab-model-2"].params.model == "provider-model-2"


@pytest.mark.usefixtures("mock_fs")
def test_model_params_override_none_is_noop():
    """Test that None model_params_override leaves all model params unchanged."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        model_params_override=None,
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].params.model == "provider-model-1"
    assert llm_definitions["gitlab-model-2"].params.model == "provider-model-2"


@pytest.mark.usefixtures("mock_fs")
def test_prompt_params_override_merges_prompt_params():
    """Test that prompt_params_override merges into the corresponding model definition."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        prompt_params_override={"gitlab-model-1": {"vertex_location": "us-east5"}},
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].prompt_params.vertex_location == "us-east5"
    # Unaffected models should retain their original (empty) prompt_params
    assert llm_definitions["gitlab-model-2"].prompt_params.vertex_location is None
    # The model params should be untouched by a prompt_params override
    assert llm_definitions["gitlab-model-1"].params.model == "provider-model-1"


@pytest.mark.usefixtures("mock_fs")
def test_prompt_params_override_sets_bedrock_model_id():
    """Test that a Bedrock inference profile ARN can be set via prompt_params model_id."""
    ModelSelectionConfig._instance = None
    arn = "arn:aws:bedrock:us-east-2:681816819199:application-inference-profile/oitsuvtb0pij"
    config = ModelSelectionConfig(
        default_models_override={},
        prompt_params_override={"gitlab-model-1": {"model_id": arn}},
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].prompt_params.model_id == arn
    assert llm_definitions["gitlab-model-2"].prompt_params.model_id is None


@pytest.mark.usefixtures("mock_fs")
def test_prompt_params_override_ignores_unknown_identifiers():
    """Test that unknown gitlab_identifiers in prompt_params_override are silently ignored."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        prompt_params_override={"nonexistent-model": {"vertex_location": "us-east5"}},
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].prompt_params.vertex_location is None
    assert llm_definitions["gitlab-model-2"].prompt_params.vertex_location is None


@pytest.mark.usefixtures("mock_fs")
def test_prompt_params_override_none_is_noop():
    """Test that None prompt_params_override leaves all prompt_params unchanged."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        prompt_params_override=None,
    )

    llm_definitions = config.get_llm_definitions()

    assert llm_definitions["gitlab-model-1"].prompt_params.vertex_location is None
    assert llm_definitions["gitlab-model-2"].prompt_params.vertex_location is None


@pytest.mark.usefixtures("mock_fs")
def test_instance_uses_get_config_for_prompt_params():
    """Test that ModelSelectionConfig.instance() reads prompt_params from get_config()."""
    ModelSelectionConfig._instance = None
    mock_config = MagicMock()
    mock_config.model_selection.default_models = {}
    mock_config.model_selection.models_for_tags = {}
    mock_config.model_selection.model_params = {}
    mock_config.model_selection.prompt_params = {
        "gitlab-model-1": {"vertex_location": "us-east5"}
    }

    with patch(
        "ai_gateway.model_selection.model_selection_config.get_config",
        return_value=mock_config,
    ):
        instance = ModelSelectionConfig.instance()

    assert instance._prompt_params_override == {
        "gitlab-model-1": {"vertex_location": "us-east5"}
    }
    llm_definitions = instance.get_llm_definitions()
    assert llm_definitions["gitlab-model-1"].prompt_params.vertex_location == "us-east5"


@pytest.mark.usefixtures("mock_fs")
def test_instance_uses_get_config_for_model_params():
    """Test that ModelSelectionConfig.instance() reads model_params from get_config()."""
    ModelSelectionConfig._instance = None
    mock_config = MagicMock()
    mock_config.model_selection.default_models = {}
    mock_config.model_selection.models_for_tags = {}
    mock_config.model_selection.prompt_params = {}
    mock_config.model_selection.model_params = {
        "gitlab-model-1": {
            "model": "arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/abc123"
        }
    }

    with patch(
        "ai_gateway.model_selection.model_selection_config.get_config",
        return_value=mock_config,
    ):
        instance = ModelSelectionConfig.instance()

    assert instance._model_params_override == {
        "gitlab-model-1": {
            "model": "arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/abc123"
        }
    }
    llm_definitions = instance.get_llm_definitions()
    assert (
        llm_definitions["gitlab-model-1"].params.model
        == "arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/abc123"
    )


@pytest.mark.usefixtures("mock_fs")
def test_singleton_caches_yaml_loading():
    """Test that YAML is only loaded once when using the module-level singleton.

    This is a regression test for a bug where __init__ was resetting the cache to None on every instantiation, causing
    YAML to be re-parsed on every request. Now we use a module-level singleton to ensure YAML is loaded only once.
    """
    ModelSelectionConfig._instance = None
    # Track how many times yaml.safe_load is called
    original_safe_load = __import__("yaml").safe_load
    call_count = 0

    def counting_safe_load(*args, **kwargs):
        nonlocal call_count  # Allow modifying outer scope variable
        call_count += 1
        return original_safe_load(*args, **kwargs)

    with patch("yaml.safe_load", side_effect=counting_safe_load):
        # First access loads the whole catalog once: models.yml, unit_primitives.yml and model_restrictions.yml
        config = ModelSelectionConfig.instance()
        llm_defs1 = config.get_llm_definitions()
        unit_primitives1 = config.get_unit_primitive_config_map()

        first_load_count = call_count
        assert first_load_count == 3, "Should load 3 YAML files on first access"

        # Second access - should NOT reload YAML (uses cached data)
        llm_defs2 = config.get_llm_definitions()
        unit_primitives2 = config.get_unit_primitive_config_map()

        second_load_count = call_count

        assert second_load_count == first_load_count, (
            f"YAML was reloaded! Expected {first_load_count} calls, "
            f"but got {second_load_count}. The cache was not preserved."
        )

        assert llm_defs2 is llm_defs1
        assert unit_primitives2 is unit_primitives1


@pytest.mark.usefixtures("mock_fs")
def test_get_model(selection_config):
    assert selection_config.get_model("gitlab-model-1") == ChatLiteLLMDefinition(
        name="Model One",
        gitlab_identifier="gitlab-model-1",
        requires_paid_credits=False,
        max_context_tokens=200000,
        cost_indicator="$",
        description="Model one description.",
        params={"model": "provider-model-1", "custom_llm_provider": "value1"},
    )


@pytest.mark.usefixtures("mock_fs")
def test_get_model_missing_key(selection_config):
    with pytest.raises(ValueError):
        selection_config.get_model("non-existing-model")


@pytest.mark.usefixtures("mock_fs")
def test_get_model_for_feature(selection_config):
    assert selection_config.get_model_for_feature(
        "test_config"
    ) == ChatLiteLLMDefinition(
        name="Model One",
        gitlab_identifier="gitlab-model-1",
        requires_paid_credits=False,
        max_context_tokens=200000,
        cost_indicator="$",
        description="Model one description.",
        params={"model": "provider-model-1", "custom_llm_provider": "value1"},
    )


@pytest.mark.usefixtures("mock_fs")
def test_get_model_for_feature_with_multiple_defaults(selection_config):
    """Load-balances across all default models via random.choices (uniform when no weights)."""
    with patch(
        "random.choices", return_value=["gitlab-model-2"]
    ) as mock_random_choices:
        assert selection_config.get_model_for_feature(
            "multiple_defaults"
        ) == ChatAnthropicDefinition(
            name="Model Two",
            gitlab_identifier="gitlab-model-2",
            requires_paid_credits=False,
            max_context_tokens=200000,
            cost_indicator="$",
            description="Model two description.",
            params={"model": "provider-model-2"},
        )

        mock_random_choices.assert_called_once_with(
            ["gitlab-model-1", "gitlab-model-2"], weights=None, k=1
        )


@pytest.mark.usefixtures("mock_fs")
def test_get_model_for_feature_with_weights(selection_config):
    """When weights are set, random.choices is called with the correct weights."""
    weighted_config = UnitPrimitiveConfig(
        feature_setting="multiple_defaults",
        unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
        default_models=[
            DefaultModelEntry(identifier="gitlab-model-1", weight=70.0),
            DefaultModelEntry(identifier="gitlab-model-2", weight=30.0),
        ],
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    with patch.object(
        selection_config,
        "get_resolved_unit_primitive_config_map",
        return_value={"multiple_defaults": weighted_config},
    ):
        with patch(
            "random.choices", return_value=["gitlab-model-1"]
        ) as mock_random_choices:
            result = selection_config.get_model_for_feature("multiple_defaults")

        assert result.gitlab_identifier == "gitlab-model-1"
        mock_random_choices.assert_called_once_with(
            ["gitlab-model-1", "gitlab-model-2"], weights=[70.0, 30.0], k=1
        )


@pytest.mark.usefixtures("mock_fs")
def test_default_model_entry_weight_all_or_none_validation():
    """UnitPrimitiveConfig raises when only some default_models entries have weights."""
    with pytest.raises(ValidationError, match="weight must be specified for all"):
        UnitPrimitiveConfig(
            feature_setting="bad_config",
            unit_primitives=[],
            default_models=[
                DefaultModelEntry(identifier="gitlab-model-1", weight=70.0),
                DefaultModelEntry(identifier="gitlab-model-2"),  # missing weight
            ],
            selectable_models=["gitlab-model-1", "gitlab-model-2"],
        )


@pytest.mark.usefixtures("mock_fs")
def test_default_model_entry_negative_weight_is_rejected():
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        DefaultModelEntry(identifier="gitlab-model-1", weight=-1)


def test_default_model_entry_all_zero_weights_are_rejected():
    with pytest.raises(
        ValidationError, match="at least one default_models weight must be above 0"
    ):
        UnitPrimitiveConfig(
            feature_setting="all_zero",
            unit_primitives=["complete_code"],
            default_models=[
                DefaultModelEntry(identifier="gitlab-model-1", weight=0),
                DefaultModelEntry(identifier="gitlab-model-2", weight=0),
            ],
        )


def test_default_model_entry_no_weights_passes_validation():
    """UnitPrimitiveConfig is valid when no default_models entries have weights."""
    upc = UnitPrimitiveConfig(
        feature_setting="no_weights",
        unit_primitives=[],
        default_models=[
            DefaultModelEntry(identifier="gitlab-model-1"),
            DefaultModelEntry(identifier="gitlab-model-2"),
        ],
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    assert upc.default_model_weights is None


@pytest.mark.usefixtures("mock_fs")
def test_default_model_entry_all_weights_passes_validation():
    """UnitPrimitiveConfig is valid when all default_models entries have weights."""
    upc = UnitPrimitiveConfig(
        feature_setting="all_weights",
        unit_primitives=[],
        default_models=[
            DefaultModelEntry(identifier="gitlab-model-1", weight=70.0),
            DefaultModelEntry(identifier="gitlab-model-2", weight=30.0),
        ],
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    assert upc.default_model_weights == [70.0, 30.0]


@pytest.mark.usefixtures("mock_fs")
def test_default_model_identifiers_property():
    """default_model_identifiers returns a flat list of identifier strings."""
    upc = UnitPrimitiveConfig(
        feature_setting="test",
        unit_primitives=[],
        default_models=[
            DefaultModelEntry(identifier="gitlab-model-1", weight=60.0),
            DefaultModelEntry(identifier="gitlab-model-2", weight=40.0),
        ],
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    assert upc.default_model_identifiers == ["gitlab-model-1", "gitlab-model-2"]


@pytest.mark.usefixtures("mock_fs")
def test_coerce_default_models_from_plain_strings():
    """Plain strings in default_models are coerced to DefaultModelEntry objects."""
    upc = UnitPrimitiveConfig(
        feature_setting="test",
        unit_primitives=[],
        default_models=["gitlab-model-1", "gitlab-model-2"],
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    assert upc.default_models == [
        DefaultModelEntry(identifier="gitlab-model-1"),
        DefaultModelEntry(identifier="gitlab-model-2"),
    ]
    assert upc.default_model_identifiers == ["gitlab-model-1", "gitlab-model-2"]


def test_coerce_default_models_rejects_invalid_types():
    """Coercion from plain strings must not hide type errors for non-string entries."""
    with pytest.raises(ValidationError, match="Input should be a valid list"):
        UnitPrimitiveConfig(
            feature_setting="bad_config",
            unit_primitives=[],
            default_models=42,
            selectable_models=[],
        )


def test_get_model_for_feature_no_feature(selection_config):
    with pytest.raises(ValueError, match="Invalid feature setting: random-feature"):
        selection_config.get_model_for_feature("random-feature")


def test_validate_without_error(selection_config):
    selection_config.validate()


def test_validate_with_error(selection_config, fs: FakeFilesystem):
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "non_existent_model"
                selectable_models:
                  - "model_1"
                  - "another_non_existent_model"
                beta_models:
                  - "third_non_existent_model"
            """),
    )

    # Create a models.yml file with valid models
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: model_1
                max_context_tokens: 200000
                model_class_provider: anthropic
                params:
                  model: provider-model-1
            """),
    )
    # editorconfig-checker-enable

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    error_message = str(excinfo.value)
    assert "non_existent_model" in error_message
    assert "another_non_existent_model" in error_message
    assert "third_non_existent_model" in error_message


def _create_config_with_flows(fs: FakeFilesystem, flows: str) -> None:
    """Write a valid models.yml, and a unit_primitives.yml with one feature and the given `flows` map."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: model_1
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
            """),
    )
    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "model_1"
                selectable_models:
                  - "model_1"
            """)
        + dedent(flows),
    )
    # editorconfig-checker-enable


# editorconfig-checker-disable
def test_get_flow_features(selection_config, fs: FakeFilesystem):
    _create_config_with_flows(
        fs,
        """
        flows:
          my_flow: [test_config]
        """,
    )

    assert selection_config.get_flow_features() == {"my_flow": ("test_config",)}


@pytest.mark.usefixtures("mock_fs")
def test_get_flow_features_without_a_flows_map(selection_config):
    assert selection_config.get_flow_features() == {}


def test_validate_with_valid_flow_features(selection_config, fs: FakeFilesystem):
    _create_config_with_flows(
        fs,
        """
        flows:
          my_flow: [test_config]
        """,
    )

    selection_config.validate()


def test_validate_rejects_invalid_flow_features(selection_config, fs: FakeFilesystem):
    _create_config_with_flows(
        fs,
        """
        flows:
          empty_flow: []
          repeated_flow: [test_config, test_config]
          unknown_flow: [not_a_feature]
        """,
    )

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    error_message = str(excinfo.value)
    assert "Flow 'empty_flow' in the flows map lists no feature" in error_message
    assert (
        "Flow 'repeated_flow' in the flows map lists a feature more than once"
        in error_message
    )
    assert (
        "Flow 'unknown_flow' in the flows map lists 'not_a_feature', which is not a feature setting"
        in error_message
    )


def test_validate_rejects_a_flat_rate_flow_without_one_feature(
    selection_config, fs: FakeFilesystem
):
    _create_config_with_flows(
        fs,
        """
        flows:
          my_flow: [test_config]
          two_feature_flow: [test_config, other_config]
        """,
    )

    with (
        patch(
            "lib.billing_events.BILL_ONCE_PER_WORKFLOW_FEATURES",
            frozenset({"my_flow", "missing_flow", "two_feature_flow"}),
        ),
        pytest.raises(ValueError) as excinfo,
    ):
        selection_config.validate()

    assert (
        "Flat-rate flow 'missing_flow' must list exactly one feature in the flows map"
        in str(excinfo.value)
    )
    assert (
        "Flat-rate flow 'two_feature_flow' must list exactly one feature in the flows map"
        in str(excinfo.value)
    )
    assert "Flat-rate flow 'my_flow'" not in str(excinfo.value)


# editorconfig-checker-enable


def test_validate_default_model_not_in_selectable_models(
    selection_config, fs: FakeFilesystem
):
    """Test that validation fails when default models are not in selectable_models."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: model_1
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
              - name: Model Two
                gitlab_identifier: model_2
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$"
                description: "Model two description."
                params:
                  model: provider-model-2
              - name: Model Three
                gitlab_identifier: model_3
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$$"
                description: "Model three description."
                params:
                  model: provider-model-3
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "model_1"
                selectable_models:
                  - "model_2"
                  - "model_3"
              - feature_setting: "config_with_multiple_defaults"
                unit_primitives:
                  - "generate_code"
                default_models:
                  - "model_1"
                  - "model_2"
                  - "model_3"
                selectable_models:
                  - "model_1"
              - feature_setting: "another_config"
                unit_primitives:
                  - "generate_code"
                default_models:
                  - "model_2"
                selectable_models:
                  - "model_1"
                  - "model_3"
            """),
    )
    # editorconfig-checker-enable

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    error_message = str(excinfo.value)
    expected_error = (
        "Default models must be included in selectable_models:\n"
        "  - Feature 'test_config' has default model 'model_1' that is not in selectable_models.\n"
        "  - Feature 'config_with_multiple_defaults' has default model 'model_2' that is not in selectable_models.\n"
        "  - Feature 'config_with_multiple_defaults' has default model 'model_3' that is not in selectable_models.\n"
        "  - Feature 'another_config' has default model 'model_2' that is not in selectable_models."
    )
    assert error_message == expected_error


def test_validate_default_model_requires_paid_credits(
    selection_config, fs: FakeFilesystem
):
    """Test that validation fails when a default model requires paid credits."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Free Model
                gitlab_identifier: free_model
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Free model description."
                params:
                  model: provider-free-model
              - name: Paid Model
                gitlab_identifier: paid_model
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$$"
                description: "Paid model description."
                params:
                  model: provider-paid-model
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "free_default"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "free_model"
                selectable_models:
                  - "free_model"
                  - "paid_model"
              - feature_setting: "paid_default"
                unit_primitives:
                  - "generate_code"
                default_models:
                  - "free_model"
                  - "paid_model"
                selectable_models:
                  - "free_model"
                  - "paid_model"
            """),
    )
    # editorconfig-checker-enable

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    assert str(excinfo.value) == (
        "Default models must set requires_paid_credits: false:\n"
        "  - Feature 'paid_default' has default model 'paid_model' that requires paid credits."
    )


def test_get_proxy_models_for_provider(selection_config, fs: FakeFilesystem):
    """Test that get_proxy_models_for_provider returns models with matching proxy_provider."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Claude Sonnet
                gitlab_identifier: claude_sonnet
                max_context_tokens: 200000
                proxy_provider: anthropic
                model_class_provider: anthropic
                params:
                  model: claude-sonnet-4-5-20250929
              - name: Claude Opus
                gitlab_identifier: claude_opus
                max_context_tokens: 200000
                proxy_provider:
                  - anthropic
                  - openai
                model_class_provider: anthropic
                params:
                  model: claude-opus-4-5-20251101
              - name: GPT Model
                gitlab_identifier: gpt_model
                max_context_tokens: 128000
                proxy_provider: openai
                model_class_provider: openai
                params:
                  model: gpt-5
              - name: Non-proxy Model
                gitlab_identifier: non_proxy
                max_context_tokens: 200000
                model_class_provider: anthropic
                params:
                  model: some-model
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives: []
            """),
    )
    # editorconfig-checker-enable

    # Test anthropic provider
    anthropic_models = selection_config.get_proxy_models_for_provider("anthropic")
    assert set(anthropic_models) == {
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-5-20251101",
    }

    # Test openai provider
    openai_models = selection_config.get_proxy_models_for_provider("openai")
    assert set(openai_models) == {"claude-opus-4-5-20251101", "gpt-5"}

    # Test unknown provider returns empty list
    unknown_models = selection_config.get_proxy_models_for_provider("unknown")
    assert not unknown_models


@pytest.mark.parametrize(
    ("proxy_provider", "expected"),
    [
        ("anthropic", "anthropic"),
        (["anthropic", "openai"], ["anthropic", "openai"]),
        (None, None),
        ([], []),
    ],
)
def test_proxy_provider_accepts_and_preserves_scalar_list_and_empty_values(
    proxy_provider, expected
):
    """A scalar remains serialized as a scalar while multi-protocol values stay lists."""
    definition = ChatAnthropicDefinition(
        name="Claude",
        gitlab_identifier="claude",
        max_context_tokens=200000,
        proxy_provider=proxy_provider,
        params={"model": "claude-test"},
    )

    assert definition.model_dump()["proxy_provider"] == expected


@pytest.mark.parametrize(
    "proxy_provider",
    [1, {"anthropic": True}, ["anthropic", 1]],
)
def test_proxy_provider_rejects_non_string_or_non_list_values(proxy_provider):
    """Invalid protocol shapes must not silently broaden the proxy allowlist."""
    with pytest.raises(ValidationError):
        ChatAnthropicDefinition(
            name="Claude",
            gitlab_identifier="claude",
            max_context_tokens=200000,
            proxy_provider=proxy_provider,
            params={"model": "claude-test"},
        )


@pytest.mark.parametrize(
    "proxy_provider_yaml",
    [
        "proxy_provider: !!set {anthropic: null, openai: null}",
        "proxy_provider: [!!binary YW50aHJvcGlj]",
    ],
)
def test_proxy_provider_rejects_non_list_yaml_collections_and_non_string_elements(
    proxy_provider_yaml,
):
    """YAML sets and bytes cannot be coerced into proxy protocol allowlist entries."""
    proxy_provider = yaml.safe_load(proxy_provider_yaml)["proxy_provider"]

    with pytest.raises(ValidationError):
        ChatAnthropicDefinition(
            name="Claude",
            gitlab_identifier="claude",
            max_context_tokens=200000,
            proxy_provider=proxy_provider,
            params={"model": "claude-test"},
        )


def test_proxy_provider_matching_is_exact_and_empty_values_deny_access():
    """Protocol names are exact allowlist entries, never prefixes or implicit defaults."""
    definition = ChatAnthropicDefinition(
        name="Claude",
        gitlab_identifier="claude",
        max_context_tokens=200000,
        proxy_provider=["anthropic", "openai"],
        params={"model": "claude-test"},
    )
    no_proxy_definition = ChatAnthropicDefinition(
        name="No proxy",
        gitlab_identifier="no_proxy",
        max_context_tokens=200000,
        proxy_provider=[],
        params={"model": "claude-no-proxy"},
    )

    assert definition.supports_proxy_provider("anthropic")
    assert definition.supports_proxy_provider("openai")
    assert not definition.supports_proxy_provider("anthropic-compatible")
    assert not no_proxy_definition.supports_proxy_provider("anthropic")


def test_selectable_models_have_required_fields(selection_config):
    """Test that UI-selectable models in unit_primitives.yml have a cost_indicator and description."""
    llm_definitions = selection_config.get_llm_definitions()

    missing_cost_indicator = [
        (upc.feature_setting, model_id)
        for upc in selection_config.get_unit_primitive_config()
        for model_id in upc.selectable_models
        if model_id in llm_definitions
        and llm_definitions[model_id].cost_indicator is None
    ]

    missing_description = [
        (upc.feature_setting, model_id)
        for upc in selection_config.get_unit_primitive_config()
        for model_id in upc.selectable_models
        if model_id in llm_definitions and llm_definitions[model_id].description is None
    ]

    errors = []
    if missing_cost_indicator:
        errors.append(
            "The following selectable models are missing a cost_indicator:\n"
            + "\n".join(
                f"  - feature '{f}': model '{m}'" for f, m in missing_cost_indicator
            )
        )
    if missing_description:
        errors.append(
            "The following selectable models are missing a description:\n"
            + "\n".join(
                f"  - feature '{f}': model '{m}'" for f, m in missing_description
            )
        )

    assert not errors, "\n".join(errors)


@pytest.mark.usefixtures("mock_fs")
def test_get_model_for_feature_with_tags_config(selection_config):
    """get_model_for_feature should use default_models when models_for_tags is set."""
    models_config = UnitPrimitiveConfig(
        feature_setting="test_config",
        unit_primitives=[],
        default_models=["gitlab-model-2"],
        models_for_tags={
            "small": "gitlab-model-1",
            "large": "gitlab-model-2",
        },
        selectable_models=["gitlab-model-1", "gitlab-model-2"],
    )
    with patch.object(
        selection_config,
        "get_unit_primitive_config_map",
        return_value={"test_config": models_config},
    ):
        result = selection_config.get_model_for_feature("test_config")
        assert result.gitlab_identifier == "gitlab-model-2"


def test_validate_with_tags_field(selection_config, fs: FakeFilesystem):
    """Validate() should check model IDs in models_for_tags."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Small Model
                gitlab_identifier: small-model
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Small model description."
                params:
                  model: claude-haiku
              - name: Large Model
                gitlab_identifier: large-model
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$"
                description: "Large model description."
                params:
                  model: claude-sonnet
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_model_size"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "large-model"
                models_for_tags:
                  small: "small-model"
                  large: "large-model"
                selectable_models:
                  - "small-model"
                  - "large-model"
            """),
    )
    # editorconfig-checker-enable

    selection_config.validate()


def test_validate_with_invalid_tags_field(selection_config, fs: FakeFilesystem):
    """Validate() should report model IDs in models_for_tags that don't exist."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Large Model
                gitlab_identifier: large-model
                max_context_tokens: 200000
                model_class_provider: anthropic
                params:
                  model: claude-sonnet
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_model_size"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "large-model"
                models_for_tags:
                  small: "non-existent-small"
                  large: "large-model"
                selectable_models:
                  - "non-existent-small"
                  - "large-model"
            """),
    )
    # editorconfig-checker-enable

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    assert "non-existent-small" in str(excinfo.value)


@pytest.mark.usefixtures("mock_fs")
def test_validate_rejects_unknown_model_id_from_models_for_tags_override():
    """Validate() should report model IDs introduced by the override that don't exist."""
    ModelSelectionConfig._instance = None
    config = ModelSelectionConfig(
        default_models_override={},
        models_for_tags_override={"test_config": {"small": "non-existent-override"}},
    )

    with pytest.raises(ValueError) as excinfo:
        config.validate()

    assert "non-existent-override" in str(excinfo.value)


@pytest.fixture(name="size_preference_model_dir")
def size_preference_model_dir_fixture(fs: FakeFilesystem):
    """Shared fixture for tag-based model routing validation tests.

    Creates a minimal models.yml with small and large models for testing models_for_tags validation scenarios.
    """
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Small Model
                gitlab_identifier: small-model
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Small model description."
                params:
                  model: claude-haiku
              - name: Large Model
                gitlab_identifier: large-model
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$"
                description: "Large model description."
                params:
                  model: claude-sonnet
            """),
    )
    # editorconfig-checker-enable

    return model_selection_dir


def test_validate_tags_without_selectable_models_passes(
    selection_config,
    size_preference_model_dir: Path,
    fs: FakeFilesystem,
):
    """Server-side tag routing without selectable_models should pass validation.

    A feature using models_for_tags for pure server-side routing has no UI model picker, so requiring default_model to
    be in selectable_models is incorrect. Validation must only enforce that constraint when selectable_models is non-
    empty.
    """
    # editorconfig-checker-disable
    fs.create_file(
        size_preference_model_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_model_size"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "large-model"
                models_for_tags:
                  small: "small-model"
                  large: "large-model"
            """),
    )
    # editorconfig-checker-enable

    selection_config.validate()  # must not raise


def test_validate_tags_models_not_required_in_selectable(
    selection_config,
    size_preference_model_dir: Path,
    fs: FakeFilesystem,
):
    """models_for_tags values don't need to appear in selectable_models.

    Tag-mapped models are resolved server-side; selectable_models is the UI model picker list. They are orthogonal: a
    model can be used for tag routing without being exposed to users as a UI choice, and vice-versa.
    """
    # editorconfig-checker-disable
    # large-model is selectable; small-model is only used for tag routing
    fs.create_file(
        size_preference_model_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_model_size"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "large-model"
                models_for_tags:
                  small: "small-model"
                selectable_models:
                  - "large-model"
            """),
    )
    # editorconfig-checker-enable

    selection_config.validate()  # must not raise


@pytest.fixture(name="write_tag_policy")
def write_tag_policy_fixture(size_preference_model_dir: Path, fs: FakeFilesystem):
    """Write a unit_primitives.yml whose feature settings carry the given tag entries."""

    def _write(**tags_by_feature: dict) -> None:
        fs.create_file(
            size_preference_model_dir / "unit_primitives.yml",
            contents=yaml.safe_dump(
                {
                    "configurable_unit_primitives": [
                        {
                            "feature_setting": feature_setting,
                            "unit_primitives": ["ask_commit"],
                            "default_models": ["large-model"],
                            "models_for_tags": tags,
                        }
                        for feature_setting, tags in tags_by_feature.items()
                    ]
                }
            ),
        )

    return _write


@pytest.mark.parametrize(
    ("tag_entry", "expected"),
    [
        pytest.param(
            "small-model",
            ModelTagEntry(models=["small-model"], keywords=[]),
            id="bare-model-id",
        ),
        pytest.param(
            {"models": ["small-model"]},
            ModelTagEntry(models=["small-model"], keywords=[]),
            id="mapping-without-keywords",
        ),
        pytest.param(
            {"models": ["small-model"], "keywords": ["typo", "readme"]},
            ModelTagEntry(models=["small-model"], keywords=["typo", "readme"]),
            id="mapping-with-keywords",
        ),
        pytest.param(
            {"models": ["small-model", "large-model"]},
            ModelTagEntry(models=["small-model", "large-model"], keywords=[]),
            id="mapping-with-several-models",
        ),
    ],
)
def test_tag_entry_spellings_load_to_one_shape(
    selection_config, write_tag_policy, tag_entry, expected
):
    """Every spelling normalises to the same ModelTagEntry."""
    write_tag_policy(test_model_size={"small": tag_entry})

    tags = selection_config.get_unit_primitive_config_map()[
        "test_model_size"
    ].models_for_tags

    assert tags["small"] == expected
    selection_config.validate()  # must not raise


@pytest.mark.parametrize(
    "tag_entry",
    [
        pytest.param("model-that-does-not-exist", id="bare-model-id"),
        pytest.param(
            {"models": ["small-model", "model-that-does-not-exist"]}, id="mapping"
        ),
    ],
)
def test_validate_rejects_tag_models_missing_from_models_yml(
    selection_config, write_tag_policy, tag_entry
):
    write_tag_policy(test_model_size={"small": tag_entry})

    with pytest.raises(ValueError, match="model-that-does-not-exist"):
        selection_config.validate()


def test_tag_entry_rejects_removed_candidates_field(selection_config, write_tag_policy):
    """`candidates` was removed; a leftover key must fail loudly rather than be ignored."""
    write_tag_policy(
        test_model_size={
            "small": {"models": ["small-model"], "candidates": ["large-model"]}
        }
    )

    with pytest.raises(ValueError, match="candidates"):
        selection_config.get_unit_primitive_config_map()


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        pytest.param(
            "Fix the typo in the README",
            ("small", ["typo", "readme"]),
            id="every-matched-keyword",
        ),
        pytest.param(
            "Plan the refactor of the auth module",
            ("large", ["refactor"]),
            id="large-keyword",
        ),
        pytest.param("REFACTOR this", ("large", ["refactor"]), id="case-insensitive"),
        pytest.param(
            "Refactor the parser and fix a typo",
            ("large", ["refactor"]),
            id="first-declared-tag-wins",
        ),
        pytest.param("Add pagination to the issues list", None, id="no-match"),
        pytest.param("", None, id="empty-goal"),
        pytest.param(
            "Fix two typos in the docs", ("small", ["typo"]), id="plural-form"
        ),
        pytest.param("Refactoring the parser", ("large", ["refactor"]), id="verb-form"),
        pytest.param(
            "Renamed the helper for clarity",
            ("small", ["rename"]),
            id="verb-form-e-final",
        ),
        pytest.param(
            "Renaming the helpers", ("small", ["rename"]), id="progressive-e-final"
        ),
        pytest.param(
            "Improve the typography of the landing page",
            None,
            id="no-match-inside-word",
        ),
    ],
)
def test_resolve_tag_for_goal(selection_config, write_tag_policy, goal, expected):
    write_tag_policy(
        test_model_size={
            "large": {"models": ["large-model"], "keywords": ["refactor"]},
            "small": {
                "models": ["small-model"],
                "keywords": ["typo", "readme", "rename"],
            },
        }
    )

    assert selection_config.resolve_tag_for_goal("test_model_size", goal) == expected


def test_resolve_tag_for_goal_without_keywords(selection_config, write_tag_policy):
    write_tag_policy(test_model_size={"large": {"models": ["large-model"]}})

    assert selection_config.resolve_tag_for_goal("test_model_size", "Refactor") is None


def test_tag_entry_rejects_an_empty_model_list(selection_config, write_tag_policy):
    """A tag serving no models is a config error, not a silent no-op."""
    write_tag_policy(test_model_size={"small": {"models": []}})

    with pytest.raises(ValueError):
        selection_config.get_unit_primitive_config_map()


def test_get_unit_primitive_config_map_with_deprecated_models(
    selection_config, fs: FakeFilesystem
):
    """deprecated_models on a feature_setting should parse into FeatureDeprecatedModel entries."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: gitlab-model-1
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
              - name: Model Two
                gitlab_identifier: gitlab-model-2
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$"
                description: "Model two description."
                params:
                  model: provider-model-2
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "gitlab-model-1"
                selectable_models:
                  - "gitlab-model-1"
                  - "gitlab-model-2"
                deprecated_models:
                  - identifier: "gitlab-model-2"
                    deprecation_date: "2026-08-05"
                    removal_version: "19.6"
            """),
    )
    # editorconfig-checker-enable

    deprecated = selection_config.get_unit_primitive_config_map()[
        "test_config"
    ].deprecated_models

    assert len(deprecated) == 1
    assert deprecated[0].identifier == "gitlab-model-2"
    assert str(deprecated[0].deprecation_date) == "2026-08-05"
    assert deprecated[0].removal_version == "19.6"


def test_validate_deprecated_model_not_in_selectable_models(
    selection_config, fs: FakeFilesystem
):
    """Validation should fail when a feature-deprecated model isn't in that feature's selectable_models."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: model_1
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
              - name: Model Two
                gitlab_identifier: model_2
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$$"
                description: "Model two description."
                params:
                  model: provider-model-2
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "model_1"
                selectable_models:
                  - "model_1"
                deprecated_models:
                  - identifier: "model_2"
                    deprecation_date: "2026-08-05"
                    removal_version: "19.6"
            """),
    )
    # editorconfig-checker-enable

    with pytest.raises(ValueError) as excinfo:
        selection_config.validate()

    error_message = str(excinfo.value)
    expected_error = (
        "Feature-deprecated models must be included in selectable_models:\n"
        "  - Feature 'test_config' has deprecated model 'model_2' that is not in selectable_models."
    )
    assert error_message == expected_error


def test_validate_with_valid_deprecated_model(selection_config, fs: FakeFilesystem):
    """Validation should pass when a feature-deprecated model is still in selectable_models."""
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )

    # editorconfig-checker-disable
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Model One
                gitlab_identifier: model_1
                requires_paid_credits: false
                max_context_tokens: 200000
                model_class_provider: anthropic
                cost_indicator: "$"
                description: "Model one description."
                params:
                  model: provider-model-1
            """),
    )

    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents=dedent("""
            configurable_unit_primitives:
              - feature_setting: "test_config"
                unit_primitives:
                  - "ask_commit"
                default_models:
                  - "model_1"
                selectable_models:
                  - "model_1"
                deprecated_models:
                  - identifier: "model_1"
                    deprecation_date: "2026-08-05"
                    removal_version: "19.6"
            """),
    )
    # editorconfig-checker-enable

    selection_config.validate()  # must not raise


def _env_model_payload(
    gitlab_identifier: str = "env-fake-model-vertex",
    feature_setting: str = "test_config",
    selectable: bool = True,
    beta: bool = False,
    as_default: bool = False,
) -> str:
    attachment: dict = {}
    if selectable:
        attachment["selectable_models"] = [gitlab_identifier]
    if beta:
        attachment["beta_models"] = [gitlab_identifier]
    if as_default:
        attachment["default_models"] = [gitlab_identifier]
    payload = {
        "models": [
            {
                "name": "Fake Env Model",
                "gitlab_identifier": gitlab_identifier,
                "model_class_provider": "litellm",
                "max_context_tokens": 100000,
                "cost_indicator": "$$",
                "description": "Fake env-injected model.",
                "params": {
                    "model": "fake-provider/fake-model-001",
                    "custom_llm_provider": "fake_provider",
                },
            }
        ],
        "feature_attachments": {feature_setting: attachment},
    }
    return json.dumps(payload)


@pytest.mark.usefixtures("mock_fs")
class TestEnvModelReleases:
    def setup_method(self):
        ModelSelectionConfig._instance = None

    def teardown_method(self):
        ModelSelectionConfig._instance = None
        current_feature_flag_context.set(set())

    def _make_config(self, payload: str) -> ModelSelectionConfig:
        return ModelSelectionConfig(
            default_models_override={},
            model_releases=payload,
        )

    def test_env_model_resolvable_when_flag_enabled(self):
        config = self._make_config(_env_model_payload())
        current_feature_flag_context.set({"ai_model_release"})
        result = config.get_model("env-fake-model-vertex")
        assert result.gitlab_identifier == "env-fake-model-vertex"

    def test_env_model_invisible_when_flag_disabled(self):
        config = self._make_config(_env_model_payload())
        with pytest.raises(ValueError):
            config.get_model("env-fake-model-vertex")

    def test_env_model_overrides_yaml_model_when_flag_on(self):
        override_name = "OVERRIDDEN NAME"
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": override_name,
                        "gitlab_identifier": "gitlab-model-1",
                        "model_class_provider": "litellm",
                        "max_context_tokens": 100000,
                        "params": {
                            "model": "fake-provider/fake-model-001",
                            "custom_llm_provider": "fake_provider",
                        },
                    }
                ],
                "feature_attachments": {},
            }
        )
        config = self._make_config(payload)
        current_feature_flag_context.set({"ai_model_release"})
        result = config.get_model("gitlab-model-1")
        assert result.name == override_name

    @pytest.mark.parametrize("identifier", ["gitlab-model-1", "env-fake-model-vertex"])
    def test_env_overrides_win_over_env_release_settings(self, identifier):
        payload = json.loads(_env_model_payload(gitlab_identifier=identifier))
        payload["models"][0]["prompt_params"] = {"vertex_location": "global"}
        config = ModelSelectionConfig(
            default_models_override={},
            model_releases=json.dumps(payload),
            model_params_override={identifier: {"model": "override-model"}},
            prompt_params_override={identifier: {"vertex_location": "us-east5"}},
        )
        current_feature_flag_context.set({"ai_model_release"})

        result = config.get_model(identifier)

        assert result.params.model == "override-model"
        assert result.params.custom_llm_provider == "fake_provider"
        assert result.prompt_params.vertex_location == "us-east5"

    def test_get_resolved_llm_definitions_includes_env_when_flag_on(self):
        config = self._make_config(_env_model_payload())
        current_feature_flag_context.set({"ai_model_release"})
        resolved = config.get_resolved_llm_definitions()
        assert "env-fake-model-vertex" in resolved
        assert "gitlab-model-1" in resolved

    def test_get_resolved_llm_definitions_excludes_env_when_flag_off(self):
        config = self._make_config(_env_model_payload())
        resolved = config.get_resolved_llm_definitions()
        assert "env-fake-model-vertex" not in resolved
        assert set(resolved.keys()) == set(config.get_llm_definitions().keys())

    def test_feature_attachment_adds_selectable_model_when_flag_on(self):
        config = self._make_config(
            _env_model_payload(selectable=True, beta=False, as_default=False)
        )
        current_feature_flag_context.set({"ai_model_release"})
        result_map = config.get_resolved_unit_primitive_config_map()
        assert "env-fake-model-vertex" in result_map["test_config"].selectable_models

    def test_feature_attachment_adds_beta_model_when_flag_on(self):
        config = self._make_config(
            _env_model_payload(selectable=False, beta=True, as_default=False)
        )
        current_feature_flag_context.set({"ai_model_release"})
        result_map = config.get_resolved_unit_primitive_config_map()
        assert "env-fake-model-vertex" in result_map["test_config"].beta_models

    def test_feature_attachment_sets_default_models_when_flag_on(self):
        config = self._make_config(
            _env_model_payload(selectable=False, beta=False, as_default=True)
        )
        original_map = config.get_unit_primitive_config_map()
        original_defaults = list(original_map["test_config"].default_models)

        current_feature_flag_context.set({"ai_model_release"})
        resolved_map = config.get_resolved_unit_primitive_config_map()
        assert resolved_map["test_config"].default_model_identifiers == [
            "env-fake-model-vertex"
        ]

        # Cached map must be unchanged
        assert (
            config.get_unit_primitive_config_map()["test_config"].default_models
            == original_defaults
        )

    def test_feature_attachment_not_applied_when_flag_off(self):
        config = self._make_config(
            _env_model_payload(selectable=True, beta=True, as_default=False)
        )
        base_selectable = list(
            config.get_unit_primitive_config_map()["test_config"].selectable_models
        )
        resolved_map = config.get_resolved_unit_primitive_config_map()
        assert resolved_map["test_config"].selectable_models == base_selectable

    def test_malformed_env_model_skipped_valid_model_loads(self):
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Bad Model",
                        "gitlab_identifier": "bad-model",
                        # missing model_class_provider — will fail validation
                    },
                    {
                        "name": "Good Model",
                        "gitlab_identifier": "good-fake-model",
                        "model_class_provider": "litellm",
                        "max_context_tokens": 100000,
                        "params": {
                            "model": "fake-provider/good-model-001",
                            "custom_llm_provider": "fake_provider",
                        },
                    },
                ],
                "feature_attachments": {},
            }
        )
        config = self._make_config(payload)
        assert "good-fake-model" in config._env_llm_definitions
        assert "bad-model" not in config._env_llm_definitions

    def test_yaml_cache_not_mutated_by_resolved_selectable_and_beta(self):
        config = self._make_config(
            _env_model_payload(selectable=True, beta=True, as_default=False)
        )
        original_map = config.get_unit_primitive_config_map()
        original_obj = original_map["test_config"]
        original_selectable = list(original_obj.selectable_models)
        original_beta = list(original_obj.beta_models)

        current_feature_flag_context.set({"ai_model_release"})
        config.get_resolved_unit_primitive_config_map()

        refreshed_map = config.get_unit_primitive_config_map()
        assert refreshed_map["test_config"] is original_obj
        assert refreshed_map["test_config"].selectable_models == original_selectable
        assert refreshed_map["test_config"].beta_models == original_beta

    def test_instance_reads_model_releases_from_get_config(self):
        payload_str = _env_model_payload()
        mock_cfg = MagicMock()
        mock_cfg.model_selection.default_models = {}
        mock_cfg.model_selection.models_for_tags = {}
        mock_cfg.model_selection.model_params = {}
        mock_cfg.model_selection.prompt_params = {}
        mock_cfg.model_selection.model_releases = SecretStr(payload_str)

        with patch(
            "ai_gateway.model_selection.model_selection_config.get_config",
            return_value=mock_cfg,
        ):
            instance = ModelSelectionConfig.instance()

        assert "env-fake-model-vertex" in instance._env_llm_definitions

    def test_invalid_json_string_produces_empty_env_definitions(self):
        with structlog.testing.capture_logs() as cap_logs:
            config = self._make_config("{not valid json}")

        assert config._env_llm_definitions == {}
        assert config._env_feature_attachments == {}
        assert any(
            "AIGW_MODEL_SELECTION__MODEL_RELEASES failed to parse"
            in str(log.get("event", ""))
            for log in cap_logs
        )

    def test_get_model_for_feature_returns_env_model_when_flag_on(self):
        config = self._make_config(
            _env_model_payload(selectable=True, beta=False, as_default=True)
        )
        current_feature_flag_context.set({"ai_model_release"})
        result = config.get_model_for_feature("test_config")
        assert result.gitlab_identifier == "env-fake-model-vertex"

    def test_credential_value_not_logged_on_model_validation_error(self):
        """Pydantic must not echo the offending input value into the log record."""
        sentinel = "SENTINEL_SHOULD_NOT_APPEAR"
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Bad Model",
                        "gitlab_identifier": "bad-model",
                        "model_class_provider": "litellm",
                        "max_context_tokens": 100000,
                        "params": {
                            "model": "fake/model",
                            "custom_llm_provider": "fake",
                            "api_key": sentinel,  # extra field triggers extra_forbidden
                        },
                    }
                ],
                "feature_attachments": {},
            }
        )
        with structlog.testing.capture_logs() as cap_logs:
            self._make_config(payload)

        full_output = str(cap_logs)
        assert sentinel not in full_output
        assert any(
            "params" in str(record.get("validation_errors", "")) for record in cap_logs
        )

    def test_empty_model_releases_produces_no_env_models_and_no_error(self):
        """Empty string is the documented disable form; must be silent."""
        with structlog.testing.capture_logs() as cap_logs:
            config = self._make_config("")

        assert config._env_llm_definitions == {}
        assert config._env_feature_attachments == {}
        error_logs = [r for r in cap_logs if r.get("log_level") == "error"]
        assert error_logs == []

    def test_dangling_attachment_dropped_and_warning_logged(self):
        """A model that fails validation must not reach selectable_models via its attachment."""
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Invalid Model",
                        "gitlab_identifier": "embargo-model",
                        # missing model_class_provider — fails validation, skipped
                    }
                ],
                "feature_attachments": {
                    "test_config": {
                        "selectable_models": ["embargo-model"],
                    }
                },
            }
        )
        config = self._make_config(payload)
        current_feature_flag_context.set({"ai_model_release"})

        with structlog.testing.capture_logs() as cap_logs:
            resolved = config.get_resolved_unit_primitive_config_map()

        assert "embargo-model" not in resolved["test_config"].selectable_models
        assert any(
            r.get("log_level") == "warning"
            and r.get("gitlab_identifier") == "embargo-model"
            for r in cap_logs
        )

    def test_dangling_attachment_dropped_from_beta_models_and_warning_logged(self):
        """A model that fails validation must not reach beta_models via its attachment."""
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Invalid Model",
                        "gitlab_identifier": "embargo-model",
                        # missing model_class_provider — fails validation, skipped
                    }
                ],
                "feature_attachments": {
                    "test_config": {
                        "beta_models": ["embargo-model"],
                    }
                },
            }
        )
        config = self._make_config(payload)
        current_feature_flag_context.set({"ai_model_release"})

        with structlog.testing.capture_logs() as cap_logs:
            resolved = config.get_resolved_unit_primitive_config_map()

        assert "embargo-model" not in resolved["test_config"].beta_models
        assert any(
            r.get("log_level") == "warning"
            and r.get("gitlab_identifier") == "embargo-model"
            and r.get("list") == "beta_models"
            for r in cap_logs
        )

    def test_dangling_attachment_dropped_from_default_models_and_warning_logged(self):
        """A model that fails validation must not reach default_models via its attachment."""
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Invalid Model",
                        "gitlab_identifier": "embargo-model",
                        # missing model_class_provider — fails validation, skipped
                    }
                ],
                "feature_attachments": {
                    "test_config": {
                        "default_models": ["embargo-model"],
                    }
                },
            }
        )
        config = self._make_config(payload)
        current_feature_flag_context.set({"ai_model_release"})

        with structlog.testing.capture_logs() as cap_logs:
            resolved = config.get_resolved_unit_primitive_config_map()

        assert "embargo-model" not in resolved["test_config"].default_model_identifiers
        assert any(
            r.get("log_level") == "warning"
            and r.get("gitlab_identifier") == "embargo-model"
            and r.get("list") == "default_models"
            for r in cap_logs
        )

    def test_a_release_named_the_reserved_set_aside_value_is_rejected(self):
        current_feature_flag_context.set({"ai_model_release"})

        with structlog.testing.capture_logs() as cap_logs:
            config = self._make_config(
                _env_model_payload(gitlab_identifier="self-hosted")
            )

        assert "self-hosted" not in config.get_resolved_llm_definitions()
        with pytest.raises(ValueError):
            config.get_model("self-hosted")
        assert [
            (r["gitlab_identifier"], r["validation_errors"][0]["loc"])
            for r in cap_logs
            if r.get("log_level") == "error"
        ] == [("self-hosted", "litellm.gitlab_identifier")]

    def test_attachment_for_unknown_feature_setting_is_skipped(self):
        """An attachment naming a feature_setting absent from the base unit-primitive map is ignored."""
        payload = _env_model_payload(feature_setting="nonexistent_feature")
        config = self._make_config(payload)
        current_feature_flag_context.set({"ai_model_release"})

        resolved = config.get_resolved_unit_primitive_config_map()

        assert "nonexistent_feature" not in resolved
        assert resolved["test_config"].selectable_models == ["gitlab-model-1"]

    def test_non_validation_error_during_env_release_load_uses_generic_fallback(self):
        """Non-ValidationError failures fall back to type/msg only — no loc, no raw input."""
        sentinel = "SENTINEL_SHOULD_NOT_APPEAR"
        payload_with_sentinel = json.dumps(
            {
                "models": [{"gitlab_identifier": sentinel}],
                "feature_attachments": {},
            }
        )
        with patch(
            "ai_gateway.model_selection.model_selection_config.ModelReleasesPayload.model_validate_json",
            side_effect=RuntimeError("boom"),
        ):
            with structlog.testing.capture_logs() as cap_logs:
                config = self._make_config(payload_with_sentinel)

        assert config._env_llm_definitions == {}
        assert config._env_feature_attachments == {}

        error_logs = [r for r in cap_logs if r.get("log_level") == "error"]
        assert len(error_logs) == 1
        assert error_logs[0]["errors"] == [{"type": "RuntimeError", "msg": "boom"}]
        assert sentinel not in str(cap_logs)


class TestAllowedModelsForFeature:
    @pytest.mark.usefixtures("mock_fs")
    def test_unions_default_selectable_and_beta_models(self, selection_config):
        assert selection_config.allowed_models_for_feature("test_config") == {
            "gitlab-model-1",
            "gitlab-model-2",
        }

    def test_includes_dev_and_tag_models(self, selection_config):
        config = UnitPrimitiveConfig(
            feature_setting="with_extras",
            unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
            default_models=["default-model"],
            selectable_models=["selectable-model"],
            models_for_tags={"small": ModelTagEntry(models=["tag-model"])},
            dev=DevConfig(selectable_models=["dev-model"]),
        )

        with patch.object(
            selection_config,
            "get_resolved_unit_primitive_config_map",
            return_value={"with_extras": config},
        ):
            allowed = selection_config.allowed_models_for_feature("with_extras")

        assert allowed == {
            "default-model",
            "selectable-model",
            "tag-model",
            "dev-model",
        }

    @pytest.mark.usefixtures("mock_fs")
    def test_rejects_an_unknown_feature(self, selection_config):
        with pytest.raises(ValueError, match="Invalid feature setting: nope"):
            selection_config.allowed_models_for_feature("nope")


# editorconfig-checker-disable
@pytest.fixture(name="match_fs")
def match_fs_fixture(fs: FakeFilesystem):
    model_selection_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "model_selection"
    )
    fs.create_file(
        model_selection_dir / "models.yml",
        contents=dedent("""
            models:
              - name: Sonnet Bedrock
                gitlab_identifier: sonnet_bedrock
                model_class_provider: litellm
                max_context_tokens: 1000000
                params:
                  model: bedrock/global.anthropic.claude-sonnet-4-6
                  custom_llm_provider: bedrock
              - name: Sonnet Vertex
                gitlab_identifier: sonnet_vertex
                model_class_provider: litellm
                max_context_tokens: 1000000
                params:
                  model: claude-sonnet-4-6
                  custom_llm_provider: vertex_ai
              - name: Sonnet Anthropic
                gitlab_identifier: sonnet_anthropic
                model_class_provider: anthropic
                max_context_tokens: 1000000
                params:
                  model: claude-sonnet-4-6
              - name: Gemini Flash
                gitlab_identifier: gemini_flash
                model_class_provider: google_genai
                max_context_tokens: 1000000
                params:
                  model: gemini-3.7-flash
              - name: Gemini Flash Low
                gitlab_identifier: gemini_flash_low
                model_class_provider: google_genai
                max_context_tokens: 1000000
                params:
                  model: gemini-3.7-flash
              - name: Self-Hosted Claude
                gitlab_identifier: claude_3
                model_class_provider: litellm
                max_context_tokens: 200000
                params:
                  temperature: 0.0
            """),
    )
    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents="configurable_unit_primitives: []\n",
    )


# editorconfig-checker-enable


@pytest.mark.usefixtures("match_fs")
class TestFindByIdentifier:
    def teardown_method(self):
        current_feature_flag_context.set(set())

    @pytest.mark.parametrize(
        ("identifier", "expected"),
        [
            ("bedrock/eu.anthropic.claude-sonnet-4-6", "sonnet_bedrock"),
            ("bedrock/converse/us.anthropic.claude-sonnet-4-6", "sonnet_bedrock"),
            ("vertex_ai/claude-sonnet-4-6@default", "sonnet_vertex"),
            ("vertex_ai/gemini-3.7-flash", "gemini_flash"),  # first entry wins
            ("bedrock/eu.anthropic.claude-opus-4-6", None),
            ("anthropic/claude-sonnet-4-6", "sonnet_anthropic"),
            ("azure/claude-sonnet-4-6", None),  # no normalizer
            ("custom_openai/claude-sonnet-4-6", None),
            ("claude-sonnet-4-6", None),
        ],
    )
    def test_find_by_identifier(self, identifier, expected):
        config = ModelSelectionConfig(default_models_override={})

        result = config.find_by_identifier(identifier)

        assert (result.gitlab_identifier if result else None) == expected

    def test_refresh_clears_the_index(self, fs: FakeFilesystem):
        config = ModelSelectionConfig(default_models_override={})
        assert config.find_by_identifier("vertex_ai/claude-sonnet-4-6") is not None

        models_yml = (
            Path(__file__).parent.parent.parent
            / "ai_gateway"
            / "model_selection"
            / "models.yml"
        )
        fs.remove_object(str(models_yml))
        fs.create_file(models_yml, contents="models: []\n")
        config.refresh()

        assert config.find_by_identifier("vertex_ai/claude-sonnet-4-6") is None

    @pytest.mark.parametrize(
        ("flags", "expected"),
        [
            ({"ai_model_release"}, "env_opus_vertex"),
            (set(), None),
        ],
    )
    def test_env_releases_follow_the_feature_flag(self, flags, expected):
        payload = json.dumps(
            {
                "models": [
                    {
                        "name": "Env Opus Vertex",
                        "gitlab_identifier": "env_opus_vertex",
                        "model_class_provider": "litellm",
                        "max_context_tokens": 1000000,
                        "params": {
                            "model": "claude-opus-9",
                            "custom_llm_provider": "vertex_ai",
                        },
                    }
                ],
                "feature_attachments": {},
            }
        )
        config = ModelSelectionConfig(
            default_models_override={}, model_releases=payload
        )
        current_feature_flag_context.set(flags)

        result = config.find_by_identifier("vertex_ai/claude-opus-9@default")

        assert (result.gitlab_identifier if result else None) == expected


def test_shipped_model_restrictions_load():
    config = ModelSelectionConfig(default_models_override={})

    assert isinstance(config.get_model_restrictions(), list)


@pytest.mark.usefixtures("mock_fs")
def test_model_restrictions_load_from_file_and_reload_on_refresh(selection_config):
    assert not selection_config.get_model_restrictions()
    assert selection_config.restricted_flows_for(["gitlab-embedding-model"]) is None

    MODEL_RESTRICTIONS_CONFIG_PATH.write_text(
        "restricted_models:\n"
        "  - identifier: gitlab-embedding-model\n"
        "    feature_settings: [some_flow]\n"
    )
    selection_config.refresh()

    assert selection_config.get_model_restrictions() == [
        ModelRestriction(
            identifier="gitlab-embedding-model", feature_settings=["some_flow"]
        )
    ]
    assert selection_config.restricted_flows_for(["gitlab-embedding-model"]) == {
        "some_flow"
    }
    selection_config.validate()


class TestEffortLevels:
    def test_rejects_unknown_level(self):
        with pytest.raises(ValidationError):
            ChatAnthropicDefinition(
                name="m",
                gitlab_identifier="m",
                max_context_tokens=1,
                params={},
                effort_levels=["turbo"],
            )

    @pytest.mark.parametrize(
        "levels", [["high", "low"], ["low", "low"]], ids=["unordered", "duplicate"]
    )
    def test_rejects_unordered_or_duplicate_levels(self, levels):
        with pytest.raises(ValidationError, match="unique and ascending"):
            ChatAnthropicDefinition(
                name="m",
                gitlab_identifier="m",
                max_context_tokens=1,
                params={},
                effort_levels=levels,
            )

    def test_defaults_to_no_levels(self):
        definition = ChatAnthropicDefinition(
            name="m", gitlab_identifier="m", max_context_tokens=1, params={}
        )
        assert definition.effort_levels == []

    @pytest.mark.parametrize(
        ("model", "provider", "levels", "rejected"),
        [
            # Bedrock caps Claude effort at xhigh.
            (
                "bedrock/global.anthropic.claude-fable-5",
                "bedrock",
                ["high", "xhigh", "max"],
                {"max"},
            ),
            # Flagged false for GPT-5.
            ("gpt-5", None, ["minimal", "high", "xhigh"], {"xhigh"}),
            # Listed explicitly for Kimi K3.
            (
                "accounts/fireworks/models/kimi-k3",
                "fireworks_ai",
                ["low", "medium", "high"],
                {"medium"},
            ),
            # Unset flags count for nothing.
            ("gemini-3.1-pro-preview", None, ["low", "medium", "high"], set()),
        ],
        ids=["bedrock_ceiling", "flag_false", "listed_levels", "no_data"],
    )
    def test_litellm_model_map_rejects_levels(self, model, provider, levels, rejected):
        params = MagicMock(model=model, custom_llm_provider=provider)
        definition = MagicMock(params=params, effort_levels=levels)

        assert _levels_litellm_rejects(definition) == rejected


# Levels each provider path accepts at the versions pinned in poetry.lock. The
# Anthropic set is shared by the direct client and litellm's Vertex and Bedrock
# paths; litellm folds `minimal` into `low`, so it is not offered on Claude.
# litellm passes a Fireworks `reasoning_effort` through unchanged and Fireworks
# models differ in the levels they take, so the per-model check narrows that path.
_EFFORT_LEVELS_BY_PATH = {
    "anthropic": {"low", "medium", "high", "xhigh", "max"},
    "openai": {"none", "minimal", "low", "medium", "high", "xhigh", "max"},
    "google_genai": {"minimal", "low", "medium", "high"},
    "fireworks_ai": set(EFFORT_LEVELS),
}
_LITELLM_PATHS = {
    "vertex_ai": "anthropic",
    "bedrock": "anthropic",
    "bedrock_mantle": "openai",
    "fireworks_ai": "fireworks_ai",
}
# Selectable models on a reasoning path that deliberately list no levels.
_EFFORT_LEVELS_EXEMPT = {
    # The API rejects `output_config.effort` on these; litellm would turn a level
    # into budgeted thinking, which conflicts with their temperature of 0.0.
    "claude_sonnet_4_5_20250929_bedrock",
    "claude_haiku_4_5_20251001",
    "claude_haiku_4_5_20251001_vertex",
    "claude_haiku_4_5_20251001_bedrock",
    # Pre-4.6 on litellm: a level becomes budgeted `thinking`, not `output_config.effort`.
    "claude_opus_4_5_20251101_vertex",
    # Each variant pins one `thinking_level`; a user level would make the variants redundant.
    "gemini_3_7_flash_vertex",
    "gemini_3_7_flash_medium_vertex",
    "gemini_3_7_flash_low_vertex",
}


def _effort_path(definition) -> str | None:
    provider = str(definition.model_class_provider)
    if provider in _EFFORT_LEVELS_BY_PATH:
        return provider
    if provider == "litellm":
        return _LITELLM_PATHS.get(definition.params.custom_llm_provider or "")
    return None


# Per-level flags in litellm's model map. litellm leaves them unset on many models,
# so only an explicit False counts against a declared level.
_LITELLM_LEVEL_FLAGS = {
    "none": "supports_none_reasoning_effort",
    "minimal": "supports_minimal_reasoning_effort",
    "xhigh": "supports_xhigh_reasoning_effort",
    "max": "supports_max_reasoning_effort",
}


@functools.cache
def _bundled_litellm_model_map() -> dict:
    # The map bundled with the pinned litellm, not `litellm.model_cost`: litellm downloads
    # the live map from GitHub at import, which would make this check follow upstream main.
    bundled = importlib.resources.files("litellm").joinpath(
        "model_prices_and_context_window_backup.json"
    )
    return json.loads(bundled.read_text())


def _litellm_entry(definition) -> dict:
    """The bundled litellm map entry for a definition's model, or {} when there is none."""
    model = definition.params.model or ""
    provider = getattr(definition.params, "custom_llm_provider", None)
    candidates = [model]
    if provider:
        # Bedrock keeps its effort ceiling on the unprefixed key.
        candidates = [model.removeprefix(f"{provider}/"), model, f"{provider}/{model}"]
    model_map = _bundled_litellm_model_map()
    return next((model_map[key] for key in candidates if key in model_map), {})


def _levels_litellm_rejects(definition) -> set[str]:
    """Declared levels that litellm's bundled model map says the model does not take."""
    entry = _litellm_entry(definition)
    declared = set(definition.effort_levels)
    listed = entry.get("reasoning_effort_levels")
    if listed is not None:
        return declared - set(listed)
    rejected = {
        level
        for level, flag in _LITELLM_LEVEL_FLAGS.items()
        if entry.get(flag) is False
    }
    ceiling = entry.get("bedrock_output_config_effort_ceiling")
    if ceiling in EFFORT_LEVELS:
        rejected |= set(EFFORT_LEVELS[EFFORT_LEVELS.index(ceiling) + 1 :])
    return declared & rejected


def _needs_effort_levels(definition) -> bool:
    """Whether a selectable model on this path has to declare levels or be exempted."""
    path = _effort_path(definition)
    if path == "fireworks_ai":
        # Fireworks levels vary by model: only ones litellm lists levels for need them.
        return "reasoning_effort_levels" in _litellm_entry(definition)
    return path is not None


def test_effort_levels_match_the_provider_path(selection_config):
    """Declared levels must be ones the model's provider path accepts; other paths declare none."""
    errors = []
    for identifier, definition in selection_config.get_llm_definitions().items():
        if not definition.effort_levels:
            continue
        path = _effort_path(definition)
        if path is None:
            errors.append(f"{identifier}: no reasoning parameter on this path")
            continue
        unsupported = set(definition.effort_levels) - _EFFORT_LEVELS_BY_PATH[path]
        if unsupported:
            errors.append(f"{identifier}: {sorted(unsupported)} not accepted by {path}")
    assert not errors, "\n".join(errors)


# Models whose entry in the bundled litellm map is wrong about effort. Drop an entry
# once the pinned litellm ships the fix.
_LITELLM_MAP_OUTDATED = {
    # The bundled map marks xhigh as unsupported; litellm main has
    # `supports_xhigh_reasoning_effort: true` (checked 2026-11-05).
    "gpt_5_3_codex",
}


def test_effort_levels_agree_with_litellm_model_map(selection_config):
    """No model declares a level that litellm's model map marks as unsupported for it."""
    errors = [
        f"{identifier}: litellm marks {sorted(rejected)} as unsupported"
        for identifier, definition in selection_config.get_llm_definitions().items()
        if definition.effort_levels
        and identifier not in _LITELLM_MAP_OUTDATED
        and (rejected := _levels_litellm_rejects(definition))
    ]
    assert not errors, "\n".join(errors)


def test_selectable_models_on_a_reasoning_path_declare_effort_levels(
    selection_config,
):
    """A new entry on a path with a reasoning parameter must list levels or be exempted here."""
    llm_definitions = selection_config.get_llm_definitions()
    missing = sorted(
        {
            model_id
            for upc in selection_config.get_unit_primitive_config()
            if upc.feature_setting == "duo_agent_platform"
            for model_id in upc.selectable_models
            if model_id in llm_definitions
            and model_id not in _EFFORT_LEVELS_EXEMPT
            and _needs_effort_levels(llm_definitions[model_id])
            and not llm_definitions[model_id].effort_levels
        }
    )
    assert not missing, (
        "Selectable duo_agent_platform models without effort_levels: "
        f"{missing}. Declare the levels the provider accepts, or add the "
        "entry to _EFFORT_LEVELS_EXEMPT with a reason."
    )


def _catalog(version: str, model_id: str) -> CatalogDocuments:
    """A minimal catalog whose only feature defaults to ``model_id``, the only model it defines."""
    return CatalogDocuments(
        models={
            "models": [
                {
                    "name": model_id,
                    "gitlab_identifier": model_id,
                    "requires_paid_credits": False,
                    "model_class_provider": "litellm",
                    "max_context_tokens": 1000,
                    "params": {"model": model_id, "custom_llm_provider": "openai"},
                }
            ]
        },
        unit_primitives={
            "configurable_unit_primitives": [
                {
                    "feature_setting": "chat",
                    "unit_primitives": ["duo_chat"],
                    "default_models": [model_id],
                }
            ]
        },
        model_restrictions={"restricted_models": []},
        version=version,
    )


class _StubCatalogProvider(CatalogProvider):
    """Serves the catalogs it is given, the last one again once the list runs out."""

    def __init__(self, *catalogs: CatalogDocuments | Exception) -> None:
        self._catalogs = list(catalogs)
        self.loads = 0

    @property
    def storage(self) -> str:
        return "stub"

    def load(self) -> CatalogDocuments:
        self.loads += 1
        catalog = (
            self._catalogs.pop(0) if len(self._catalogs) > 1 else self._catalogs[0]
        )
        if isinstance(catalog, Exception):
            raise catalog
        return catalog


class TestCatalogSnapshot:
    def test_loads_the_catalog_from_its_provider_on_first_use(self):
        provider = _StubCatalogProvider(_catalog("v1", "model_a"))
        config = ModelSelectionConfig(
            default_models_override={}, catalog_provider=provider
        )

        assert provider.loads == 0
        assert config.get_model_for_feature("chat").gitlab_identifier == "model_a"
        assert config.catalog_version == "v1"
        assert config.catalog_storage == "stub"
        config.get_llm_definitions()
        assert provider.loads == 1

    def test_refresh_swaps_in_the_new_catalog(self):
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_StubCatalogProvider(
                _catalog("v1", "model_a"), _catalog("v2", "model_b")
            ),
        )
        old_definitions = config.get_llm_definitions()

        config.refresh()

        assert config.catalog_version == "v2"
        assert config.get_model_for_feature("chat").gitlab_identifier == "model_b"
        # What a reader already holds is never changed in place.
        assert set(old_definitions) == {"model_a"}

    @pytest.mark.parametrize(
        "failure",
        [
            CatalogLoadError("unreachable"),
            CatalogDocuments(
                models={"models": [{"gitlab_identifier": "broken"}]},
                unit_primitives={"configurable_unit_primitives": []},
                version="v2",
            ),
        ],
    )
    def test_refresh_keeps_the_current_catalog_when_loading_fails(self, failure):
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_StubCatalogProvider(_catalog("v1", "model_a"), failure),
        )
        config.get_llm_definitions()

        with pytest.raises((CatalogLoadError, ValidationError)):
            config.refresh()

        assert config.catalog_version == "v1"
        assert config.get_model_for_feature("chat").gitlab_identifier == "model_a"

    def test_refresh_with_validate_rejects_an_inconsistent_catalog(self):
        inconsistent = _catalog("v2", "model_b")
        inconsistent.unit_primitives["configurable_unit_primitives"][0][
            "default_models"
        ] = ["missing_model"]
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_StubCatalogProvider(
                _catalog("v1", "model_a"), inconsistent
            ),
        )
        config.get_llm_definitions()

        with pytest.raises(ValueError, match="missing_model"):
            config.refresh(validate=True)

        assert config.catalog_version == "v1"

    def test_refresh_with_validate_rejects_a_served_model_without_origin_data(self):
        """Origin data ships with the gateway in model_provenance.yml, not with a served catalog.

        A served model whose base model the shipped file doesn't describe fails validation, so its catalog isn't swapped
        in.
        """
        served = _catalog("v2", "model_b")
        served.models["models"][0].update(provider="Acme", base_model="model_b_base")
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_StubCatalogProvider(_catalog("v1", "model_a"), served),
        )
        config.get_llm_definitions()

        with pytest.raises(
            ValueError,
            match="base_model 'model_b_base' has no entry in model_provenance.yml",
        ):
            config.refresh(validate=True)

        assert config.catalog_version == "v1"

    def test_overrides_apply_to_every_loaded_catalog(self):
        config = ModelSelectionConfig(
            default_models_override={"chat": ["model_b"]},
            model_params_override={"model_b": {"temperature": 0.5}},
            models_for_tags_override={"chat": {"fast": "model_b"}},
            catalog_provider=_StubCatalogProvider(
                _catalog("v1", "model_a"), _catalog("v2", "model_b")
            ),
        )
        chat = config.get_unit_primitive_config_map()["chat"]
        assert chat.default_model_identifiers == ["model_b"]
        assert chat.models_for_tags["fast"].models == ["model_b"]

        config.refresh()

        chat = config.get_unit_primitive_config_map()["chat"]
        assert chat.models_for_tags["fast"].models == ["model_b"]
        assert config.get_model_for_feature("chat").params.temperature == 0.5

    def test_readers_never_see_a_mix_of_two_catalogs(self):
        """Each catalog's feature defaults to a model only that catalog defines.

        A read that took the feature list from one catalog and the model from the other would fail with "Invalid model
        identifier".
        """
        catalogs = [_catalog("v1", "model_a"), _catalog("v2", "model_b")]
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_StubCatalogProvider(*catalogs * 50),
        )
        errors: list[Exception] = []
        stop = threading.Event()

        def read() -> None:
            while not stop.is_set():
                try:
                    config.get_model_for_feature("chat")
                    config.find_by_identifier("openai/model_a")
                    config.restricted_flows_for(["model_a"], ["model_b"])
                except Exception as exc:  # pylint: disable=broad-except
                    errors.append(exc)
                    return

        readers = [threading.Thread(target=read) for _ in range(4)]
        for reader in readers:
            reader.start()
        for _ in range(99):
            config.refresh()
        stop.set()
        for reader in readers:
            reader.join()

        assert not errors


def _provenance_model(identifier, base_model=None, provider="Anthropic", family=None):
    lines = [
        f"  - name: {identifier}",
        f"    gitlab_identifier: {identifier}",
        "    max_context_tokens: 1000",
        "    model_class_provider: litellm",
        "    params:",
        f"      model: {identifier}",
    ]
    if provider:
        lines.append(f"    provider: {provider}")
    if base_model:
        lines.append(f"    base_model: {base_model}")
    if family:
        lines.append("    family:")
        lines.extend(f"      - {tag}" for tag in family)
    return "\n".join(lines)


def _provenance_provenance(*base_models):
    return "".join(
        dedent(f"""
            {base_model}:
                developer: "Acme"
                developer_country: US
                family: "Acme"
            """)
        for base_model in base_models
    )


class TestModelProvenance:
    @pytest.fixture(name="write_catalog")
    def write_catalog_fixture(self, tmp_path, monkeypatch):
        def write(models: list[str], provenance: str | None = ""):
            models_path = tmp_path / "models.yml"
            models_path.write_text("models:\n" + "\n".join(models) + "\n")
            unit_primitives_path = tmp_path / "unit_primitives.yml"
            unit_primitives_path.write_text("configurable_unit_primitives: []\n")
            restrictions_path = tmp_path / "model_restrictions.yml"
            restrictions_path.write_text("restricted_models: []\n")
            provenance_path = tmp_path / "model_provenance.yml"
            if provenance is not None:
                provenance_path.write_text(provenance)

            monkeypatch.setattr(module, "MODELS_CONFIG_PATH", models_path)
            monkeypatch.setattr(
                module, "UNIT_PRIMITIVE_CONFIG_PATH", unit_primitives_path
            )
            monkeypatch.setattr(
                module, "MODEL_RESTRICTIONS_CONFIG_PATH", restrictions_path
            )
            monkeypatch.setattr(module, "MODEL_PROVENANCE_CONFIG_PATH", provenance_path)
            return ModelSelectionConfig(default_models_override={})

        return write

    def test_shipped_catalog_passes_validation(self):
        ModelSelectionConfig(default_models_override={}).validate()

    def test_every_hosted_model_in_shipped_catalog_has_a_readable_origin(self):
        config = ModelSelectionConfig(default_models_override={})

        hosted = [d for d in config.get_llm_definitions().values() if d.provider]

        assert hosted
        for definition in hosted:
            assert config.provenance_for(definition.base_model) is not None, (
                definition.gitlab_identifier
            )

    def test_a_quoted_country_code_stays_a_string(self, write_catalog):
        config = write_catalog(
            [],
            'm:\n  developer: "Norsk Lab"\n  developer_country: "NO"\n  family: "Norsk"\n',
        )

        assert config.get_model_provenance()["m"].developer_country == "NO"

    def test_shipped_country_codes_are_quoted(self):
        lines = [
            line
            for line in module.MODEL_PROVENANCE_CONFIG_PATH.read_text().splitlines()
            if line.startswith("  developer_country:")
        ]

        assert lines
        assert all(
            re.fullmatch(r'  developer_country: "[A-Z]{2}"', line) for line in lines
        )

    def test_valid_catalog_passes(self, write_catalog):
        config = write_catalog(
            [
                _provenance_model("m_a", base_model="m", family=["claude"]),
                _provenance_model(
                    "m_b", base_model="m", provider="Bedrock", family=["claude"]
                ),
                _provenance_model("self_hosted", provider=None),
            ],
            _provenance_provenance("m"),
        )

        config.validate()

    def test_hosted_model_without_base_model_fails(self, write_catalog):
        config = write_catalog([_provenance_model("m_a")], _provenance_provenance())

        with pytest.raises(ValueError, match="'m_a' has a provider but no base_model"):
            config.validate()

    def test_base_model_without_provenance_entry_fails(self, write_catalog):
        config = write_catalog(
            [_provenance_model("m_a", base_model="m")], _provenance_provenance("other")
        )

        with pytest.raises(ValueError, match="base_model 'm' has no entry"):
            config.validate()

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param(
                'm:\n  developer: "Acme"\n  family: "Acme"\n', id="missing-field"
            ),
            pytest.param(
                'm:\n  developer: "Acme"\n  developer_country: NO\n  family: "Acme"\n',
                id="unquoted-no",
            ),
        ],
    )
    def test_an_invalid_entry_names_its_base_model(self, write_catalog, entry):
        config = write_catalog([_provenance_model("m_a", base_model="m")], entry)

        with pytest.raises(ValueError, match="model_provenance.yml: the entry for 'm'"):
            config.validate()

    def test_provenance_entry_without_base_model_fails(self, write_catalog):
        config = write_catalog(
            [_provenance_model("m_a", base_model="m")],
            _provenance_provenance("m", "stale"),
        )

        with pytest.raises(ValueError, match="entry 'stale' matches no base_model"):
            config.validate()

    def test_missing_provenance_file_fails_validation_of_hosted_models(
        self, write_catalog
    ):
        config = write_catalog(
            [_provenance_model("m_a", base_model="m")], provenance=None
        )

        with pytest.raises(ValueError, match="base_model 'm' has no entry"):
            config.validate()

    def test_variants_that_disagree_on_family_fail(self, write_catalog):
        config = write_catalog(
            [
                _provenance_model("m_a", base_model="m", family=["claude"]),
                _provenance_model("m_b", base_model="m", provider="Bedrock"),
            ],
            _provenance_provenance("m"),
        )

        with pytest.raises(ValueError, match="Variants of base_model 'm' disagree"):
            config.validate()

    def test_family_drift_names_the_identifiers_that_disagree(self, write_catalog):
        config = write_catalog(
            [
                _provenance_model(
                    "claude_opus_4_6", base_model="claude_opus_4_6", family=["claude"]
                ),
                _provenance_model(
                    "claude_opus_4_6_other", base_model="claude_opus_4_6"
                ),
            ],
            _provenance_provenance("claude_opus_4_6"),
        )

        with pytest.raises(ValueError, match=r"claude_opus_4_6_other: \[\]"):
            config.validate()

    @pytest.mark.parametrize("exempt", sorted(module._FAMILY_CHECK_EXEMPT_IDENTIFIERS))
    def test_exempt_identifier_may_drift_on_family(self, write_catalog, exempt):
        config = write_catalog(
            [
                _provenance_model("sibling", base_model="m", family=["claude"]),
                _provenance_model(exempt, base_model="m", provider="Bedrock"),
            ],
            _provenance_provenance("m"),
        )

        config.validate()

    @pytest.mark.parametrize("exempt", sorted(module._FAMILY_CHECK_EXEMPT_IDENTIFIERS))
    def test_exempt_identifier_still_drifts_in_the_shipped_catalog(self, exempt):
        models = yaml.safe_load(module.MODELS_CONFIG_PATH.read_text())["models"]
        by_id = {m["gitlab_identifier"]: m for m in models}
        entry = by_id[exempt]
        base = entry.get("base_model") or exempt

        def tags(model):
            return (
                frozenset(model.get("family") or ())
                - module._PROVIDER_FORMAT_FAMILY_TAGS
            )

        siblings = [
            m
            for m in models
            if (m.get("base_model") or m["gitlab_identifier"]) == base
            and m["gitlab_identifier"] != exempt
        ]

        assert any(tags(m) != tags(entry) for m in siblings), (
            f"{exempt}'s family now matches its siblings in models.yml: "
            "remove it from _FAMILY_CHECK_EXEMPT_IDENTIFIERS"
        )

    @pytest.mark.parametrize("exempt", sorted(module._FAMILY_CHECK_EXEMPT_IDENTIFIERS))
    def test_exemption_does_not_hide_drift_between_other_variants(
        self, write_catalog, exempt
    ):
        config = write_catalog(
            [
                _provenance_model("sibling_a", base_model="m", family=["claude"]),
                _provenance_model(
                    "sibling_b", base_model="m", provider="Vertex", family=["gpt_5"]
                ),
                _provenance_model(exempt, base_model="m", provider="Bedrock"),
            ],
            _provenance_provenance("m"),
        )

        with pytest.raises(ValueError, match="Variants of base_model 'm' disagree"):
            config.validate()

    def test_variants_may_differ_on_completion_format(self, write_catalog):
        config = write_catalog(
            [
                _provenance_model(
                    "m_a", base_model="m", family=["completion_text", "codestral"]
                ),
                _provenance_model(
                    "m_b",
                    base_model="m",
                    provider="Fireworks",
                    family=["completion_fim", "codestral"],
                ),
            ],
            _provenance_provenance("m"),
        )

        config.validate()

    def test_model_without_provider_needs_no_origin(self, write_catalog):
        config = write_catalog(
            [_provenance_model("self_hosted", provider=None)], _provenance_provenance()
        )

        config.validate()
        assert config.provenance_for(None) is None

    def test_provenance_for_known_base_model(self, write_catalog):
        config = write_catalog(
            [_provenance_model("m_a", base_model="m")], _provenance_provenance("m")
        )

        assert config.provenance_for("m") == ModelProvenance(
            developer="Acme", developer_country="US", family="Acme"
        )

    @pytest.mark.parametrize("base_model", ["unknown", "", None])
    def test_provenance_for_unreadable_origin_is_none(self, write_catalog, base_model):
        config = write_catalog(
            [_provenance_model("m_a", base_model="m")], _provenance_provenance("m")
        )

        assert config.provenance_for(base_model) is None

    @pytest.mark.parametrize(
        "country", ["us", "USA", "U", "", "United States", False, None]
    )
    def test_developer_country_must_be_an_upper_case_alpha_2_code(self, country):
        with pytest.raises(ValidationError):
            ModelProvenance(developer="Acme", developer_country=country, family="Acme")

    def test_unknown_provenance_field_is_rejected(self):
        with pytest.raises(ValidationError):
            ModelProvenance(
                developer="Acme", developer_country="US", family="Acme", website="x"
            )

    @pytest.mark.parametrize(
        "fields",
        [
            pytest.param({"developer_country": "US"}, id="no-developer"),
            pytest.param(
                {"developer": "", "developer_country": "US"}, id="empty-developer"
            ),
            pytest.param({"developer": "Acme"}, id="no-developer-country"),
        ],
    )
    def test_an_entry_needs_a_developer_and_a_developer_country(self, fields):
        with pytest.raises(ValidationError):
            ModelProvenance(family="Acme", **fields)


class _NamedStubCatalogProvider(_StubCatalogProvider):
    def __init__(self, storage: str, *catalogs: CatalogDocuments | Exception) -> None:
        super().__init__(*catalogs)
        self._storage = storage

    @property
    def storage(self) -> str:
        return self._storage


def _version_metric(storage: str, version: str) -> float | None:
    return REGISTRY.get_sample_value(
        "model_catalog_version_info", {"storage": storage, "version": version}
    )


@pytest.fixture(name="no_shipped_provenance")
def no_shipped_provenance_fixture(tmp_path, monkeypatch):
    """Validate a stub catalog without the provenance of the models shipped in the image."""
    provenance_path = tmp_path / "model_provenance.yml"
    provenance_path.write_text("{}\n")
    monkeypatch.setattr(module, "MODEL_PROVENANCE_CONFIG_PATH", provenance_path)


@pytest.mark.usefixtures("no_shipped_provenance")
class TestFeatureFlagRollout:
    @pytest.fixture(name="config")
    def config_fixture(self) -> ModelSelectionConfig:
        return ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_NamedStubCatalogProvider(
                "env", _catalog("v1", "model_new")
            ),
            rollout_fallback_provider=_NamedStubCatalogProvider(
                "file", _catalog("shipped", "model_old")
            ),
        )

    def test_requests_with_the_flag_get_the_configured_catalog(self, config):
        current_feature_flag_context.set({"ai_model_catalog"})

        assert config.catalog_version == "v1"
        assert config.get_model_for_feature("chat").gitlab_identifier == "model_new"

    def test_other_requests_get_the_shipped_catalog(self, config):
        current_feature_flag_context.set(set())

        assert config.catalog_version == "shipped"
        assert config.get_model_for_feature("chat").gitlab_identifier == "model_old"
        with pytest.raises(ValueError, match="Invalid model identifier"):
            config.get_model("model_new")

    def test_load_at_startup_loads_and_checks_both_catalogs(self, config):
        current_feature_flag_context.set(set())

        config.load_at_startup()

        assert config._snapshot is not None
        assert config._snapshot.version == "v1"
        assert config._rollout_fallback_snapshot is not None
        assert config._rollout_fallback_snapshot.version == "shipped"
        assert _version_metric("env", "v1") == 1
        assert _version_metric("file", "shipped") == 1


def _with_shared_model(
    documents: CatalogDocuments,
    restricted_to: list[str] | None = None,
    requires_paid_credits: bool = False,
) -> CatalogDocuments:
    """Add model ``shared`` to a ``_catalog`` result, restricted to ``restricted_to`` when given."""
    shared = {
        **documents.models["models"][0],
        "name": "shared",
        "gitlab_identifier": "shared",
        "requires_paid_credits": requires_paid_credits,
        "params": {"model": "shared", "custom_llm_provider": "openai"},
        "proxy_provider": "openai",
    }
    restricted = (
        [{"identifier": "shared", "feature_settings": restricted_to}]
        if restricted_to is not None
        else []
    )
    return CatalogDocuments(
        models={"models": [*documents.models["models"], shared]},
        unit_primitives=documents.unit_primitives,
        model_restrictions={"restricted_models": restricted},
        version=documents.version,
    )


class TestAccessChecksDuringARollout:
    """The flag comes from a request header, so access checks apply the stricter of both catalogs."""

    @staticmethod
    def _config(
        configured: CatalogDocuments, shipped: CatalogDocuments
    ) -> ModelSelectionConfig:
        return ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_NamedStubCatalogProvider("env", configured),
            rollout_fallback_provider=_NamedStubCatalogProvider("file", shipped),
        )

    @pytest.fixture(
        name="flag", params=[{"ai_model_catalog"}, set()], ids=["flag", "no-flag"]
    )
    def flag_fixture(self, request):
        current_feature_flag_context.set(request.param)

    @pytest.mark.parametrize(
        ("configured_flows", "shipped_flows", "expected"),
        [
            (["flow_a"], None, frozenset({"flow_a"})),
            (None, ["flow_b"], frozenset({"flow_b"})),
            (["flow_a", "flow_b"], ["flow_b", "flow_c"], frozenset({"flow_b"})),
            (None, None, None),
        ],
        ids=["configured-only", "shipped-only", "both", "neither"],
    )
    @pytest.mark.usefixtures("flag")
    def test_a_model_either_catalog_restricts_is_restricted(
        self, configured_flows, shipped_flows, expected
    ):
        config = self._config(
            _with_shared_model(_catalog("v1", "model_new"), configured_flows),
            _with_shared_model(_catalog("shipped", "model_old"), shipped_flows),
        )

        assert config.restricted_flows_for(["shared"]) == expected
        assert config.all_restricted_flows() == frozenset(
            [*(configured_flows or []), *(shipped_flows or [])]
        )

    @pytest.mark.parametrize(
        ("configured_flows", "shipped_flows", "expected"),
        [
            (["flow_a"], None, []),
            (None, ["flow_a"], []),
            (None, None, ["shared"]),
        ],
        ids=["configured-only", "shipped-only", "neither"],
    )
    @pytest.mark.usefixtures("flag")
    def test_the_proxy_leaves_out_a_model_either_catalog_restricts(
        self, configured_flows, shipped_flows, expected
    ):
        config = self._config(
            _with_shared_model(_catalog("v1", "model_new"), configured_flows),
            _with_shared_model(_catalog("shipped", "model_old"), shipped_flows),
        )

        assert config.get_proxy_models_for_provider("openai") == expected

    @pytest.mark.parametrize(
        ("configured_paid", "shipped_paid", "expected"),
        [(True, False, ["shared"]), (False, True, ["shared"]), (False, False, [])],
        ids=["configured-only", "shipped-only", "neither"],
    )
    @pytest.mark.usefixtures("flag")
    def test_a_model_either_catalog_marks_as_paid_is_paid(
        self, configured_paid, shipped_paid, expected
    ):
        config = self._config(
            _with_shared_model(
                _catalog("v1", "model_new"), requires_paid_credits=configured_paid
            ),
            _with_shared_model(
                _catalog("shipped", "model_old"), requires_paid_credits=shipped_paid
            ),
        )

        assert config.paid_credit_models_for(["shared"]) == expected


@pytest.mark.usefixtures("no_shipped_provenance")
class TestLoadAtStartup:
    def test_does_nothing_for_the_shipped_files(self):
        provider = _NamedStubCatalogProvider("file", _catalog("v1", "model_a"))
        config = ModelSelectionConfig(
            default_models_override={}, catalog_provider=provider
        )

        config.load_at_startup()

        assert provider.loads == 0

    def test_loads_a_catalog_from_another_storage(self):
        provider = _NamedStubCatalogProvider("env", _catalog("v9", "model_a"))
        config = ModelSelectionConfig(
            default_models_override={}, catalog_provider=provider
        )

        with structlog.testing.capture_logs() as logs:
            config.load_at_startup()

        assert provider.loads == 1
        assert config.catalog_version == "v9"
        assert _version_metric("env", "v9") == 1
        assert {
            "event": "Model catalog loaded",
            "log_level": "info",
            "catalog_storage": "env",
            "catalog_version": "v9",
        } in logs

    def test_an_inconsistent_catalog_stops_startup(self):
        inconsistent = _catalog("v2", "model_a")
        inconsistent.unit_primitives["configurable_unit_primitives"][0][
            "default_models"
        ] = ["missing_model"]
        config = ModelSelectionConfig(
            default_models_override={},
            catalog_provider=_NamedStubCatalogProvider("env", inconsistent),
        )

        with pytest.raises(ValueError, match="missing_model"):
            config.load_at_startup()

        assert _version_metric("env", "v2") is None

    def test_an_override_that_does_not_fit_the_catalog_stops_startup(self):
        config = ModelSelectionConfig(
            default_models_override={"chat": ["model_from_another_catalog"]},
            catalog_provider=_NamedStubCatalogProvider(
                "env", _catalog("v3", "model_a")
            ),
        )

        with pytest.raises(ValueError, match="model_from_another_catalog"):
            config.load_at_startup()

    def test_load_model_catalog_uses_the_instance(self):
        with patch.object(ModelSelectionConfig, "instance") as instance:
            load_model_catalog()

        instance.return_value.load_at_startup.assert_called_once_with()


def test_a_new_version_marks_the_previous_one_as_no_longer_in_use():
    config = ModelSelectionConfig(
        default_models_override={},
        catalog_provider=_NamedStubCatalogProvider(
            "metric-test", _catalog("v1", "model_a"), _catalog("v2", "model_b")
        ),
    )

    config.refresh()
    config.refresh()

    assert _version_metric("metric-test", "v1") == 0
    assert _version_metric("metric-test", "v2") == 1


@pytest.mark.parametrize(
    ("storage", "rollout", "has_fallback"),
    [("env", True, True), ("env", False, False), ("file", True, False)],
)
def test_instance_reads_the_rollout_setting(storage, rollout, has_fallback):
    ModelSelectionConfig._instance = None
    mock_config = MagicMock()
    mock_config.model_selection.default_models = {}
    mock_config.model_selection.model_params = {}
    mock_config.model_selection.prompt_params = {}
    mock_config.model_selection.model_releases = None
    mock_config.model_selection.catalog = ConfigModelCatalog(
        storage=storage,
        content=SecretStr("models: []") if storage == "env" else None,
        feature_flag_rollout=rollout,
    )

    with patch(
        "ai_gateway.model_selection.model_selection_config.get_config",
        return_value=mock_config,
    ):
        instance = ModelSelectionConfig.instance()

    assert instance.catalog_storage == storage
    assert (instance._rollout_fallback_provider is not None) == has_fallback
