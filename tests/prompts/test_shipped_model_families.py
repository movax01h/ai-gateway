# pylint: disable=file-naming-for-tests
"""Regression checks for two shipped models that once resolved the `base` prompt instead of their siblings' folder.

Reads the real models.yml and the real prompt definitions. It covers only these two models: other models may
legitimately use family tags that have no `chat/agent` folder, and the `validate()` drift check in ModelSelectionConfig
covers the general case for models that have siblings.
"""

from unittest.mock import Mock

import pytest

from ai_gateway.model_selection import ModelSelectionConfig
from ai_gateway.prompts.registry import LocalPromptRegistry


@pytest.fixture(name="shipped_definitions", scope="module")
def shipped_definitions_fixture():
    return ModelSelectionConfig(default_models_override={}).get_llm_definitions()


@pytest.fixture(name="registry")
def registry_fixture() -> LocalPromptRegistry:
    # _resolve_id only needs the prompt roots; the model machinery is unused.
    return LocalPromptRegistry(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=Mock(),
        custom_models_enabled=False,
    )


@pytest.mark.parametrize(
    ("identifier", "sibling", "expected_dir"),
    [
        ("claude_opus_4_6_bedrock", "claude_opus_4_6_vertex", "claude"),
        ("gemini_3_1_pro_preview_vertex", "gemini_3_5_flash_vertex", "gemini"),
    ],
)
def test_model_resolves_the_same_prompt_folder_as_its_sibling(
    shipped_definitions, registry, identifier, sibling, expected_dir
):
    prompt_id = "chat/agent"

    resolved = registry._resolve_id(prompt_id, shipped_definitions[identifier].family)
    sibling_resolved = registry._resolve_id(
        prompt_id, shipped_definitions[sibling].family
    )

    assert resolved == sibling_resolved
    # Guards against passing vacuously: both must land on the family folder, not `base`.
    assert resolved.name == expected_dir
