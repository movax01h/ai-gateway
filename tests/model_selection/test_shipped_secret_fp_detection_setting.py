# These tests cover a YAML file, so there is no module to name the file after.
# pylint: disable=file-naming-for-tests
"""Guards on the ``secret_vulnerability_fp_detection`` setting shipped in unit_primitives.yml.

The Bedrock- and Vertex-hosted Haiku 4.5 are offered to GitLab team members only, so they can be evaluated against the
Anthropic-hosted default before customers can select them.
"""

import pytest

from ai_gateway.model_selection import ModelSelectionConfig

_FEATURE_SETTING = "secret_vulnerability_fp_detection"
_DEFAULT_MODEL = "claude_haiku_4_5_20251001"
_PROVIDER_HOSTED_MODELS = [
    pytest.param("claude_haiku_4_5_20251001_bedrock", id="bedrock"),
    pytest.param("claude_haiku_4_5_20251001_vertex", id="vertex"),
]


@pytest.fixture(name="setting", scope="module")
def setting_fixture():
    # No overrides, so the assertions are about the shipped file and not a local `.env`.
    selection_config = ModelSelectionConfig(default_models_override={})
    return selection_config.get_unit_primitive_config_map()[_FEATURE_SETTING]


def test_default_model_is_unchanged(setting):
    assert setting.default_model_identifiers == [_DEFAULT_MODEL]


@pytest.mark.parametrize("identifier", _PROVIDER_HOSTED_MODELS)
def test_provider_hosted_haiku_is_offered_to_team_members_only(setting, identifier):
    assert setting.dev is not None
    assert identifier in setting.dev.selectable_models
    assert identifier not in setting.selectable_models


@pytest.mark.parametrize("identifier", _PROVIDER_HOSTED_MODELS)
def test_provider_hosted_haiku_is_in_the_feature_allowlist(setting, identifier):
    assert identifier in setting.allowed_model_identifiers
