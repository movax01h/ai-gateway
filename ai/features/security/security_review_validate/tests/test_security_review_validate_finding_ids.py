"""Guard the finding-ID instructions in the security_review_validate prompt.

The flow requests ``^1.0.0``, so the highest 1.x version loads. This test renders that version, which keeps the
instructions covered when another change adds a newer version.
"""

from unittest.mock import Mock, patch

import pytest

from ai_gateway.config import ConfigModelLimits
from ai_gateway.prompts import feature_roots
from ai_gateway.prompts.base import jinja_env
from ai_gateway.prompts.registry import LocalPromptRegistry

PROMPT_ID = "security_review_validate"
FLOW_CONSTRAINT = "^1.0.0"


@pytest.fixture(name="system_prompt")
def system_prompt_fixture() -> str:
    with patch.dict(feature_roots._FEATURE_PROMPT_ROOTS):  # pylint: disable=protected-access
        feature_roots.discover_feature_prompts()
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories={},
            internal_event_client=Mock(),
            model_limits=ConfigModelLimits(),
        )
        resolved = registry._resolve_version(  # pylint: disable=protected-access
            PROMPT_ID, [], FLOW_CONSTRAINT
        )
        assert resolved is not None
        template = resolved[1].legacy_prompt_template["system"]
        assert isinstance(template, str)
        return jinja_env.from_string(template).render()


def test_summary_table_uses_finding_ids(system_prompt):
    assert "FINDING IDS:" in system_prompt
    assert "| ID | Location | Issue |" in system_prompt
    assert "| CWE | Location | Issue |" not in system_prompt


def test_earlier_review_findings_are_labeled(system_prompt):
    assert "`Earlier review`" in system_prompt
