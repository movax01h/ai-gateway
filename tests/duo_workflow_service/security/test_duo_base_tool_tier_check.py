# pylint: disable=file-naming-for-tests
"""Lives here, not in the tool test directory, whose conftest replaces ``_arun``."""

import json
from typing import Any, ClassVar, Optional
from unittest.mock import AsyncMock, patch

import pytest

from duo_workflow_service.tools.duo_base_tool import DuoBaseTool


class TierCheckedTool(DuoBaseTool):
    name: str = "tier_checked_tool"
    description: str = "Tool with a tier check"
    tier_check_licensed_feature: ClassVar[Optional[str]] = "EPICS"

    async def _execute(self, *args: Any, **kwargs: Any) -> str:
        return json.dumps(kwargs)


@pytest.mark.asyncio
async def test_arun_runs_and_tier_checks_the_args_it_is_given():
    # Flow tool options are applied by the caller (Toolset.resolve_tool_args), not the tool.
    tool = TierCheckedTool(metadata={"gitlab_client": AsyncMock()})
    # pylint: disable-next=attribute-defined-outside-init
    tool._tool_options = {tool.name: {"project_id": "context:project_id"}}

    with patch(
        "duo_workflow_service.tools.duo_base_tool.TierAccessChecker"
    ) as checker_cls:
        checker_cls.return_value.check_tier_access = AsyncMock()
        result = await tool._arun(project_id="6")

    assert result == '{"project_id": "6"}'
    checker_cls.return_value.check_tier_access.assert_awaited_once_with(
        "EPICS", '{"project_id": "6"}', {"project_id": "6"}
    )
