"""Every privilege-granted tool is either governed by admin tool rules or locked to its flows.

A tool that is neither can be named by any custom flow, and no admin rule can deny it.
"""

from typing import ClassVar, Optional, Type

import pytest
from pydantic import BaseModel

from duo_workflow_service.components import tools_registry
from duo_workflow_service.components.governed_tool_names import (
    KNOWN_GAP_TOOL_NAMES,
    MCP_SERVER_ONLY_TOOL_NAMES,
    RAILS_GOVERNED_TOOL_NAMES,
    UNGOVERNED_TOOL_NAMES,
)
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

_FIX_HINT = (
    "Either set `allowed_flows` to the Flow Registry ids that use it, or catalog and map it in "
    "gitlab-org/gitlab (ee/lib/ai/catalog/built_in_tool_definitions.rb and ee/lib/ai/tool_rules/registry.rb) "
    "and add it to duo_workflow_service/components/governed_tool_names.py."
)


def _unclassified_tool_names() -> list[str]:
    exempt = RAILS_GOVERNED_TOOL_NAMES | UNGOVERNED_TOOL_NAMES | KNOWN_GAP_TOOL_NAMES
    return sorted(
        name
        for name, grant in tools_registry._index_tool_grants().items()
        if grant.allowed_flows is None and name not in exempt
    )


def _served_tool_names() -> set[str]:
    names = set(tools_registry._index_tool_grants())
    for tool_cls in [
        *tools_registry._DEFAULT_TOOLS,
        *tools_registry.NO_OP_TOOLS,
        *tools_registry._CAPABILITY_DEPENDENT_TOOLS,
    ]:
        names.add(tools_registry._tool_name(tool_cls))
    return names


def test_every_privilege_tool_is_governed_or_locked():
    unclassified = _unclassified_tool_names()

    assert not unclassified, (
        f"Privilege-granted tools no admin rule can reach: {unclassified}. {_FIX_HINT}"
    )


def test_every_governed_name_is_served():
    unserved = sorted(RAILS_GOVERNED_TOOL_NAMES - _served_tool_names())

    assert not unserved, (
        f"Governed in gitlab-org/gitlab but served by no DWS tool: {unserved}. Retire them there "
        "(rules on them do nothing), then remove them here, or move them to MCP_SERVER_ONLY_TOOL_NAMES "
        "if the GitLab MCP server serves them."
    )


def test_mcp_server_only_names_are_not_dws_tools():
    assert not MCP_SERVER_ONLY_TOOL_NAMES & _served_tool_names()


def test_the_snapshot_sets_do_not_overlap():
    assert not RAILS_GOVERNED_TOOL_NAMES & MCP_SERVER_ONLY_TOOL_NAMES
    assert not RAILS_GOVERNED_TOOL_NAMES & UNGOVERNED_TOOL_NAMES
    assert not MCP_SERVER_ONLY_TOOL_NAMES & UNGOVERNED_TOOL_NAMES
    assert not KNOWN_GAP_TOOL_NAMES & (
        RAILS_GOVERNED_TOOL_NAMES | MCP_SERVER_ONLY_TOOL_NAMES | UNGOVERNED_TOOL_NAMES
    )


class _UnclassifiedInput(BaseModel):
    pass


class _UnclassifiedTool(DuoBaseTool):
    name: str = "unclassified_tool"
    description: str = "A tool neither governed nor locked."
    args_schema: Type[BaseModel] = _UnclassifiedInput

    async def _execute(self) -> str:
        return ""


class _LockedTool(_UnclassifiedTool):
    name: str = "locked_tool"
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"some_flow"})


def test_an_unclassified_tool_fails_the_check(monkeypatch):
    monkeypatch.setitem(
        tools_registry._AGENT_PRIVILEGES, "some_privilege", [_UnclassifiedTool]
    )

    assert "unclassified_tool" in _unclassified_tool_names()


def test_a_locked_tool_passes_the_check(monkeypatch):
    monkeypatch.setitem(
        tools_registry._AGENT_PRIVILEGES, "some_privilege", [_LockedTool]
    )

    assert "locked_tool" not in _unclassified_tool_names()


@pytest.mark.parametrize("name", sorted(UNGOVERNED_TOOL_NAMES))
def test_ungoverned_names_are_privilege_tools(name):
    assert name in tools_registry._index_tool_grants()


@pytest.mark.parametrize("name", sorted(KNOWN_GAP_TOOL_NAMES))
def test_known_gaps_are_unlocked_privilege_tools(name):
    grants = tools_registry._index_tool_grants()

    assert name in grants
    assert grants[name].allowed_flows is None
