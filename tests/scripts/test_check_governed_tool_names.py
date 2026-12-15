"""Offline tests for the governed tool name snapshot check."""

from unittest.mock import Mock, patch

import pytest
import requests

from scripts.check_governed_tool_names import (
    CATALOG_PATH,
    REGISTRY_PATH,
    ParseError,
    drift_report,
    fetch,
    governed_names,
    main,
    ungoverned_names,
)

_REGISTRY = """
module Ai
  module ToolRules
    module Registry
      PRIVILEGE_GROUP_MAPPING = {
        read_only_gitlab: %w[
          get_issue
          uncataloged_tool
        ].freeze,

        read_write_gitlab: %w[
          create_issue
        ].freeze,

        run_mcp_tools: [].freeze
      }.freeze

      UNGOVERNED_TOOLS = %w[
        create_plan
        start_flow
      ].freeze
    end
  end
end
"""

_CATALOG = """
      ITEMS = [
        {
          id: 1,
          name: "get_issue",
        },
        {
          id: 2,
          name: "create_issue",
        },
        {
          id: 3,
          name: "unmapped_tool",
        }
      ]
"""


def test_governed_names_are_mapped_and_cataloged():
    assert governed_names(_REGISTRY, _CATALOG) == {"get_issue", "create_issue"}


@pytest.mark.parametrize(
    ("registry", "catalog"),
    [
        ("module Ai; end", _CATALOG),
        ("PRIVILEGE_GROUP_MAPPING = {\n  run_mcp_tools: [].freeze\n}.freeze", _CATALOG),
        (_REGISTRY, "ITEMS = []"),
    ],
)
def test_unparseable_sources_are_a_parse_error(registry, catalog):
    with pytest.raises(ParseError):
        governed_names(registry, catalog)


def test_ungoverned_names_are_read_from_the_registry():
    assert ungoverned_names(_REGISTRY) == {"create_plan", "start_flow"}


def test_a_registry_without_ungoverned_tools_is_a_parse_error():
    with pytest.raises(ParseError):
        ungoverned_names(_REGISTRY.replace("UNGOVERNED_TOOLS", "OTHER_TOOLS"))


def test_drift_is_reported_in_both_directions():
    messages = drift_report({"get_issue", "new_tool"}, {"get_issue", "retired_tool"})

    assert any("new_tool" in m and "missing from the snapshot" in m for m in messages)
    assert any("retired_tool" in m and "not governed" in m for m in messages)


def test_no_drift_is_reported_for_equal_sets():
    assert drift_report({"get_issue"}, {"get_issue"}) == []


def _write_checkout(root, registry, catalog):
    for path, text in ((REGISTRY_PATH, registry), (CATALOG_PATH, catalog)):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)


def test_main_exits_1_on_drift(tmp_path):
    _write_checkout(tmp_path, _REGISTRY, _CATALOG)

    assert main(["--from-dir", str(tmp_path)]) == 1


def test_main_exits_0_without_drift(tmp_path):
    _write_checkout(tmp_path, _REGISTRY, _CATALOG)

    with (
        patch(
            "scripts.check_governed_tool_names.RAILS_GOVERNED_TOOL_NAMES", {"get_issue"}
        ),
        patch(
            "scripts.check_governed_tool_names.MCP_SERVER_ONLY_TOOL_NAMES",
            {"create_issue"},
        ),
    ):
        assert main(["--from-dir", str(tmp_path)]) == 0


def test_main_exits_1_when_an_ungoverned_name_is_not_ungoverned_in_gitlab(
    tmp_path, capsys
):
    _write_checkout(tmp_path, _REGISTRY, _CATALOG)

    with (
        patch(
            "scripts.check_governed_tool_names.RAILS_GOVERNED_TOOL_NAMES", {"get_issue"}
        ),
        patch(
            "scripts.check_governed_tool_names.MCP_SERVER_ONLY_TOOL_NAMES",
            {"create_issue"},
        ),
        patch(
            "scripts.check_governed_tool_names.UNGOVERNED_TOOL_NAMES",
            {"start_flow", "sneaky_tool"},
        ),
    ):
        assert main(["--from-dir", str(tmp_path)]) == 1

    assert "sneaky_tool" in capsys.readouterr().out


def test_main_exits_2_when_the_registry_cannot_be_read(tmp_path):
    _write_checkout(tmp_path, "module Ai; end", _CATALOG)

    assert main(["--from-dir", str(tmp_path)]) == 2


def test_main_exits_2_when_the_checkout_is_missing(tmp_path):
    assert main(["--from-dir", str(tmp_path / "missing")]) == 2


def test_main_reads_the_registry_from_gitlab_com_by_default():
    sources = {REGISTRY_PATH: _REGISTRY, CATALOG_PATH: _CATALOG}

    with patch(
        "scripts.check_governed_tool_names.fetch",
        side_effect=lambda path, ref: sources[path],
    ) as fetch:
        assert main([]) == 1

    fetch.assert_any_call(REGISTRY_PATH, "master")


def test_main_exits_2_when_gitlab_com_cannot_be_reached():
    with patch(
        "scripts.check_governed_tool_names.fetch",
        side_effect=requests.ConnectionError("unreachable"),
    ):
        assert main([]) == 2


def test_fetch_reads_the_raw_file():
    response = Mock(text="source")

    with patch(
        "scripts.check_governed_tool_names.requests.get", return_value=response
    ) as get:
        assert fetch(REGISTRY_PATH, "master") == "source"

    get.assert_called_once_with(
        f"https://gitlab.com/gitlab-org/gitlab/-/raw/master/{REGISTRY_PATH}", timeout=30
    )
    response.raise_for_status.assert_called_once_with()
