# pylint: disable=direct-environment-variable-reference
import io
import json
import os
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from duo_workflow_service.agent_platform.v1.flows.validation import (
    _make_validation_tools_registry,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from scripts import check_gitlab_mcp_tool_names as check
from scripts.check_gitlab_mcp_tool_names import (
    MCP_TOOLS_QUERY,
    TOKEN_VARIABLE,
    ToolListError,
    fetch_mcp_tool_names,
    gitlab_mcp_names,
    is_native,
    main,
    shipped_configs,
)

URL = "https://gitlab.example.com"


@pytest.fixture(name="registry", scope="module")
def registry_fixture() -> ToolsRegistry:
    return _make_validation_tools_registry()


def write_config(path: Path, components: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"components": components}))
    return path


def agent(name: str, *tools: dict) -> dict:
    return {"name": name, "tools": list(tools)}


def gitlab(*names: str) -> dict:
    return {"server": "gitlab", "name": list(names)}


@pytest.mark.parametrize(
    ("name", "native"),
    [
        pytest.param("read_file", True, id="enabled_native_tool"),
        # The registry has it, but has no grant for it, so its reason is "unknown".
        pytest.param("todo_write", True, id="native_tool_without_a_grant"),
        # Limited to one flow, so the registry without a flow id drops it.
        pytest.param("gitlab_support_kb_search", True, id="flow_restricted_tool"),
        pytest.param("save_note", False, id="gitlab_mcp_tool"),
        pytest.param("read_fil", False, id="typo"),
    ],
)
def test_is_native(registry: ToolsRegistry, name: str, native: bool):
    assert is_native(registry, name) is native


def test_gitlab_mcp_names_keeps_gitlab_names_that_are_not_native(
    tmp_path: Path, registry: ToolsRegistry
):
    first = write_config(
        tmp_path / "first.yml",
        [
            agent(
                "agent",
                gitlab("read_file", "save_note"),
                {"server": "orbit", "name": ["list_commands"]},
                {"server": "slack", "name": ["slack_read_thread"]},
            ),
            {"name": "toolset_agent", "toolset": ["save_note"]},
        ],
    )
    second = write_config(
        tmp_path / "second.yml", [agent("other", gitlab("save_note", "save_notes"))]
    )
    empty = tmp_path / "empty.yml"
    empty.write_text("")

    places = gitlab_mcp_names([first, second, empty], registry)

    assert places == {
        "save_note": [
            f"{os.path.relpath(first)} (component agent)",
            f"{os.path.relpath(second)} (component other)",
        ],
        "save_notes": [f"{os.path.relpath(second)} (component other)"],
    }


def test_shipped_configs_cover_v1_and_experimental_configs():
    configs = shipped_configs()

    assert any(
        path.match("duo_workflow_service/agent_platform/v1/flows/configs/*/*.yml")
        for path in configs
    )
    assert any(path.match("ai/features/*/*/config/*.yml") for path in configs)
    assert any(
        path.match("ai/features/chat/slack_assistant/config/experimental/1.0.0.yml")
        for path in configs
    )
    assert any(
        path.match(
            "duo_workflow_service/agent_platform/experimental/flows/configs/*/*.yml"
        )
        for path in configs
    )


def answer(body: dict) -> MagicMock:
    urlopen = MagicMock()
    urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
    return urlopen


def catalog(*names: str) -> dict:
    return {
        "data": {"aiCatalogMcpTools": {"nodes": [{"name": name} for name in names]}}
    }


def test_fetch_mcp_tool_names_reads_the_ai_catalog_list():
    urlopen = answer(catalog("save_note", "get_work_item"))
    with patch.object(check.urllib.request, "urlopen", urlopen):
        names = fetch_mcp_tool_names(f"{URL}/", "secret")

    assert names == {"save_note", "get_work_item"}

    request = urlopen.call_args.args[0]
    assert request.full_url == f"{URL}/api/graphql"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer secret"
    assert json.loads(request.data) == {"query": MCP_TOOLS_QUERY}


@pytest.mark.parametrize(
    ("urlopen", "message"),
    [
        pytest.param(
            MagicMock(
                side_effect=urllib.error.HTTPError(
                    URL,
                    401,
                    "Unauthorized",
                    Message(),
                    io.BytesIO(b'{"message":"401 Unauthorized"}'),
                )
            ),
            'HTTP 401, {"message":"401 Unauthorized"}',
            id="http_error",
        ),
        pytest.param(
            answer(
                {
                    "data": None,
                    "errors": [{"message": "Field 'aiCatalogMcpTools' doesn't exist"}],
                }
            ),
            "Field 'aiCatalogMcpTools' doesn't exist",
            id="graphql_error",
        ),
        pytest.param(
            MagicMock(
                side_effect=urllib.error.URLError("[Errno 61] Connection refused")
            ),
            "Connection refused",
            id="network_error",
        ),
        pytest.param(
            MagicMock(
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=io.BytesIO(b"<html>"))
                )
            ),
            "Expecting value",
            id="not_json",
        ),
        pytest.param(
            answer({"data": None}),
            'unexpected response: {"data": null}',
            id="null_data",
        ),
        pytest.param(
            answer({"message": "Bad gateway"}),
            'unexpected response: {"message": "Bad gateway"}',
            id="no_data",
        ),
        # What a user without the mcp_client flag or MCP client access gets.
        pytest.param(answer(catalog()), "the list is empty", id="empty_list"),
    ],
)
def test_fetch_mcp_tool_names_raises_without_names(urlopen, message):
    with (
        patch.object(check.urllib.request, "urlopen", urlopen),
        pytest.raises(ToolListError) as error,
    ):
        fetch_mcp_tool_names(URL, "secret")

    assert message in str(error.value)


@pytest.fixture(name="run")
def run_fixture(tmp_path: Path, registry: ToolsRegistry):
    """Run ``main`` on one config that names ``read_file`` and ``save_note``, with the given fetch function."""
    config = write_config(
        tmp_path / "flow.yml", [agent("agent", gitlab("read_file", "save_note"))]
    )

    def run(fetch):
        with patch.object(check, "fetch_mcp_tool_names", fetch):
            return main(["--gitlab-url", URL])

    with (
        patch.object(check, "shipped_configs", return_value=[config]),
        patch.object(check, "_make_validation_tools_registry", return_value=registry),
        patch.dict(os.environ, {TOKEN_VARIABLE: "secret"}),
    ):
        yield run


def test_main_passes_when_every_name_is_a_gitlab_mcp_tool(run, capsys):
    assert run(lambda _url, _token: {"save_note"}) == 0
    assert "All 1 `server: gitlab` names" in capsys.readouterr().out


def test_main_names_each_missing_tool(run, capsys):
    assert run(lambda _url, _token: {"save_notes"}) == 1

    out = capsys.readouterr().out
    assert f"neither native tools nor GitLab MCP tools of {URL}" in out
    assert "  save_note: " in out
    assert "flow.yml (component agent)" in out
    assert "read_file" not in out


def test_main_reports_a_failed_request_apart_from_missing_names(run, capsys):
    def fetch(_url, _token):
        raise ToolListError("HTTP 403, insufficient_scope")

    assert run(fetch) == 1

    out = capsys.readouterr().out
    assert (
        f"Could not list the GitLab MCP tools of {URL}: HTTP 403, insufficient_scope"
        in out
    )
    assert "neither native" not in out


def test_main_needs_a_token(capsys):
    with patch.dict(os.environ, clear=True):
        assert main([]) == 1

    assert f"Set {TOKEN_VARIABLE}" in capsys.readouterr().out
