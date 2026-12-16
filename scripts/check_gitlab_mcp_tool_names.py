#!/usr/bin/env python
"""Fail when a shipped flow config names a GitLab tool that is neither a native tool nor a GitLab MCP tool.

Under ``server: gitlab`` a ``tools:`` selector name picks a native tool first, then a tool of the GitLab MCP server. The
config sweep in ``tests/duo_workflow_service/agent_platform/test_configs.py`` checks the native names. The repository
has no list of GitLab MCP tools, so the sweep passes every other name. At runtime DWS logs a name that matches no tool,
and the agent runs without it.

This script gets the GitLab MCP tool names from the AI Catalog list (the ``aiCatalogMcpTools`` GraphQL field) and
fails when a ``server: gitlab`` name of a ``v1`` or ``experimental`` config is in neither list. The AI Catalog list
holds every tool that the GitLab MCP server registers, for every user. It leaves out unlisted tools, which are old
names that wait for removal, so a config that names one fails. It also holds the Orbit tools.

The token needs the ``read_api`` or ``api`` scope. Its user must have the ``mcp_client`` feature flag and MCP client
access (on gitlab.com, through one of the user's top-level groups). Otherwise the list is empty, and the script fails.

Usage:
    GITLAB_API_TOKEN=<token> python -m scripts.check_gitlab_mcp_tool_names [--gitlab-url URL]
"""

import argparse
import http.client
import json
import os
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import yaml

from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig as ExperimentalFlowConfig,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.tools_config import (
    parse_component_tools,
)
from duo_workflow_service.agent_platform.v1.flows.validation import (
    _make_validation_tools_registry,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from lib.feature_roots import default_features_dir

TOKEN_VARIABLE = "GITLAB_API_TOKEN"
_DEFAULT_GITLAB_URL = "https://gitlab.com"
# ponytail: one page of at most 1000 tools, the field's limit. A longer list shows up as missing names.
MCP_TOOLS_QUERY = "{ aiCatalogMcpTools(first: 1000) { nodes { name } } }"
_RED, _GREEN, _RESET = "\033[31m", "\033[32m", "\033[0m"


class ToolListError(Exception):
    """GitLab didn't return the GitLab MCP tool names."""


def shipped_configs() -> list[Path]:
    """Return every ``v1`` and ``experimental`` flow config file, with the globs of the config sweep."""
    features = default_features_dir()
    return sorted(
        [
            *FlowConfig.DIRECTORY_PATH.glob("**/*.yml"),
            *ExperimentalFlowConfig.DIRECTORY_PATH.glob("**/*.yml"),
            *features.glob("*/*/config/*.yml"),
            *features.glob("*/*/config/experimental/*.yml"),
        ]
    )


def is_native(registry: ToolsRegistry, name: str) -> bool:
    """Whether the registry knows ``name`` as a native tool, as the config sweep decides it.

    The sweep checks a native name, and flags one that the flow can't get, so this script skips it.
    """
    return (
        registry.get(name) is not None
        or registry._unavailable_reason(name) != "unknown"
    )


def gitlab_mcp_names(
    config_paths: Iterable[Path], registry: ToolsRegistry
) -> dict[str, list[str]]:
    """Map each ``server: gitlab`` name that isn't a native tool to the places that name it.

    A place is ``<config path> (component <name>)``.
    """
    places: dict[str, list[str]] = defaultdict(list)
    for path in config_paths:
        for component in (yaml.safe_load(path.read_text()) or {}).get("components", []):
            for selector in parse_component_tools(component) or []:
                if selector.server != "gitlab":
                    continue
                for name in selector.names:
                    if not is_native(registry, name):
                        places[name].append(
                            f"{os.path.relpath(path)} (component {component.get('name')})"
                        )
    return dict(places)


def fetch_mcp_tool_names(gitlab_url: str, token: str) -> set[str]:
    """Return the GitLab MCP tool names of the AI Catalog list.

    Raises:
        ToolListError: The request failed, GraphQL returned errors, the response has no
            tool list, or the list is empty.
    """
    request = urllib.request.Request(
        f"{gitlab_url.rstrip('/')}/api/graphql",
        data=json.dumps({"query": MCP_TOOLS_QUERY}).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        raise ToolListError(
            f"HTTP {exc.code}, {exc.read().decode(errors='replace')}"
        ) from exc
    # A network error, a timeout, a body that isn't JSON or a broken response.
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise ToolListError(str(exc)) from exc

    if body.get("errors"):
        raise ToolListError(json.dumps(body["errors"]))
    try:
        nodes = body["data"]["aiCatalogMcpTools"]["nodes"]
    except (KeyError, TypeError) as exc:
        raise ToolListError(f"unexpected response: {json.dumps(body)}") from exc
    names = {node["name"] for node in nodes}
    if not names:
        raise ToolListError(
            "the list is empty. The token's user needs the mcp_client feature flag and MCP client access."
        )
    return names


def main(argv: list[str] | None = None) -> int:
    """Run the check and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gitlab-url",
        default=_DEFAULT_GITLAB_URL,
        help="GitLab instance that lists the GitLab MCP tools (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    # pylint: disable-next=direct-environment-variable-reference
    token = os.environ.get(TOKEN_VARIABLE)
    if not token:
        print(f"{_RED}Set {TOKEN_VARIABLE} to a token with the read_api scope.{_RESET}")
        return 1

    places = gitlab_mcp_names(shipped_configs(), _make_validation_tools_registry())

    try:
        available = fetch_mcp_tool_names(args.gitlab_url, token)
    except ToolListError as exc:
        print(
            f"{_RED}Could not list the GitLab MCP tools of {args.gitlab_url}: {exc}{_RESET}"
        )
        return 1

    lines = [
        f"  {name}: {place}"
        for name in sorted(places)
        if name not in available
        for place in places[name]
    ]
    if lines:
        print(
            f"{_RED}These `server: gitlab` tool names are neither native tools nor GitLab MCP tools of "
            f"{args.gitlab_url}:\n" + "\n".join(lines) + "\n\n"
            "DWS selects nothing for such a name, so the agent runs without the tool. Fix the spelling, or use the "
            "current name of a renamed tool. A tool that Rails merged but this instance doesn't run yet fails until "
            f"the deploy. An unlisted tool also fails.{_RESET}"
        )
        return 1

    print(
        f"{_GREEN}All {len(places)} `server: gitlab` names that aren't native tools are GitLab MCP tools of "
        f"{args.gitlab_url}.{_RESET}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
