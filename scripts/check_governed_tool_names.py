#!/usr/bin/env python
"""Check the governed tool name snapshot against the GitLab monolith's tool rules registry.

`duo_workflow_service/components/governed_tool_names.py` copies the tool names gitlab-org/gitlab governs: the AI
Catalog built-in tools that `ee/lib/ai/tool_rules/registry.rb` maps to a privilege group. The unit tests keep this
service consistent with that copy. This script catches the copy drifting from the monolith, in either direction.

    poetry run python scripts/check_governed_tool_names.py  # compare with gitlab-org/gitlab master, exit 1 on drift
"""

import argparse
import re
import sys
from collections.abc import Set as AbstractSet
from pathlib import Path

import requests

from duo_workflow_service.components.governed_tool_names import (
    MCP_SERVER_ONLY_TOOL_NAMES,
    RAILS_GOVERNED_TOOL_NAMES,
    UNGOVERNED_TOOL_NAMES,
)

_RAW_URL = "https://gitlab.com/gitlab-org/gitlab/-/raw/{ref}/{path}"
REGISTRY_PATH = "ee/lib/ai/tool_rules/registry.rb"
CATALOG_PATH = "ee/lib/ai/catalog/built_in_tool_definitions.rb"

_MAPPING_RE = re.compile(r"PRIVILEGE_GROUP_MAPPING = \{(.*?)\n\s*\}\.freeze", re.S)
_GROUP_RE = re.compile(r"\w+: %w\[(.*?)\]", re.S)
_CATALOG_NAME_RE = re.compile(r'^\s*name: "([^"]+)"', re.M)
_UNGOVERNED_RE = re.compile(r"UNGOVERNED_TOOLS = %w\[(.*?)\]", re.S)


class ParseError(Exception):
    """The monolith's source no longer has the shape this script reads."""


def governed_names(registry_source: str, catalog_source: str) -> set[str]:
    """Mapped tool names that have a catalog entry, as `Registry.all_tool_names` computes them.

    Args:
        registry_source: Text of `ee/lib/ai/tool_rules/registry.rb`.
        catalog_source: Text of `ee/lib/ai/catalog/built_in_tool_definitions.rb`.

    Returns:
        The tool names that are both mapped to a privilege group and cataloged.

    Raises:
        ParseError: Either source no longer has the shape this function reads.
    """
    mapping = _MAPPING_RE.search(registry_source)
    if not mapping:
        raise ParseError(f"PRIVILEGE_GROUP_MAPPING not found in {REGISTRY_PATH}")
    mapped = {
        name for group in _GROUP_RE.findall(mapping.group(1)) for name in group.split()
    }
    catalog = set(_CATALOG_NAME_RE.findall(catalog_source))
    if not mapped or not catalog:
        raise ParseError("no mapped or catalog tool names found")
    return mapped & catalog


def ungoverned_names(registry_source: str) -> set[str]:
    """Tool names gitlab-org/gitlab keeps out of governance on purpose.

    Args:
        registry_source: Text of `ee/lib/ai/tool_rules/registry.rb`.

    Returns:
        The names in `UNGOVERNED_TOOLS`.

    Raises:
        ParseError: The registry has no `UNGOVERNED_TOOLS` list.
    """
    match = _UNGOVERNED_RE.search(registry_source)
    if not match:
        raise ParseError(f"UNGOVERNED_TOOLS not found in {REGISTRY_PATH}")
    return set(match.group(1).split())


def drift_report(governed: AbstractSet[str], snapshot: AbstractSet[str]) -> list[str]:
    """Describe how the snapshot differs from the names GitLab governs.

    Args:
        governed: Tool names that gitlab-org/gitlab governs.
        snapshot: Tool names listed in `governed_tool_names.py`.

    Returns:
        One message per direction of drift. The scheduled job prints them, and an empty
        list means no drift.
    """
    messages = []
    if missing := sorted(governed - snapshot):
        messages.append(
            f"governed in gitlab-org/gitlab, missing from the snapshot: {missing}"
        )
    if extra := sorted(snapshot - governed):
        messages.append(f"in the snapshot, not governed in gitlab-org/gitlab: {extra}")
    return messages


def fetch(path: str, ref: str) -> str:
    """Return a gitlab-org/gitlab file at `ref`, read from gitlab.com.

    Args:
        path: File path in gitlab-org/gitlab.
        ref: Branch, tag or commit to read it at.

    Raises:
        requests.RequestException: The file could not be fetched.
    """
    response = requests.get(_RAW_URL.format(ref=ref, path=path), timeout=30)
    response.raise_for_status()
    return response.text


def _read_sources(args: argparse.Namespace) -> tuple[str, str]:
    paths = (REGISTRY_PATH, CATALOG_PATH)
    if args.from_dir:
        registry, catalog = ((args.from_dir / p).read_text() for p in paths)
    else:
        registry, catalog = (fetch(p, args.ref) for p in paths)
    return registry, catalog


def main(argv: list[str] | None = None) -> int:
    """Compare the snapshot with gitlab-org/gitlab.

    Returns:
        0 when they match, 1 on drift, and 2 when the sources can't be read or parsed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ref", default="master", help="gitlab-org/gitlab ref to compare with"
    )
    parser.add_argument(
        "--from-dir",
        type=Path,
        metavar="PATH",
        help="read both files from a gitlab-org/gitlab checkout instead of gitlab.com",
    )
    args = parser.parse_args(argv)

    try:
        registry, catalog = _read_sources(args)
    # requests.RequestException is an OSError, so this also covers a bad --from-dir.
    except OSError as e:
        print(f"Could not read the registry: {e}", file=sys.stderr)
        return 2

    try:
        governed = governed_names(registry, catalog)
        ungoverned = ungoverned_names(registry)
    except ParseError as e:
        print(f"Could not read the registry: {e}", file=sys.stderr)
        return 2

    messages = drift_report(
        governed, RAILS_GOVERNED_TOOL_NAMES | MCP_SERVER_ONLY_TOOL_NAMES
    )
    if unknown := sorted(UNGOVERNED_TOOL_NAMES - ungoverned):
        messages.append(
            f"ungoverned in the snapshot, not in gitlab-org/gitlab UNGOVERNED_TOOLS: {unknown}"
        )
    for message in messages:
        print(message)
    if not messages:
        print(f"No drift: {len(governed)} governed tool names match.")
    return 1 if messages else 0


if __name__ == "__main__":
    sys.exit(main())
