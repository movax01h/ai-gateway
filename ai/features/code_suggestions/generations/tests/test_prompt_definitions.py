# pylint: disable=file-naming-for-tests
from pathlib import Path

import yaml

from lib.version import resolve_version

_BASE_DIR = Path(__file__).parent.parent / "prompts" / "base"
_VERSION_THAT_GITLAB_RAILS_REQUESTS = "^1.0.0"


def test_requested_version_turns_prompt_caching_off() -> None:
    versions = [path.stem for path in _BASE_DIR.glob("*.yml")]
    resolved = resolve_version(versions, _VERSION_THAT_GITLAB_RAILS_REQUESTS)
    params = yaml.safe_load((_BASE_DIR / f"{resolved}.yml").read_text())["params"]

    assert params.get("cache_control_injection_points") == []
