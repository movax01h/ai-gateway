# pylint: disable=file-naming-for-tests
import json
from unittest.mock import AsyncMock

import pytest

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools import tool_output_manager
from duo_workflow_service.tools.search import INCOMPLETE_TOO_LARGE, BlobSearch
from duo_workflow_service.tools.tool_output_manager import ToolOutputSettings

ENV = "DUO_WORKFLOW_TOOL_OUTPUT__TRUNCATION"
RAISED = {"max_bytes": 600_000, "truncated_size": 300_000}
LOWERED = {"max_bytes": 20_000, "truncated_size": 10_000}


def _use_overrides(monkeypatch, override):
    monkeypatch.setenv(ENV, json.dumps(override))
    monkeypatch.setattr(
        tool_output_manager, "_TOOL_OUTPUT_SETTINGS", ToolOutputSettings()
    )


def _hits(count, size):
    return [
        {
            "basename": f"app_{i}",
            "data": "x = 1\n" * (size // 6),
            "path": f"src/app_{i}.py",
            "filename": f"src/app_{i}.py",
            "id": None,
            "ref": "main",
            "startline": 1,
            "project_id": 6,
        }
        for i in range(count)
    ]


def _tool(hits):
    async def aget(*_args, **_kwargs):
        return GitLabHttpResponse(status_code=200, body=hits, headers={})

    client = AsyncMock()
    client.aget.side_effect = aget
    return BlobSearch(metadata={"gitlab_client": client})


@pytest.mark.asyncio
async def test_raised_limit_reaches_blob_search(monkeypatch):
    """About 300 KB of results, under the raised 600 000 byte limit."""
    _use_overrides(monkeypatch, {"default": RAISED})
    hits = _hits(19, 15_000)

    payload = json.loads(await _tool(hits)._arun(id="6", search="x"))

    assert len(payload["search_results"]) == len(hits)
    assert INCOMPLETE_TOO_LARGE not in payload["incomplete"]


@pytest.mark.asyncio
async def test_lowered_limit_keeps_blob_search_json_valid(monkeypatch):
    """About 50 KB of results, over the lowered 20 000 byte limit."""
    _use_overrides(monkeypatch, {"default": LOWERED})
    hits = _hits(10, 5_000)

    payload = json.loads(await _tool(hits)._arun(id="6", search="x"))

    assert 0 < len(payload["search_results"]) < len(hits)
    assert INCOMPLETE_TOO_LARGE in payload["incomplete"]
