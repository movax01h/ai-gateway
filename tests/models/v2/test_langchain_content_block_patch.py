import importlib
from importlib.metadata import version
from unittest.mock import patch

from langchain_core.messages import content as lc_content
from packaging.version import Version

from ai_gateway.models.v2 import langchain_content_block_patch


def test_get_data_content_block_types_is_cached():
    assert hasattr(lc_content._get_data_content_block_types, "cache_info")

    first = lc_content._get_data_content_block_types()
    info_after_first = lc_content._get_data_content_block_types.cache_info()

    with patch.object(lc_content, "get_type_hints") as mock_get_type_hints:
        second = lc_content._get_data_content_block_types()

    info_after_second = lc_content._get_data_content_block_types.cache_info()
    mock_get_type_hints.assert_not_called()
    assert second == first
    assert info_after_first.misses == 1
    assert info_after_second.hits == 1


def test_is_data_content_block_uses_cached_lookup():
    assert lc_content.is_data_content_block(
        {"type": "image", "base64": "AAAA", "mime_type": "image/png"}
    )
    assert not lc_content.is_data_content_block({"type": "text", "text": "hello"})

    info = lc_content._get_data_content_block_types.cache_info()
    assert info.misses == 1
    assert info.hits == 1


def test_patch_is_idempotent_on_reload():
    original_fn = lc_content._get_data_content_block_types
    importlib.reload(langchain_content_block_patch)

    assert lc_content._get_data_content_block_types is original_fn


def test_patch_is_still_needed():
    installed = Version(version("langchain-core"))
    assert installed <= Version("1.8.1"), (
        f"langchain-core {installed} is newer than 1.8.1; check whether upstream "
        "now caches _get_data_content_block_types. If so, delete "
        "ai_gateway/models/v2/langchain_content_block_patch.py, its import in "
        "ai_gateway/models/v2/anthropic_claude.py, this test file and the "
        "clear_langchain_content_block_cache fixture in tests/models/conftest.py. "
        "If not, raise the version here and in the patch module comment."
    )
