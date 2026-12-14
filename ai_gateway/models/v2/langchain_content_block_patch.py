from functools import lru_cache

from langchain_core.messages import content as _content

# langchain-core <=1.8.1 recomputes _get_data_content_block_types() via
# typing.get_type_hints() on every is_data_content_block() call during
# langchain_anthropic._format_messages. Since DataContentBlock is a static
# type union, the result is invariant at runtime, so cache it.
# Remove this module and its import in anthropic_claude.py once langchain-core
# caches the lookup itself; the cache_info check below then makes this a no-op.
# Removal tracked in:
# https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4059
if hasattr(_content, "_get_data_content_block_types") and not hasattr(
    _content._get_data_content_block_types, "cache_info"
):
    _content._get_data_content_block_types = lru_cache(maxsize=1)(
        _content._get_data_content_block_types
    )
