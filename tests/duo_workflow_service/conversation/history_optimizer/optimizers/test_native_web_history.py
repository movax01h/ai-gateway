"""Tests for ``NativeWebHistoryOptimizer``, the read-side backstop for native web results."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from duo_workflow_service.conversation.history_optimizer.optimizers.native_web_history import (
    NativeWebHistoryOptimizer,
)
from duo_workflow_service.entities.native_web_history import to_history


def _raw_search_pair():
    return [
        {
            "type": "server_tool_use",
            "id": "s1",
            "name": "web_search",
            "input": {"query": "gitlab duo"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "s1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://x",
                    "title": "X",
                    "encrypted_content": "opaque",
                }
            ],
        },
    ]


class TestNativeWebHistoryOptimizer:
    @pytest.mark.asyncio
    async def test_cleans_a_pre_deploy_raw_history_and_reports_modified(self):
        optimizer = NativeWebHistoryOptimizer()
        history = [
            HumanMessage(content="search"),
            AIMessage(content=_raw_search_pair()),
        ]

        result = await optimizer.optimize(history)

        assert result.was_modified is True
        cleaned_content = result.messages[-1].content
        assert "opaque" not in str(cleaned_content)
        assert all(
            not (isinstance(b, dict) and b.get("type") == "web_search_tool_result")
            for b in cleaned_content
        )

    @pytest.mark.asyncio
    async def test_leaves_a_marked_message_unmodified(self):
        optimizer = NativeWebHistoryOptimizer()
        marked = to_history(AIMessage(content=_raw_search_pair()))
        history = [HumanMessage(content="search"), marked]

        result = await optimizer.optimize(history)

        assert result.was_modified is False
        assert result.messages == history

    @pytest.mark.asyncio
    async def test_a_history_with_nothing_native_is_unmodified(self):
        optimizer = NativeWebHistoryOptimizer()
        history = [HumanMessage(content="hi"), AIMessage(content="hello")]

        result = await optimizer.optimize(history)

        assert result.was_modified is False
        assert result.messages == history
