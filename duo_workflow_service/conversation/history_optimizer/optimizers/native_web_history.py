"""Read-side backstop: drops unsecured native web result blocks before every LLM call."""

from langchain_core.messages import BaseMessage

from duo_workflow_service.conversation.history_optimizer.base import HistoryOptimizer
from duo_workflow_service.conversation.history_optimizer.schema import (
    OptimizationResult,
)
from duo_workflow_service.entities.native_web_history import (
    drop_unsecured_native_blocks,
)


class NativeWebHistoryOptimizer(HistoryOptimizer):
    """Cleans any ``AIMessage`` that reached history without going through ``to_history``.

    Catches write paths that skip the single entry point and checkpoints written before it existed. Runs no scan, only
    removal, so it belongs first in the pipeline: every later optimizer (and the LLM call itself) then sees only history
    that was either scanned or stripped of what wasn't.
    """

    async def optimize(self, history: list[BaseMessage]) -> OptimizationResult:
        cleaned = drop_unsecured_native_blocks(history)
        was_modified = len(cleaned) != len(history) or any(
            before is not after for before, after in zip(history, cleaned)
        )
        return OptimizationResult(messages=cleaned, was_modified=was_modified)
