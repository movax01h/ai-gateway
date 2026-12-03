from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

current_tool_call_id: ContextVar[Optional[str]] = ContextVar(
    "current_tool_call_id", default=None
)


@contextmanager
def running_tool_call(tool_call_id: Optional[str]) -> Iterator[None]:
    token = current_tool_call_id.set(tool_call_id)
    try:
        yield
    finally:
        current_tool_call_id.reset(token)
