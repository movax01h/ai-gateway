from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

current_tool_call_id: ContextVar[Optional[str]] = ContextVar(
    "current_tool_call_id", default=None
)

current_tool_call_name: ContextVar[Optional[str]] = ContextVar(
    "current_tool_call_name", default=None
)


@contextmanager
def running_tool_call(
    tool_call_id: Optional[str], tool_name: Optional[str] = None
) -> Iterator[None]:
    id_token = current_tool_call_id.set(tool_call_id)
    name_token = current_tool_call_name.set(tool_name)
    try:
        yield
    finally:
        current_tool_call_name.reset(name_token)
        current_tool_call_id.reset(id_token)
