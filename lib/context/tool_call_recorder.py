"""A per-scope record of which allow-listed tools were called, and with which path-like argument.

The recorder is a mutable object held in a ``ContextVar``. The owner of a scope (for example one ``for_each`` item) calls
``tool_call_recorder.set(...)`` once, before it runs anything. Code that runs below it, including ``asyncio`` child
tasks such as the ``gather`` tasks of a tool node, finds the same object through its inherited context and mutates it. A
``set()`` made in a child task would not reach the owner, but a mutation of the shared object does.

Only the tool name, a few path-like or position arguments and whether the call succeeded are kept. Tool output is never stored.
"""

from contextvars import ContextVar
from typing import Any, Optional

__all__ = [
    "MAX_RECORDED_CALLS",
    "MAX_RECORDED_VALUE_CHARS",
    "RECORDED_ARG_BY_TOOL",
    "ToolCallRecorder",
    "ToolCallReservation",
    "tool_call_recorder",
]

#: Calls kept per recorder. Later calls are counted but not stored.
MAX_RECORDED_CALLS = 200

#: Characters kept of a recorded argument value.
MAX_RECORDED_VALUE_CHARS = 500

#: The arguments kept for each tool, in the order they are recorded. An argument that is not set is left out. A tool
#: that is not listed here is recorded with no arguments.
RECORDED_ARG_BY_TOOL: dict[str, tuple[str, ...]] = {
    "read_file": ("file_path",),
    "get_repository_file": ("file_path", "url", "offset", "limit"),
    "find_files": ("name_pattern",),
    "grep": ("search_directory",),
}

#: Arguments recorded as integers rather than as truncated text.
_INTEGER_ARGS = frozenset({"offset", "limit"})

#: What a tool uses for an argument that was not sent, recorded in its place so the record shows what the call searched.
_DEFAULT_ARG_VALUES: dict[str, dict[str, str]] = {
    "grep": {"search_directory": "."},
}


def _kept_value(name: str, value: Any) -> Optional[str | int]:
    """``value`` as it is recorded: an integer for ``_INTEGER_ARGS``, else text cut to the limit.

    Returns ``None`` for an integer argument whose value is not an integer.
    """
    if name not in _INTEGER_ARGS:
        return str(value)[:MAX_RECORDED_VALUE_CHARS]
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _kept_args(tool: str, args: dict[str, Any]) -> dict[str, str | int]:
    """The arguments of ``tool`` out of ``args`` that are recorded; empty when there are none."""
    defaults = _DEFAULT_ARG_VALUES.get(tool, {})
    kept: dict[str, str | int] = {}
    for name in RECORDED_ARG_BY_TOOL.get(tool, ()):
        value = args.get(name)
        if name in defaults and not value:
            value = defaults[name]
        if value is None:
            continue
        kept_value = _kept_value(name, value)
        if kept_value is not None:
            kept[name] = kept_value
    return kept


class ToolCallReservation:
    """One entry of a recorder, taken when the call starts and completed when it ends.

    The entry exists from the moment of the reservation with ``ok`` false, so a call that never completes, for example
    because its task was cancelled, is recorded as not ok rather than left without an outcome.
    """

    def __init__(self, entry: dict[str, Any]) -> None:
        self._entry = entry

    def complete(self, args: dict[str, Any], ok: bool) -> None:
        """Set the final arguments and outcome of the call."""
        self._entry["args"] = _kept_args(self._entry["tool"], args)
        self._entry["ok"] = ok


class ToolCallRecorder:
    """Records the calls of the allow-listed tools, in the order they were started.

    Args:
        allowed: Names of the tools to record. A call to any other tool is ignored by the caller.
    """

    def __init__(self, allowed: frozenset[str]) -> None:
        self.allowed = allowed
        self.dropped = 0
        self._entries: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        """A copy of the recorded calls, as ``{"tool", "args", "ok"}`` in the order the calls started."""
        return [{**entry, "args": dict(entry["args"])} for entry in self._entries]

    def reserve(self, tool: str, args: dict[str, Any]) -> Optional[ToolCallReservation]:
        """Take the next position for a call that is starting.

        Callers reserve before their first ``await``, so the order of reservations is the order of the calls even when
        the calls finish in another order. Returns ``None`` once ``MAX_RECORDED_CALLS`` is reached.
        """
        if len(self._entries) >= MAX_RECORDED_CALLS:
            self.dropped += 1
            return None
        entry = {"tool": tool, "args": _kept_args(tool, args), "ok": False}
        self._entries.append(entry)
        return ToolCallReservation(entry)


#: The recorder of the enclosing scope, or ``None`` when nothing is recording.
tool_call_recorder: ContextVar[Optional[ToolCallRecorder]] = ContextVar(
    "tool_call_recorder", default=None
)
