"""Unit tests for the per-scope tool call recorder."""

import asyncio

import pytest

from lib.context.tool_call_recorder import (
    MAX_RECORDED_CALLS,
    MAX_RECORDED_VALUE_CHARS,
    ToolCallRecorder,
    tool_call_recorder,
)


class TestToolCallRecorder:
    @pytest.fixture(name="recorder")
    def recorder_fixture(self) -> ToolCallRecorder:
        return ToolCallRecorder(frozenset({"read_file", "grep", "find_files"}))

    @pytest.mark.parametrize(
        "tool,args,kept",
        [
            ("read_file", {"file_path": "a.py", "offset": 3}, {"file_path": "a.py"}),
            (
                "get_repository_file",
                {"file_path": "a.py", "ref": "main"},
                {"file_path": "a.py"},
            ),
            (
                "get_repository_file",
                {"url": "https://gitlab.com/g/p/-/blob/main/a.py"},
                {"url": "https://gitlab.com/g/p/-/blob/main/a.py"},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "url": "https://x/a.py", "ref": "main"},
                {"file_path": "a.py", "url": "https://x/a.py"},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": 10, "limit": 50},
                {"file_path": "a.py", "offset": 10, "limit": 50},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": 0, "limit": None},
                {"file_path": "a.py", "offset": 0},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": "10", "limit": 5.0},
                {"file_path": "a.py", "offset": 10, "limit": 5},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": "ten", "limit": [1]},
                {"file_path": "a.py"},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": float("inf"), "limit": 50},
                {"file_path": "a.py", "limit": 50},
            ),
            (
                "get_repository_file",
                {"file_path": "a.py", "offset": 0, "limit": float("-inf")},
                {"file_path": "a.py", "offset": 0},
            ),
            ("find_files", {"name_pattern": "*.py", "x": 1}, {"name_pattern": "*.py"}),
            (
                "grep",
                {"search_directory": "src", "keywords": "k"},
                {"search_directory": "src"},
            ),
            ("grep", {"keywords": "k"}, {"search_directory": "."}),
            ("grep", {"search_directory": None}, {"search_directory": "."}),
            ("grep", {"search_directory": ""}, {"search_directory": "."}),
            ("read_file", {}, {}),
            ("read_file", {"file_path": None}, {}),
            ("edit_file", {"file_path": "a.py"}, {}),
        ],
    )
    def test_only_the_listed_arguments_are_kept(self, recorder, tool, args, kept):
        reservation = recorder.reserve(tool, args)
        assert reservation is not None
        reservation.complete(args, ok=True)

        assert recorder.calls == [{"tool": tool, "args": kept, "ok": True}]

    def test_a_value_is_cut_to_the_limit(self, recorder):
        args = {"file_path": "p" * 1000}
        reservation = recorder.reserve("read_file", args)
        assert reservation is not None
        reservation.complete(args, ok=True)

        assert recorder.calls[0]["args"]["file_path"] == "p" * MAX_RECORDED_VALUE_CHARS

    def test_calls_past_the_cap_are_counted_but_not_kept(self, recorder):
        for n in range(MAX_RECORDED_CALLS + 5):
            reservation = recorder.reserve("read_file", {"file_path": str(n)})
            if reservation is not None:
                reservation.complete({"file_path": str(n)}, ok=True)

        assert recorder.dropped == 5
        assert len(recorder.calls) == MAX_RECORDED_CALLS
        assert recorder.calls[-1]["args"]["file_path"] == str(MAX_RECORDED_CALLS - 1)

    def test_a_reservation_is_ordered_by_when_it_was_taken(self, recorder):
        first = recorder.reserve("read_file", {"file_path": "1"})
        second = recorder.reserve("read_file", {"file_path": "2"})
        assert first is not None and second is not None

        second.complete({"file_path": "2"}, ok=True)
        first.complete({"file_path": "1"}, ok=False)

        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "1"}, "ok": False},
            {"tool": "read_file", "args": {"file_path": "2"}, "ok": True},
        ]

    def test_a_reservation_that_never_completes_reads_as_not_ok(self, recorder):
        recorder.reserve("read_file", {"file_path": "1"})

        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "1"}, "ok": False}
        ]

    def test_a_reservation_past_the_cap_is_refused(self, recorder):
        for n in range(MAX_RECORDED_CALLS):
            reservation = recorder.reserve("read_file", {"file_path": str(n)})
            if reservation is not None:
                reservation.complete({"file_path": str(n)}, ok=True)

        assert recorder.dropped == 0
        assert recorder.reserve("read_file", {"file_path": "x"}) is None
        assert recorder.dropped == 1

    def test_calls_is_a_copy(self, recorder):
        reservation = recorder.reserve("read_file", {"file_path": "a"})
        assert reservation is not None
        reservation.complete({"file_path": "a"}, ok=True)

        recorder.calls[0]["args"]["file_path"] = "changed"
        recorder.calls.clear()

        assert recorder.calls[0]["args"]["file_path"] == "a"

    def test_there_is_no_recorder_by_default(self):
        assert tool_call_recorder.get() is None

    @pytest.mark.asyncio
    async def test_the_recorder_is_the_same_object_in_a_child_task(self, recorder):
        token = tool_call_recorder.set(recorder)
        try:

            async def child() -> None:
                found = tool_call_recorder.get()
                assert found is recorder
                reservation = found.reserve("read_file", {"file_path": "a"})
                assert reservation is not None
                reservation.complete({"file_path": "a"}, ok=True)

            await asyncio.create_task(child())
        finally:
            tool_call_recorder.reset(token)

        assert len(recorder.calls) == 1
