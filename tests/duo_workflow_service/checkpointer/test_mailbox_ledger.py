"""The ledger alone, and guard tests for what it takes from LangGraph and from the saver (ADR-003 section 4).

The guard tests run real graphs on the pinned LangGraph. If an upgrade changes one of these behaviours, the ledger would
name a row with the wrong save, and these tests say so first.
"""

from typing import Any, Optional, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from duo_workflow_service.checkpointer.mailbox_ledger import (
    MAX_CONSUMED_MESSAGES_PER_SAVE,
    MailboxLedger,
)

_TOP = ""
_FINISHED = [("history", "render")]
_CONFIG: Any = {"configurable": {"thread_id": "guard"}}


def _ledger(claims: dict[str, list[str]]) -> MailboxLedger:
    ledger = MailboxLedger()
    ledger.bind(lambda task_id: claims.get(task_id, []))
    return ledger


class TestMailboxLedger:
    def test_the_rows_of_a_finished_task_go_with_the_save_built_on_its_checkpoint(
        self,
    ):
        ledger = _ledger({"task-1": ["row-a"]})

        ledger.park(_TOP, "c1", "task-1", _FINISHED)

        assert ledger.due(_TOP, "c0", "loop") == []
        assert ledger.due(_TOP, "c1", "loop") == ["row-a"]

    def test_a_row_stays_due_until_a_save_is_settled(self):
        ledger = _ledger({"task-1": ["row-a"]})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)

        assert ledger.due(_TOP, "c1", "loop") == ["row-a"]
        # GitLab didn't confirm that save, so the next save of the loop names the row again.
        assert ledger.due(_TOP, "c2", "loop") == ["row-a"]
        ledger.settle(_TOP, ["row-a"])

        assert ledger.due(_TOP, "c3", "loop") == []

    def test_rows_from_two_steps_are_named_oldest_first(self):
        ledger = _ledger({"task-1": ["row-a"], "task-2": ["row-b"]})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)
        ledger.park(_TOP, "c2", "task-2", _FINISHED)

        # GitLab didn't confirm the save built on c1, so row-a is still due when the save built on c2 names row-b.
        assert ledger.due(_TOP, "c1", "loop") == ["row-a"]
        assert ledger.due(_TOP, "c2", "loop") == ["row-a", "row-b"]

    def test_a_save_that_named_no_row_settles_nothing(self):
        ledger = _ledger({"task-1": ["row-a"]})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)
        ledger.due(_TOP, "c1", "loop")

        ledger.settle(_TOP, [])

        assert ledger.due(_TOP, "c2", "loop") == ["row-a"]

    def test_a_row_that_two_tasks_report_is_named_once(self):
        ledger = _ledger({"task-1": ["row-a"], "task-2": ["row-a", "row-b"]})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)
        ledger.park(_TOP, "c1", "task-2", _FINISHED)

        assert ledger.due(_TOP, "c1", "loop") == ["row-a", "row-b"]

    @pytest.mark.parametrize(
        "writes",
        [
            [("history", "render"), ("__error__", RuntimeError())],
            [("__interrupt__", ())],
            [("__interrupt__", ()), ("__resume__", "answer")],
            [("__resume__", "answer")],
            [],
        ],
        ids=[
            "failed",
            "paused",
            "paused after a resume",
            "only a resume value",
            "no writes",
        ],
    )
    def test_a_task_that_did_not_finish_reports_nothing(self, writes):
        ledger = _ledger({"task-1": ["row-a"]})

        ledger.park(_TOP, "c1", "task-1", writes)

        assert ledger.due(_TOP, "c1", "loop") == []

    def test_a_task_that_finished_with_nothing_to_write_still_reports(self):
        ledger = _ledger({"task-1": ["row-a"]})

        # What LangGraph hands over for a task that returned no update.
        ledger.park(_TOP, "c1", "task-1", [("__no_writes__", None)])

        assert ledger.due(_TOP, "c1", "loop") == ["row-a"]

    @pytest.mark.parametrize("source", ["update", "input", "fork", None])
    def test_only_a_save_of_the_loop_names_rows(self, source):
        ledger = _ledger({"task-1": ["row-a"]})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)

        # A state update on c1 builds a checkpoint without the writes of the step that ran on c1.
        assert ledger.due(_TOP, "c1", source) == []
        assert ledger.due(_TOP, "c1", "loop") == ["row-a"]

    def test_each_namespace_keeps_its_own_rows(self):
        ledger = _ledger({"nested-task": ["row-a"]})
        ledger.park("subagent:1", "c1", "nested-task", _FINISHED)

        assert ledger.due(_TOP, "c1", "loop") == []
        assert ledger.due("subagent:1", "c1", "loop") == ["row-a"]

    def test_a_ledger_that_is_not_bound_reports_nothing(self):
        ledger = MailboxLedger()

        ledger.park(_TOP, "c1", "task-1", _FINISHED)

        assert ledger.due(_TOP, "c1", "loop") == []

    def test_a_save_names_no_more_rows_than_gitlab_takes_and_the_rest_stay_due(self):
        rows = [f"row-{number}" for number in range(MAX_CONSUMED_MESSAGES_PER_SAVE + 5)]
        ledger = _ledger({"task-1": rows})
        ledger.park(_TOP, "c1", "task-1", _FINISHED)

        named = ledger.due(_TOP, "c1", "loop")
        ledger.settle(_TOP, named)

        assert named == rows[:MAX_CONSUMED_MESSAGES_PER_SAVE]
        assert ledger.due(_TOP, "c2", "loop") == rows[MAX_CONSUMED_MESSAGES_PER_SAVE:]

    def test_it_keeps_nothing_for_a_namespace_once_its_rows_are_settled(self):
        ledger = _ledger({"task-1": ["row-a"]})
        for number in range(3):
            # A nested run gets a new namespace for every dispatch, and most of them claim nothing.
            ledger.due(f"subagent:{number}", "c1", "loop")
        ledger.park(_TOP, "c1", "task-1", _FINISHED)
        ledger.settle(_TOP, ledger.due(_TOP, "c1", "loop"))

        assert not ledger._due
        assert not ledger._parked


class _State(TypedDict, total=False):
    steps: list[str]


class _RecordingSaver(InMemorySaver):
    """Records what LangGraph hands a saver, in the order each call starts."""

    def __init__(self, *, fail_saves: frozenset[int] = frozenset()) -> None:
        super().__init__()
        self.events: list[tuple[Any, ...]] = []
        self._fail_saves = fail_saves
        self._saves = 0

    async def aput_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        # Recorded before any await, where the ledger parks.
        self.events.append(
            (
                "task",
                config["configurable"]["checkpoint_id"],
                tuple(channel for channel, _ in writes),
            )
        )
        await super().aput_writes(config, writes, task_id, task_path)

    async def aput(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        self._saves += 1
        self.events.append(
            ("save", config["configurable"].get("checkpoint_id"), metadata["source"])
        )
        if self._saves in self._fail_saves:
            raise RuntimeError(f"Save {self._saves} failed.")
        return await super().aput(config, checkpoint, metadata, new_versions)

    def saves(self) -> list[tuple[Optional[str], str]]:
        return [event[1:] for event in self.events if event[0] == "save"]

    def tasks(self) -> list[tuple[str, tuple[str, ...]]]:
        return [event[1:] for event in self.events if event[0] == "task"]


def _two_steps(saver: InMemorySaver, second: Any = None) -> Any:
    async def first(state: _State) -> _State:
        return {"steps": ["first"]}

    async def default_second(state: _State) -> _State:
        return {"steps": ["second"]}

    second_step: Any = second or default_second
    builder = StateGraph(_State)
    builder.add_node("first", first)
    builder.add_node("second", second_step)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile(checkpointer=saver)


class TestWhatLangGraphHandsASaver:
    """The order and the content of the saver calls that the ledger rests on."""

    @pytest.mark.asyncio
    async def test_a_tasks_writes_arrive_before_the_save_built_on_its_checkpoint_starts(
        self,
    ):
        saver = _RecordingSaver()

        await _two_steps(saver).ainvoke({"steps": []}, _CONFIG)

        ran_on = [checkpoint for checkpoint, channels in saver.tasks() if channels]
        assert len(ran_on) == 3
        for checkpoint in ran_on:
            task_at = saver.events.index(
                next(e for e in saver.events if e[0] == "task" and e[1] == checkpoint)
            )
            save_at = saver.events.index(
                next(e for e in saver.events if e[0] == "save" and e[1] == checkpoint)
            )
            assert task_at < save_at
            # One save is built on each checkpoint a task ran on, and the loop makes it.
            assert [
                source for parent, source in saver.saves() if parent == checkpoint
            ] == ["loop"]

    @pytest.mark.asyncio
    async def test_the_save_after_a_failed_one_still_runs(self):
        saver = _RecordingSaver(fail_saves=frozenset({2}))

        with pytest.raises(RuntimeError, match="Save 2 failed"):
            await _two_steps(saver).ainvoke({"steps": []}, _CONFIG)

        assert [source for _, source in saver.saves()] == [
            "input",
            "loop",
            "loop",
            "loop",
        ]

    @pytest.mark.asyncio
    async def test_a_state_update_saves_as_an_update_and_not_as_a_step_of_the_loop(
        self,
    ):
        saver = _RecordingSaver()
        graph = _two_steps(saver)
        await graph.ainvoke({"steps": []}, _CONFIG)

        await graph.aupdate_state(_CONFIG, {"steps": ["by hand"]})

        assert saver.saves()[-1][1] == "update"
        assert {source for _, source in saver.saves()[:-1]} == {"input", "loop"}

    @pytest.mark.asyncio
    async def test_a_task_that_failed_says_so_in_its_writes(self):
        async def fails(state: _State) -> _State:
            raise ValueError("The node failed.")

        saver = _RecordingSaver()

        with pytest.raises(ValueError):
            await _two_steps(saver, fails).ainvoke({"steps": []}, _CONFIG)

        assert "__error__" in saver.tasks()[-1][1]

    @pytest.mark.asyncio
    async def test_a_task_that_returned_nothing_still_has_a_write(self):
        async def returns_nothing(state: _State) -> None:
            return None

        saver = _RecordingSaver()

        await _two_steps(saver, returns_nothing).ainvoke({"steps": []}, _CONFIG)

        # The ledger takes a task with no write at all as unfinished, so this marker is what makes it report.
        assert "__no_writes__" in saver.tasks()[-1][1]

    @pytest.mark.asyncio
    async def test_a_task_that_paused_says_so_in_its_writes(self):
        async def pauses(state: _State) -> _State:
            interrupt("May I?")
            return {"steps": ["second"]}

        saver = _RecordingSaver()

        await _two_steps(saver, pauses).ainvoke({"steps": []}, _CONFIG)

        assert saver.tasks()[-1][1] == ("__interrupt__",)
