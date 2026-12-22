# pylint: disable=file-naming-for-tests
"""``record_tool_calls`` end to end: a real ``ToolNode`` run inside the items of a real ``for_each`` graph."""

import asyncio
from typing import Any, Callable, ClassVar
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeCancelledError
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt

from duo_workflow_service.agent_platform.experimental.components import (
    RouterProtocol,
)
from duo_workflow_service.agent_platform.experimental.components.agent.component import (
    AgentComponentBase,
)
from duo_workflow_service.agent_platform.experimental.components.for_each import (
    ERRORS_SUBKEY,
    FAILED_SUBKEY,
    ITEM_ERROR_SUBKEY,
    ITEM_INDEX_CONTEXT_KEY,
    ITEM_TOOL_CALLS_DROPPED_SUBKEY,
    ITEM_TOOL_CALLS_SUBKEY,
    RESULTS_SUBKEY,
    ForEachComponent,
    ForEachConfig,
    TerminalRouter,
)
from duo_workflow_service.agent_platform.experimental.components.for_each import (
    component as for_each_module,
)
from duo_workflow_service.agent_platform.experimental.state import (
    FlowState,
    IOKey,
    IOKeyTemplate,
)
from duo_workflow_service.agent_platform.experimental.state.base import RuntimeIOKey
from duo_workflow_service.agent_platform.utils.exceptions import ModelRefusalError
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node import (
    ToolNode,
)
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tools.toolset import Toolset
from lib.context.tool_call_recorder import (
    MAX_RECORDED_CALLS,
    MAX_RECORDED_VALUE_CHARS,
    ToolCallRecorder,
    tool_call_recorder,
)
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient

_ITEM_KEY = IOKey(target="context", subkeys=["item"])

#: The turns an item's agent takes: each is a batch of tool calls made at once.
Turns = list[list[dict[str, Any]]]


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"{name}-{sorted(args.items())}"}


def _tool(name: str, failing: set[str]) -> Mock:
    tool = Mock(spec=BaseTool)
    tool.name = name

    async def ainvoke(request: dict[str, Any]) -> str:
        # Hand control to the sibling items, so their calls really interleave.
        await asyncio.sleep(0)
        if str(request["args"].get("file_path")) in failing:
            raise RuntimeError("no such file")
        return "content"

    tool.ainvoke = ainvoke
    return tool


def _tool_node(name: str, failing: set[str], history_key: IOKey) -> ToolNode:
    tools = {n: _tool(n, failing) for n in ("read_file", "grep", "edit_file")}
    toolset = Mock(spec=Toolset)
    toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = Mock(side_effect=lambda n: n in tools)
    toolset.__getitem__ = Mock(side_effect=lambda n: tools[n])
    toolset.get = Mock(side_effect=lambda n: tools.get(n))
    toolset.denied_tools = set()
    ui_history = Mock()
    ui_history.pop_state_updates.return_value = {}
    return ToolNode(
        name=f"{name}#tools",
        toolset=toolset,
        ui_history=ui_history,
        conversation_history_key=RuntimeIOKey(
            alias="conversation_history", factory=lambda _: history_key
        ),
        tracker=ToolEventTracker(
            flow_id="flow-1",
            flow_type=GLReportingEventContext.from_workflow_definition(
                "software_development"
            ),
            internal_event_client=Mock(spec=InternalEventsClient),
        ),
    )


async def _take_turn(
    node: ToolNode, history_key: IOKey, history: list[BaseMessage], calls: list[dict]
) -> list[BaseMessage]:
    message = AIMessage(content="", tool_calls=calls)
    state = {
        "status": WorkflowStatusEnum.EXECUTION,
        "conversation_history": history_key.to_nested_dict([*history, message])[
            "conversation_history"
        ],
        "ui_chat_log": [],
        "context": {},
    }
    update = await node.run(state)  # type: ignore[arg-type]
    return history_key.value_from_state(update)


class ToolUsingComponent(AgentComponentBase):
    """A body whose agent takes the scripted turns for its item, through a real ``ToolNode``.

    It is an ``AgentComponentBase`` because ``for_each`` accepts ``record_tool_calls`` for agent components only.
    """

    prompt_id: str = "tool_using"
    toolset: Any = None

    _outputs: ClassVar[tuple[IOKeyTemplate, ...]] = (
        IOKeyTemplate(
            target="context",
            subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "answer"],
        ),
    )
    _allowed_input_targets: ClassVar[tuple[str, ...]] = ("context",)

    #: Item -> the turns its agent takes.
    script: Any = None
    #: Item -> the paths whose read raises.
    failing: Any = None
    #: Items whose agent raises once its turns are done.
    crash_on: Any = None
    crash_with: Exception | None = None
    #: Runs the turns in an inner graph simulating a subagent, without a supervisor.
    as_subagent: bool = False
    #: Caps retained conversation history between turns, simulating compaction.
    history_limit: int | None = None
    #: Pauses after the first turn, in a separate checkpointed node.
    needs_approval: bool = False

    def __entry_hook__(self) -> str:
        return f"{self.name}#agent"

    def attach(self, graph: StateGraph, router: RouterProtocol) -> None:
        out = self._outputs[0].to_iokey(
            {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        )
        history_key = IOKey(
            target="conversation_history", subkeys=[self.name], optional=True
        )

        async def take_turns(item: str, turns: Turns) -> None:
            node = _tool_node(
                self.name, (self.failing or {}).get(item, set()), history_key
            )
            history: list[BaseMessage] = []
            for calls in turns:
                history = await _take_turn(node, history_key, history, calls)
                if self.history_limit is not None:
                    history = history[-self.history_limit :]

        async def run(state: FlowState) -> dict:
            item = str(_ITEM_KEY.value_from_state(state))
            turns = self.script(item)
            if self.needs_approval:
                interrupt("approve remaining calls?")
                turns = turns[1:]
            if self.as_subagent:
                inner: Any = StateGraph(FlowState)

                async def subagent(_state: FlowState) -> dict:
                    await take_turns(item, turns)
                    return {}

                inner.add_node("subagent", subagent)
                inner.set_entry_point("subagent")
                inner.set_finish_point("subagent")
                await inner.compile().ainvoke(state)
            else:
                await take_turns(item, turns)
            if item in (self.crash_on or ()):
                raise self.crash_with or RuntimeError(f"agent for {item} crashed")
            return out.to_nested_dict(f"done {item}")

        if self.needs_approval:

            async def before_approval(state: FlowState) -> dict:
                item = str(_ITEM_KEY.value_from_state(state))
                await take_turns(item, self.script(item)[:1])
                return {}

            after_approval = f"{self.name}#after_approval"
            graph.add_node(self.__entry_hook__(), before_approval)
            graph.add_node(after_approval, run)
            graph.add_edge(self.__entry_hook__(), after_approval)
            graph.add_conditional_edges(after_approval, router.route)
        else:
            graph.add_node(self.__entry_hook__(), run)
            graph.add_conditional_edges(self.__entry_hook__(), router.route)


@pytest.fixture(name="identity")
def identity_fixture(user) -> dict[str, Any]:
    return {
        "flow_id": "flow-1",
        "flow_type": GLReportingEventContext.from_workflow_definition(
            "software_development"
        ),
        "user": user,
    }


async def run_items(
    identity: dict,
    items: list[str],
    script: Callable[[str], Turns],
    record: list[str] | None = None,
    *,
    resume: bool = False,
    **component: Any,
) -> dict:
    """Fan ``ToolUsingComponent`` out over ``items`` and run it end to end."""
    config: dict[str, Any] = {
        "items": "context:discover.files",
        "as": "context:item",
        "max_concurrency": 10,
    }
    if record is not None:
        config["record_tool_calls"] = record
    fanned = ForEachComponent.wrapping(
        ToolUsingComponent(name="review_one", script=script, **component, **identity),
        ForEachConfig.model_validate(config),
    )
    graph = StateGraph(FlowState)
    fanned.attach(graph, TerminalRouter())
    graph.set_entry_point(fanned.__entry_hook__())
    state: FlowState = {
        "status": WorkflowStatusEnum.EXECUTION,
        "conversation_history": {},
        "ui_chat_log": [],
        "context": {"discover": {"files": items}},
        "agent_context_limits": {},
    }
    if not resume:
        return await graph.compile().ainvoke(state, config={"recursion_limit": 25})

    compiled = graph.compile(checkpointer=InMemorySaver())
    run_config: RunnableConfig = {"configurable": {"thread_id": "t-1"}}
    paused = await compiled.ainvoke(state, config=run_config)
    assert [pending.value for pending in paused["__interrupt__"]] == [
        "approve remaining calls?"
    ]
    return await compiled.ainvoke(Command(resume="yes"), config=run_config)


def results(result: dict) -> list[dict]:
    return result["context"]["review_one"][RESULTS_SUBKEY]


def one_read(item: str) -> Turns:
    return [[call("read_file", file_path=item)]]


@pytest.mark.asyncio
class TestRecording:
    async def test_nothing_is_added_when_the_field_is_absent(self, identity):
        result = await run_items(identity, ["a.py", "b.py"], one_read)

        assert results(result) == [{"answer": "done a.py"}, {"answer": "done b.py"}]

    async def test_nothing_is_added_when_the_field_is_empty(self, identity):
        result = await run_items(identity, ["a.py"], one_read, record=[])

        assert results(result) == [{"answer": "done a.py"}]

    async def test_the_calls_of_a_listed_tool_are_published_with_the_item(
        self, identity
    ):
        result = await run_items(identity, ["a.py"], one_read, record=["read_file"])

        assert results(result) == [
            {
                "answer": "done a.py",
                ITEM_TOOL_CALLS_SUBKEY: [
                    {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": True}
                ],
            }
        ]

    async def test_the_index_is_not_published_next_to_the_calls(self, identity):
        result = await run_items(identity, ["a.py"], one_read, record=["read_file"])

        assert ITEM_INDEX_CONTEXT_KEY not in results(result)[0]

    async def test_an_item_that_made_no_listed_call_publishes_an_empty_list(
        self, identity
    ):
        result = await run_items(
            identity,
            ["a.py"],
            lambda _: [[call("grep", search_directory="src")]],
            record=["read_file"],
        )

        assert results(result)[0][ITEM_TOOL_CALLS_SUBKEY] == []

    async def test_only_listed_tools_are_recorded(self, identity):
        result = await run_items(
            identity,
            ["a.py"],
            lambda item: [
                [
                    call("read_file", file_path=item),
                    call("grep", search_directory="src"),
                    call("edit_file", file_path=item),
                ]
            ],
            record=["read_file", "grep"],
        )

        assert [c["tool"] for c in results(result)[0][ITEM_TOOL_CALLS_SUBKEY]] == [
            "read_file",
            "grep",
        ]

    async def test_a_listed_tool_without_a_kept_argument_is_recorded_without_args(
        self, identity
    ):
        result = await run_items(
            identity,
            ["a.py"],
            lambda _: [[call("read_file")]],
            record=["read_file"],
        )

        assert results(result)[0][ITEM_TOOL_CALLS_SUBKEY] == [
            {"tool": "read_file", "args": {}, "ok": True}
        ]

    async def test_a_failing_tool_call_is_recorded_not_ok(self, identity):
        result = await run_items(
            identity,
            ["a.py", "b.py"],
            one_read,
            record=["read_file"],
            failing={"a.py": {"a.py"}},
        )

        assert results(result)[0][ITEM_TOOL_CALLS_SUBKEY][0]["ok"] is False
        assert results(result)[1][ITEM_TOOL_CALLS_SUBKEY][0]["ok"] is True

    async def test_calls_of_a_parallel_batch_keep_call_order_whatever_finishes_first(
        self, identity
    ):
        paths = [f"f{n}.py" for n in range(8)]
        result = await run_items(
            identity,
            ["a"],
            lambda _: [[call("read_file", file_path=p) for p in paths]],
            record=["read_file"],
        )

        recorded = results(result)[0][ITEM_TOOL_CALLS_SUBKEY]
        assert [c["args"]["file_path"] for c in recorded] == paths

    @pytest.mark.parametrize("crash_on", [None, {"a"}], ids=["success", "failure"])
    async def test_a_long_value_is_cut_and_dropped_calls_are_counted(
        self, identity, crash_on
    ):
        long_path = "x" * (MAX_RECORDED_VALUE_CHARS + 100)
        paths = [long_path] + [f"f{n}.py" for n in range(MAX_RECORDED_CALLS + 50)]
        result = await run_items(
            identity,
            ["a", "b"],
            lambda item: (
                [[call("read_file", file_path=p) for p in paths]]
                if item == "a"
                else one_read(item)
            ),
            record=["read_file"],
            crash_on=crash_on,
        )

        capped, uncapped = results(result)
        assert capped[ITEM_TOOL_CALLS_DROPPED_SUBKEY] == len(paths) - MAX_RECORDED_CALLS
        assert (ITEM_ERROR_SUBKEY in capped) == (crash_on is not None)
        assert ITEM_TOOL_CALLS_DROPPED_SUBKEY not in uncapped
        recorded = capped[ITEM_TOOL_CALLS_SUBKEY]
        assert len(recorded) == MAX_RECORDED_CALLS
        assert recorded[0]["args"]["file_path"] == "x" * MAX_RECORDED_VALUE_CHARS
        assert recorded[1]["args"]["file_path"] == "f0.py"


@pytest.mark.asyncio
class TestConcurrentItems:
    async def test_each_item_gets_only_its_own_calls(self, identity):
        items = [f"item{n}.py" for n in range(6)]
        result = await run_items(
            identity,
            items,
            lambda item: [
                [call("read_file", file_path=item)],
                [call("read_file", file_path=f"{item}.again")],
            ],
            record=["read_file"],
        )

        for item, entry in zip(items, results(result)):
            assert [c["args"]["file_path"] for c in entry[ITEM_TOOL_CALLS_SUBKEY]] == [
                item,
                f"{item}.again",
            ]

    async def test_truncating_history_inside_an_item_does_not_drop_calls(
        self, identity
    ):
        result = await run_items(
            identity,
            ["a", "b"],
            lambda item: [
                [call("read_file", file_path=f"{item}{n}")] for n in range(15)
            ],
            record=["read_file"],
            history_limit=10,
        )

        for item, entry in zip(["a", "b"], results(result)):
            assert [c["args"]["file_path"] for c in entry[ITEM_TOOL_CALLS_SUBKEY]] == [
                f"{item}{n}" for n in range(15)
            ]

    async def test_a_simulated_subagent_shares_the_items_recorder(self, identity):
        result = await run_items(
            identity,
            ["a.py", "b.py"],
            one_read,
            record=["read_file"],
            as_subagent=True,
        )

        assert [
            [c["args"]["file_path"] for c in entry[ITEM_TOOL_CALLS_SUBKEY]]
            for entry in results(result)
        ] == [["a.py"], ["b.py"]]


@pytest.mark.asyncio
class TestFailedItems:
    @pytest.mark.parametrize(
        "error",
        [RuntimeError("agent crashed"), ModelRefusalError(internal_detail="refusal")],
        ids=["ordinary-error", "contained-model-refusal"],
    )
    async def test_a_failed_item_keeps_its_partial_list_next_to_the_error(
        self, identity, error
    ):
        result = await run_items(
            identity,
            ["a.py", "b.py"],
            one_read,
            record=["read_file"],
            crash_on={"a.py"},
            crash_with=error,
        )

        failed, succeeded = results(result)
        assert failed[ITEM_ERROR_SUBKEY] == {
            "type": type(error).__name__,
            "message": str(error),
        }
        assert failed[ITEM_TOOL_CALLS_SUBKEY] == [
            {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": True}
        ]
        assert ITEM_ERROR_SUBKEY not in succeeded

    async def test_a_failed_item_still_counts_as_failed_and_lands_in_errors(
        self, identity
    ):
        result = await run_items(
            identity,
            ["a.py", "b.py"],
            one_read,
            record=["read_file"],
            crash_on={"a.py"},
        )

        context = result["context"]["review_one"]
        assert context[FAILED_SUBKEY] == 1
        assert context[ERRORS_SUBKEY] == [
            {"index": 0, "type": "RuntimeError", "message": "agent for a.py crashed"}
        ]

    async def test_a_failed_item_has_no_list_when_the_field_is_absent(self, identity):
        result = await run_items(
            identity, ["a.py", "b.py"], one_read, crash_on={"a.py"}
        )

        assert set(results(result)[0]) == {ITEM_ERROR_SUBKEY}


@pytest.mark.asyncio
class TestApprovalResume:
    async def test_the_record_only_includes_calls_after_resume(self, identity):
        result = await run_items(
            identity,
            ["a.py"],
            lambda item: [
                [call("read_file", file_path=item)],
                [call("read_file", file_path=f"{item}.after")],
            ],
            record=["read_file"],
            needs_approval=True,
            resume=True,
        )

        assert results(result) == [
            {
                "answer": "done a.py",
                ITEM_TOOL_CALLS_SUBKEY: [
                    {
                        "tool": "read_file",
                        "args": {"file_path": "a.py.after"},
                        "ok": True,
                    }
                ],
            }
        ]


@pytest.mark.asyncio
class TestTheRecorderIsScopedToTheItem:
    @pytest.mark.parametrize("crash_on", [None, {"a.py"}], ids=["success", "failure"])
    async def test_it_is_reset_when_the_item_finishes(self, identity, crash_on):
        with patch.object(
            for_each_module, "tool_call_recorder", wraps=tool_call_recorder
        ) as spy:
            await run_items(
                identity,
                ["a.py", "b.py"],
                one_read,
                record=["read_file"],
                crash_on=crash_on,
            )

        assert spy.reset.call_count == 2

    async def test_it_is_reset_after_cancellation(self, identity):
        async def cancel(_self, _unit, _state, _config):
            assert isinstance(tool_call_recorder.get(), ToolCallRecorder)
            raise asyncio.CancelledError

        with (
            patch.object(
                for_each_module, "tool_call_recorder", wraps=tool_call_recorder
            ) as spy,
            patch.object(ForEachComponent, "_invoke_unit", cancel),
            pytest.raises(NodeCancelledError) as error,
        ):
            await run_items(identity, ["a.py"], one_read, record=["read_file"])

        assert isinstance(error.value.__cause__, asyncio.CancelledError)
        spy.reset.assert_called_once()
