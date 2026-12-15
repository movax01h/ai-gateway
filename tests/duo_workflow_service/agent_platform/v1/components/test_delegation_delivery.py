# The file spans both supervisors and their subagent's agent, so it has no single source file to be named after.
# pylint: disable=file-naming-for-tests
from itertools import count
from typing import Any, Callable, Optional, Type
from unittest.mock import Mock

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import Command
from pydantic import BaseModel
from structlog.testing import capture_logs

from ai_gateway.prompts import Prompt
from ai_gateway.prompts.config import ModelClassProvider
from ai_gateway.prompts.config.base import PromptConfig
from ai_gateway.prompts.config.template import Template
from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.core.inbox import (
    InvalidInput,
    Recovery,
    Reply,
    RunInbox,
    answers_to,
    waiting_questions,
)
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.component import (
    SupervisorAgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.delegate_task import (
    DelegateTask,
)
from duo_workflow_service.agent_platform.v1.components.supervisor_v2.component import (
    SupervisorAgentComponentV2,
)
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.toolset import Toolset
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient
from tests.duo_workflow_service.checkpointer.in_memory_rails import (
    GraphQLTipRails,
    InMemoryRails,
    SaverFactory,
    gitlab_savers,
    memory_savers,
)

_SUPERVISORS = {
    "sequential": SupervisorAgentComponent,
    "parallel": SupervisorAgentComponentV2,
}
_CONFIG: RunnableConfig = {"configurable": {"thread_id": "t"}}
_FIRST_TURN = {
    "status": WorkflowStatusEnum.EXECUTION,
    "conversation_history": {},
    "ui_chat_log": [],
    "context": {"goal": "Ship the feature", "inputs": {}},
    "agent_context_limits": {},
}
# A prompt in the format a flow version on the chat engine declares, and one in the format before it.
_RENDERS_MESSAGES = {
    "template": Template(
        system="You develop.",
        message="<task>{{ inbound_messages.text }}</task>",
    )
}
_OLD_FORMAT = {"prompt_template": {"system": "You develop.", "user": "{{ goal }}"}}
_SUBSESSION = "supervisor__developer__1"

Script = Callable[[list[BaseMessage]], AIMessage]


class _ScriptedModel(FakeMessagesListChatModel):
    """A model that answers from a script, so the real prompt renders with nothing else faked."""

    script: Any

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": "fake-model"}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.script(messages))])


class _NoteInput(BaseModel):
    body: str


class _CreateIssueNote(DuoBaseTool):
    """A tool that needs approval."""

    name: str = "create_issue_note"
    description: str = "Post a comment on an issue."
    args_schema: Type[BaseModel] = _NoteInput

    async def _execute(self, body: str) -> str:
        return "posted"

    def format_display_message(self, args: Any, _tool_response: Any = None) -> str:
        return "Post a comment"


def _delegates(history: list[BaseMessage], *prompts: str) -> AIMessage:
    """The supervisor's model: one delegation for each of `prompts`, the second onwards to subsession 1 again."""
    answered = sum(isinstance(message, ToolMessage) for message in history)
    if answered >= len(prompts):
        return AIMessage(content="All done.")
    args: dict[str, Any] = {
        "subagent_name": "developer",
        "description": "The developer task",
        "prompt": prompts[answered],
    }
    if answered:
        args["subsession_id"] = 1

    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"delegate-{answered}",
                "name": DelegateTask.tool_title,
                "args": args,
            }
        ],
    )


def _delegates_at_once(history: list[BaseMessage], *prompts: str) -> AIMessage:
    """The parallel supervisor's model: every one of `prompts` delegated in one turn, each to a run of its own."""
    if any(isinstance(message, ToolMessage) for message in history):
        return AIMessage(content="All done.")

    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"delegate-{index}",
                "name": DelegateTask.tool_title,
                "args": {
                    "subagent_name": "developer",
                    "description": "The developer task",
                    "prompt": prompt,
                },
            }
            for index, prompt in enumerate(prompts)
        ],
    )


def _outcome(result: dict[str, Any]) -> Optional[str]:
    """How the delegation to the sequential supervisor's subsession 1 ended, as its final response wrote it."""
    return result["context"]["supervisor"]["developer"]["1"].get("outcome")


def _texts(history: list[BaseMessage]) -> list[str]:
    """What a model call reads from the user's side of its history."""
    return [message.text for message in history if isinstance(message, HumanMessage)]


class _Flow:
    """One graph over several requests, each on a saver and an inbox of its own, as each request to the service is."""

    def __init__(self, graph: Any, savers: SaverFactory) -> None:
        self._graph = graph
        self._savers = savers
        self.claimed: list[list[str]] = []
        """The IDs of the messages each claim of the developer's took from a run's inbox, in the order of the claims."""
        self.left_pending: list[str] = []
        """The IDs of the messages the last request left in its inbox, which nothing claimed."""

    async def request(
        self, graph_input: Any, *inbox_items: Any, stop_before: Optional[str] = None
    ) -> dict[str, Any]:
        """Run one request with `inbox_items` in the run's inbox, stopping before the node `stop_before` names."""
        inbox = RunInbox()
        for item in inbox_items:
            inbox.put(item)

        with capture_logs() as logs:
            try:
                checkpointer = await self._savers()
                return await self._graph.compile(checkpointer=checkpointer).ainvoke(
                    graph_input,
                    _CONFIG,
                    context=inbox,
                    interrupt_before=[stop_before] if stop_before else None,
                )
            finally:
                self.claimed += [
                    log["message_ids"]
                    for log in logs
                    if log["event"] == "Claimed messages from the run's inbox"
                    and log["agent"] == "developer#agent"
                ]
                self.left_pending = [message.id for message in inbox.peek()]

    async def answers(self, reply: Reply) -> tuple[Any, ...]:
        """The answers `reply` makes to the questions the run waits on."""
        waiting = await waiting_questions(
            self._graph.compile(checkpointer=await self._savers()), _CONFIG
        )
        answers = answers_to(reply, waiting)
        assert not isinstance(answers, InvalidInput)

        return answers


@pytest.fixture(
    name="savers",
    params=[
        memory_savers,
        lambda: gitlab_savers(InMemoryRails()),
        lambda: gitlab_savers(GraphQLTipRails()),
    ],
    ids=[
        "every write stored",
        "GitLab, tip read over REST",
        "GitLab, tip from the workflow config",
    ],
)
def savers_fixture(request: pytest.FixtureRequest) -> SaverFactory:
    """The checkpointer of each request: LangGraph's own, and GitLab's, which stores no output of a finished task."""
    return request.param()


@pytest.fixture(name="reads")
def reads_fixture() -> list[list[str]]:
    """What each call to the developer's model read from the user's side, in the order of the calls."""
    return []


@pytest.fixture(name="build")
def build_fixture(reads, savers) -> Callable[..., _Flow]:
    def build(
        *prompts: str,
        kind: str = "sequential",
        at_once: bool = False,
        developer: Optional[Script] = None,
        developer_prompt: Optional[dict[str, Any]] = None,
        developer_tool: Optional[DuoBaseTool] = None,
    ):
        """Build a real supervisor of `kind` that delegates each of `prompts` to a real `developer` subagent.

        Both prompts are real, and only their models are scripted. The supervisor delegates one prompt a turn, or with
        `at_once` all of them in its first. The developer answers with `developer`, or plainly by default. With
        `developer_tool` it has that one tool and needs approval to run it.
        """
        delegates = _delegates_at_once if at_once else _delegates

        def developer_model(history: list[BaseMessage]) -> AIMessage:
            reads.append(_texts(history))
            return (developer or (lambda _: AIMessage(content="Done.")))(history)

        scripts: dict[str, tuple[dict[str, Any], Script]] = {
            "supervisor": (
                {"template": Template(system="You supervise.")},
                lambda history: delegates(history, *prompts),
            ),
            "developer": (developer_prompt or _RENDERS_MESSAGES, developer_model),
        }

        def prompt(_user, prompt_id, *_args, **_kwargs) -> Prompt:
            template, script = scripts[prompt_id]
            model = _ScriptedModel(responses=[], script=script)

            return Prompt(
                model_provider=ModelClassProvider.ANTHROPIC,
                model_factory=lambda **_: model,  # type: ignore[arg-type]
                config=PromptConfig(
                    name=prompt_id, unit_primitive="duo_agent_platform", **template
                ),
            )

        prompts_registry = Mock(spec=LocalPromptRegistry)
        prompts_registry.get_on_behalf.side_effect = prompt
        prompts_registry.get_required_variables.return_value = set()
        toolset = Mock(spec=Toolset)
        toolset.__contains__ = Mock(return_value=False)
        toolset.bindable = []
        toolset.denied_tools = set()
        fields: dict[str, Any] = {
            "flow_id": "1",
            "flow_type": GLReportingEventContext.from_workflow_definition(
                "software_development"
            ),
            "user": CloudConnectorUser(
                authenticated=True,
                claims=UserClaims(scopes=["duo_workflow_execute_workflow"]),
            ),
            "inputs": [],
            "prompt_registry": prompts_registry,
            "internal_event_client": Mock(spec=InternalEventsClient),
            "schema_registry": Mock(spec=BaseResponseSchemaRegistry),
            "toolset": toolset,
        }
        # The goal is an agent's default input, and the one a prompt on the old format reads its task from.
        developer_fields: dict[str, Any] = {**fields, "inputs": ["context:goal"]}
        if developer_tool is not None:
            developer_fields |= {
                "toolset": Toolset(
                    pre_approved=set(), all_tools={developer_tool.name: developer_tool}
                ),
                "require_tool_approval": True,
                "allow_agent_to_request_user": True,
            }
        supervisor_fields: dict[str, Any] = {
            **fields,
            "subagents": [{"name": "developer"}],
            "subagent_components": {
                "developer": AgentComponent(
                    name="developer",
                    description="The developer.",
                    prompt_id="developer",
                    **developer_fields,
                )
            },
        }
        supervisor = _SUPERVISORS[kind](
            name="supervisor", prompt_id="supervisor", **supervisor_fields
        )
        router = Mock()
        router.route.return_value = END
        graph: Any = StateGraph(FlowState, context_schema=RunInbox)
        supervisor.attach(graph, router)
        graph.set_entry_point(supervisor.__entry_hook__())

        return _Flow(graph, savers)

    return build


def _asks_to_post_once(history: list[BaseMessage]) -> AIMessage:
    """The developer's model: asks for its tool, then answers once the tool has a result."""
    if any(isinstance(message, ToolMessage) for message in history):
        return AIMessage(content="Done.")

    return AIMessage(
        content="",
        tool_calls=[
            {"id": "call-1", "name": "create_issue_note", "args": {"body": "foo"}}
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _SUPERVISORS)
async def test_a_delegation_reaches_the_subagent_through_its_message_block(
    build, reads, kind
):
    """The delegation reaches the subagent through the run's inbox.

    A real supervisor, a real subagent, real prompts and a real checkpointer: only the models are scripted. The render
    goes through the `message` block of the subagent's prompt.
    """
    flow = build("Do the developer task", kind=kind)

    result = await flow.request(_FIRST_TURN)

    assert reads == [["<task>Do the developer task</task>"]]
    # The task came from the inbox, under its call's ID, and not from the goal.
    assert flow.claimed == [["delegate-0"]]
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_nothing_is_stored_for_a_delegation_but_how_it_ended(build):
    """The sequential supervisor's state holds the goal it always stored, and the outcome its subagent wrote."""
    flow = build("Do the developer task")

    result = await flow.request(_FIRST_TURN)

    assert result["context"][_SUBSESSION] == {"goal": "Do the developer task"}
    # Where the subagent writes: its answer and its loop's count as before, and how the delegation ended.
    assert result["context"]["supervisor"]["developer"]["1"] == {
        "cycle_count": 1,
        "final_answer": "Done.",
        "outcome": "answered",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _SUPERVISORS)
async def test_a_subagent_that_paused_for_approval_reads_its_delegation_once(
    build, reads, kind
):
    """The subagent stops at its tool approval, and the reply to it comes with the next request.

    The agent rendered the delegation into its history, so the steps after the reply are its own loop: they need nothing
    to claim, and the next request's empty inbox doesn't hand the delegation back as undelivered. The parallel
    supervisor's dispatch node runs again for the reply, and the node that put the delegation in the inbox doesn't: the
    subagent's run goes on from its own checkpoint, with nothing new to claim.
    """
    flow = build(
        "Do the developer task",
        kind=kind,
        developer=_asks_to_post_once,
        developer_tool=_CreateIssueNote(metadata={}),
    )
    await flow.request(_FIRST_TURN)

    result = await flow.request(None, *await flow.answers(Reply(choice="approve")))

    assert reads == [["<task>Do the developer task</task>"]] * 2
    assert flow.claimed == [["delegate-0"]]
    # The second call went on from the tool's result: one that started over would stop at the approval again.
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_resumed_subsession_reads_its_new_delegation_through_the_message_block(
    build, reads
):
    """The supervisor delegates to the same subsession again.

    The first delegation's outcome tells the agent that a new one starts. The second delegation is claimed and rendered
    like the first, and nothing appends it to the history as a plain message beside that.
    """
    flow = build("Do the developer task", "Now do part two")

    result = await flow.request(_FIRST_TURN)

    assert reads == [
        ["<task>Do the developer task</task>"],
        ["<task>Do the developer task</task>", "<task>Now do part two</task>"],
    ]
    assert _outcome(result) == "answered"


def _fails_on_call(*numbers: int) -> Script:
    """The developer's model: each of its calls in `numbers` fails, and every other call answers."""
    calls = count(1)

    def developer(_history: list[BaseMessage]) -> AIMessage:
        if next(calls) in numbers:
            raise RuntimeError("the model call failed")
        return AIMessage(content="Done.")

    return developer


def _handed_back(result: dict[str, Any]) -> list[str]:
    """What the supervisor's model read as the result of each delegation, in order."""
    return [
        message.text
        for message in result["conversation_history"]["supervisor"]
        if isinstance(message, ToolMessage)
    ]


@pytest.mark.asyncio
async def test_a_first_delegation_lost_with_its_run_is_read_from_the_goal(build, reads):
    """The subagent's first model call fails, so the run stops before the agent stores the render.

    The run's inbox isn't stored, so the request that continues the turn has nothing for the subagent to claim. A new
    subsession's task is also its goal, which is stored, so the agent renders that through its `message` block and the
    supervisor doesn't have to delegate again.
    """
    flow = build("Do the developer task", developer=_fails_on_call(1))
    with pytest.raises(RuntimeError):
        await flow.request(_FIRST_TURN)

    result = await flow.request(None)

    assert reads == [["<task>Do the developer task</task>"]] * 2
    # Only the first request had the message to claim, so the second read is the goal.
    assert flow.claimed == [["delegate-0"]]
    # One delegation, and it came back with its result.
    (handed_back,) = _handed_back(result)
    assert "<status>completed</status>" in handed_back
    assert _outcome(result) == "answered"
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_later_delegation_lost_with_its_run_is_handed_back_undelivered_and_made_again(
    build, reads
):
    """The model call of a resumed subsession fails, so the run stops before the agent stores the render.

    The request that continues the turn has nothing for the subagent to claim, and only a new subsession's task is
    stored as its goal. The delegation starts, so the agent doesn't call the model with no task: it hands the delegation
    back as undelivered, and the supervisor delegates again to the same subsession.
    """
    flow = build(
        "Do the developer task",
        "Now do part two",
        "Now do part two",
        developer=_fails_on_call(2),
    )
    with pytest.raises(RuntimeError):
        await flow.request(_FIRST_TURN)

    result = await flow.request(None)

    # The model was never called without its task: the failed call, then the call after the supervisor delegated again.
    assert (
        reads[1:]
        == [["<task>Do the developer task</task>", "<task>Now do part two</task>"]] * 2
    )
    assert "never received its task" in _handed_back(result)[1]
    assert _outcome(result) == "answered"
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_goal_whose_delegation_was_recovered_isnt_read_for_the_next_one(
    build, reads
):
    """A new subsession's first model call fails and the turn is recovered, then the next delegation is lost too.

    The subsession still has no history, and its goal still holds the task the recovery ended. The delegation that
    starts is another one, so the agent hands it back as undelivered instead of reading the goal.
    """
    flow = build(
        "Do the developer task",
        "Do something else",
        "Do something else",
        developer=_fails_on_call(1, 2),
    )
    with pytest.raises(RuntimeError):
        await flow.request(_FIRST_TURN)
    with pytest.raises(RuntimeError):
        await flow.request(
            Command(update={"status": "recovery"}), Recovery(id="recover-1")
        )

    result = await flow.request(None)

    assert reads == [
        ["<task>Do the developer task</task>"],
        ["<task>Do something else</task>"],
        ["<task>Do something else</task>"],
    ]
    assert "never received its task" in _handed_back(result)[1]
    assert _outcome(result) == "answered"


@pytest.mark.asyncio
async def test_a_delegation_a_recovered_turn_left_unread_gives_way_to_the_next_one(
    build, reads
):
    """The model call of a resumed subsession fails, and the turn is recovered instead of continued.

    A recovery doesn't go back into the subagent: its final response writes the delegation off as interrupted, and the
    supervisor delegates again. The delegation the subagent never read went with the run, so it reads only the new one.
    """
    flow = build(
        "Do the developer task",
        "Now do part two",
        "Do part two again",
        developer=_fails_on_call(2),
    )
    with pytest.raises(RuntimeError):
        await flow.request(_FIRST_TURN)

    result = await flow.request(
        Command(update={"status": "recovery"}), Recovery(id="recover-1")
    )

    assert reads[-1] == [
        "<task>Do the developer task</task>",
        "<task>Do part two again</task>",
    ]
    assert _outcome(result) == "answered"
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_delegation_a_recovery_abandoned_isnt_read_with_the_next_one(
    build, reads
):
    """The turn stops before the delegation node ran, and is recovered.

    The recovering run enters at the delegation node and the subagent steps aside, so nothing claims that delegation.
    The supervisor delegates again in the same run, and the subagent reads only the new one.
    """
    flow = build("Do the developer task", "Do something else")
    await flow.request(_FIRST_TURN, stop_before="supervisor#delegation")

    await flow.request(Command(update={"status": "recovery"}), Recovery(id="recover-1"))

    assert reads == [["<task>Do something else</task>"]]


@pytest.mark.asyncio
async def test_a_subagent_on_the_old_prompt_format_is_delegated_to_as_before(
    build, reads
):
    """Its prompt has no `message` block, so nothing is put in the inbox for it, and it requires nothing to claim.

    It reads a new subsession's task from its goal, and a resumed subsession's from the message appended to its history.
    """
    flow = build(
        "Do the developer task", "Now do part two", developer_prompt=_OLD_FORMAT
    )

    result = await flow.request(_FIRST_TURN)

    assert reads == [
        ["Do the developer task"],
        ["Do the developer task", "Now do part two"],
    ]
    assert result["context"][_SUBSESSION] == {"goal": "Do the developer task"}
    assert _outcome(result) is None


@pytest.mark.asyncio
async def test_runs_dispatched_together_each_read_a_delegation_of_their_own(
    build, reads
):
    """The parallel supervisor delegates twice to one subagent in a single turn.

    Each message is addressed to the run its call dispatches, so each agent claims and renders its own.
    """
    flow = build("Do task A", "Do task B", kind="parallel", at_once=True)

    result = await flow.request(_FIRST_TURN)

    assert sorted(reads) == [["<task>Do task A</task>"], ["<task>Do task B</task>"]]
    assert sorted(flow.claimed) == [["delegate-0"], ["delegate-1"]]
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_dispatched_delegation_lost_with_its_run_is_read_from_the_goal(
    build, reads
):
    """A dispatched subagent's model call fails in a way that ends the whole run, before the agent stores the render.

    The dispatch node runs again for the request that continues the turn, and the node that put the delegation in the
    inbox doesn't, so the subagent has nothing to claim. Every dispatched run is one delegation with its task as its
    goal, so the agent renders that through its `message` block.
    """
    failures = iter([InvalidRequestException("the request was refused")])

    def developer(_history: list[BaseMessage]) -> AIMessage:
        if failure := next(failures, None):
            raise failure
        return AIMessage(content="Done.")

    flow = build("Do the developer task", kind="parallel", developer=developer)
    with pytest.raises(InvalidRequestException):
        await flow.request(_FIRST_TURN)

    result = await flow.request(None)

    assert reads == [["<task>Do the developer task</task>"]] * 2
    # Only the first request had the message to claim, so the second read is the goal.
    assert flow.claimed == [["delegate-0"]]
    assert "Done." in _handed_back(result)[0]
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_run_dispatched_after_a_recovered_turn_reads_only_its_own_delegation(
    build, reads
):
    """A dispatched subagent stops at its tool approval, and the turn is recovered instead of answered.

    A recovery starts no subagent: the supervisor reads that delegation as one with no result and delegates again. The
    new run claims at an address of its own, so it reads nothing of the delegation the stopped run was given.
    """
    asked = iter([True])

    def developer(history: list[BaseMessage]) -> AIMessage:
        if next(asked, False):
            return _asks_to_post_once(history)
        return AIMessage(content="Done.")

    flow = build(
        "Do the developer task",
        "Do it again",
        kind="parallel",
        developer=developer,
        developer_tool=_CreateIssueNote(metadata={}),
    )
    await flow.request(_FIRST_TURN)

    result = await flow.request(
        Command(update={"status": "recovery"}), Recovery(id="recover-1")
    )

    assert reads == [
        ["<task>Do the developer task</task>"],
        ["<task>Do it again</task>"],
    ]
    assert flow.claimed == [["delegate-0"], ["delegate-1"]]
    assert result["conversation_history"]["supervisor"][-1].text == "All done."


@pytest.mark.asyncio
async def test_a_dispatched_subagent_on_the_old_prompt_format_reads_its_task_from_its_goal(
    build, reads
):
    """Its prompt has no `message` block, so nothing is put in the inbox for it and its dispatch carries the goal."""
    flow = build("Do the developer task", kind="parallel", developer_prompt=_OLD_FORMAT)

    await flow.request(_FIRST_TURN)

    assert reads == [["Do the developer task"]]
    assert flow.left_pending == []


@pytest.mark.asyncio
async def test_a_run_that_finished_while_its_sibling_waited_is_not_asked_again(
    build, reads
):
    """Two runs are dispatched together: one finishes, and the other stops at its tool approval.

    GitLab's saver stores no output of a finished task, so the reply dispatches the finished run again, with an inbox
    that holds no delegation. That run goes on from its own checkpoint, which is at its end: its agent isn't entered
    with nothing to claim, its model isn't asked again, and its answer still reaches the supervisor.
    """

    def developer(history: list[BaseMessage]) -> AIMessage:
        if "task A" in _texts(history)[0]:
            return _asks_to_post_once(history)
        return AIMessage(content="B is done.")

    flow = build(
        "Do task A",
        "Do task B",
        kind="parallel",
        at_once=True,
        developer=developer,
        developer_tool=_CreateIssueNote(metadata={}),
    )
    await flow.request(_FIRST_TURN)

    result = await flow.request(None, *await flow.answers(Reply(choice="approve")))

    assert sorted(reads[:2]) == [["<task>Do task A</task>"], ["<task>Do task B</task>"]]
    # Only the run that waited is asked again, and it reads its task once.
    assert reads[2:] == [["<task>Do task A</task>"]]
    # The reply's request delivered nothing: each run claimed its delegation once, in the first.
    assert sorted(flow.claimed) == [["delegate-0"], ["delegate-1"]]
    assert ["B is done." in text for text in _handed_back(result)] == [False, True]
