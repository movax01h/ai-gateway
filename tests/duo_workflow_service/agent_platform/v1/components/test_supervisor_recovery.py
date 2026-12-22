# The file spans both supervisors, so it has no single source file to be named after.
# pylint: disable=file-naming-for-tests
from typing import Any, Callable, Optional, Type
from unittest.mock import Mock

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.core.inbox import (
    Message,
    Recovery,
    RunInbox,
    TextPart,
    User,
)
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.component import (
    SupervisorAgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.supervisor_v2.component import (
    SupervisorAgentComponentV2,
)
from duo_workflow_service.agent_platform.v1.components.supervisor_v2.delegate_task import (
    DelegateTask,
)
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.toolset import Toolset
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient

_SUPERVISORS = {
    "sequential": SupervisorAgentComponent,
    "parallel": SupervisorAgentComponentV2,
}
_THE_MESSAGE = "use bar, not foo"
_CONFIG = {"configurable": {"thread_id": "t"}}
_FIRST_TURN = {
    "status": WorkflowStatusEnum.EXECUTION,
    "conversation_history": {},
    "ui_chat_log": [],
    "context": {"goal": "Ship the feature", "inputs": {}},
    "agent_context_limits": {},
}

Script = Callable[[list[BaseMessage]], AIMessage]


def _reads_the_message(history: list[BaseMessage]) -> AIMessage:
    if any(isinstance(m, HumanMessage) and _THE_MESSAGE in m.text for m in history):
        return AIMessage(content="I read the message.")
    return AIMessage(content="the first answer")


class _Prompt:
    """A prompt whose model answers from a script, so the real components run with nothing else faked."""

    binds_web_search = False
    # Any `message` block: an agent claims only what its prompt can render.
    message_tpl = Mock()

    def __init__(self, name: str, calls: list[str], script: Script):
        self._name = name
        self._calls = calls
        self._script = script
        self.model = Mock(model_name="claude-3-sonnet")

    async def render_message(self, variables):
        return HumanMessage(content=variables["inbound_messages"].text)

    async def ainvoke(self, input, config=None, operation_type=None):
        self._calls.append(self._name)
        return self._script(input.get("history") or [])


class _NoteInput(BaseModel):
    body: str


class _CreateIssueNote(DuoBaseTool):
    """A tool that needs approval, and counts how often it runs."""

    name: str = "create_issue_note"
    description: str = "Post a comment on an issue."
    args_schema: Type[BaseModel] = _NoteInput
    ran: int = 0

    async def _execute(self, body: str) -> str:
        self.ran += 1
        return "posted"

    def format_display_message(self, args: Any, _tool_response: Any = None) -> str:
        return "Post a comment"


def _the_inbox_of_a_recovery() -> RunInbox:
    """The inbox as the engine fills it for a recovery: the user's message, and the ``Recovery`` beside it."""
    inbox = RunInbox()
    inbox.put(
        Message(
            id="use-bar",
            content=(TextPart(type="text", text=_THE_MESSAGE),),
            sender=User(),
        )
    )
    inbox.put(Recovery(id="recover-1"))
    return inbox


# What the engine continues the tip with when it recovers a turn.
_RECOVER: Command[Any] = Command(
    update={"status": "recovery", "context": {"inputs": {}}}
)


@pytest.fixture(name="calls")
def calls_fixture() -> list[str]:
    return []


@pytest.fixture(name="build")
def build_fixture(calls) -> Callable[..., CompiledStateGraph]:
    def build(
        kind: str,
        *,
        scripts: Optional[dict[str, Script]] = None,
        developer_tool: Optional[DuoBaseTool] = None,
    ):
        """Build a real supervisor of `kind` with a real `developer` subagent.

        Each agent answers with its script in `scripts`, or reads the message by default. With `developer_tool`, the
        developer has that one tool and needs approval to run it.
        """
        scripts = scripts or {}
        prompts = Mock(spec=LocalPromptRegistry)
        prompts.get_on_behalf.side_effect = lambda _user, prompt_id, *_a, **_k: _Prompt(
            prompt_id, calls, scripts.get(prompt_id, _reads_the_message)
        )
        prompts.get_required_variables.return_value = set()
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
            "prompt_registry": prompts,
            "internal_event_client": Mock(spec=InternalEventsClient),
            "schema_registry": Mock(spec=BaseResponseSchemaRegistry),
            "toolset": toolset,
        }
        developer_fields: dict[str, Any] = {**fields}
        if developer_tool is not None:
            developer_fields |= {
                "toolset": Toolset(
                    pre_approved=set(), all_tools={developer_tool.name: developer_tool}
                ),
                "require_tool_approval": True,
                "allow_agent_to_request_user": True,
            }
        developer = AgentComponent(
            name="developer",
            description="The developer.",
            prompt_id="developer",
            **developer_fields,
        )
        supervisor = _SUPERVISORS[kind](
            **fields,
            name="supervisor",
            prompt_id="supervisor",
            subagents=[{"name": "developer"}],
            subagent_components={"developer": developer},
        )
        router = Mock()
        router.route.return_value = END
        graph = StateGraph(FlowState, context_schema=RunInbox)
        supervisor.attach(graph, router)
        graph.set_entry_point(supervisor.__entry_hook__())

        return graph.compile(checkpointer=InMemorySaver())

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _SUPERVISORS)
async def test_a_supervisor_stopped_before_its_final_response_reads_the_message_once(
    build, calls, kind
):
    """The agent answered and the turn stopped on its way to the final response, then a message arrived.

    A real supervisor, a real subagent and a real checkpointer: only the model is scripted. Finishing would end the turn
    with the message unread, so the final response goes back to the agent, which reads it.
    """
    graph = build(kind)
    await graph.ainvoke(
        _FIRST_TURN,
        _CONFIG,
        context=RunInbox(),
        interrupt_after=["supervisor#agent"],
    )
    calls.clear()

    result = await graph.ainvoke(_RECOVER, _CONFIG, context=_the_inbox_of_a_recovery())

    # The supervisor's agent is the only thing the model was asked for, and it read the message.
    assert calls == ["supervisor"]
    history = [m.text for m in result["conversation_history"]["supervisor"]]
    assert history[-2:] == [_THE_MESSAGE, "I read the message."]
    assert result["status"] == WorkflowStatusEnum.EXECUTION


@pytest.mark.asyncio
async def test_a_parallel_supervisor_starts_no_subagent_that_stopped_at_its_approval(
    build, calls
):
    """The parallel supervisor's subagent parked at its tool approval, then a message arrived.

    The subagent is a graph of its own, which the dispatch node starts again when the supervisor resumes. That node runs
    on the state its ``Send`` carried, saved before the stop, so it can't read the status. The ``Recovery`` beside the
    message is how it knows, and it starts nothing: the tool never runs, the subagent isn't asked, and the supervisor
    reads the delegation as interrupted and then the message.
    """
    tool = _CreateIssueNote(metadata={})

    def developer(history: list[BaseMessage]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": tool.name, "args": {"body": "foo"}}],
        )

    def supervisor(history: list[BaseMessage]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in history):
            return AIMessage(content="I read the message.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "delegate-developer",
                    "name": DelegateTask.tool_title,
                    "args": {
                        "subagent_name": "developer",
                        "prompt": "Do the developer task",
                        "description": "The developer task",
                    },
                }
            ],
        )

    graph = build(
        "parallel",
        scripts={"supervisor": supervisor, "developer": developer},
        developer_tool=tool,
    )
    await graph.ainvoke(_FIRST_TURN, _CONFIG, context=RunInbox())
    assert len((await graph.aget_state(_CONFIG)).interrupts) == 1
    calls.clear()
    inbox = _the_inbox_of_a_recovery()

    result = await graph.ainvoke(_RECOVER, _CONFIG, context=inbox)

    assert tool.ran == 0
    assert calls == ["supervisor"]
    history = result["conversation_history"]["supervisor"]
    delegation_result = next(m for m in history if isinstance(m, ToolMessage))
    assert "There is no result for this task" in delegation_result.content
    assert history[-1].content == "I read the message."
    # The supervisor's agent claimed the ``Recovery`` with the message, so the recovery is over and nothing is left to
    # stop a later dispatch.
    assert result["status"] == WorkflowStatusEnum.EXECUTION
    assert inbox.peek() == ()
