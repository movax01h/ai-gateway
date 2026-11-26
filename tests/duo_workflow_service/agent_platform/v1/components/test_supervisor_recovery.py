# The file spans both supervisors, so it has no single source file to be named after.
# pylint: disable=file-naming-for-tests
from typing import Any, Callable
from unittest.mock import Mock

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai_gateway.prompts.registry import LocalPromptRegistry
from ai_gateway.response_schemas import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.core.inbox import (
    Message,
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
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tools.toolset import Toolset
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient

_SUPERVISORS = {
    "sequential": SupervisorAgentComponent,
    "parallel": SupervisorAgentComponentV2,
}
_THE_MESSAGE = "use bar, not foo"
_CONFIG = {"configurable": {"thread_id": "t"}}


class _Prompt:
    """A prompt whose model answers from a script, so the real components run with nothing else faked."""

    binds_web_search = False
    # Any `message` block: an agent claims only what its prompt can render.
    message_tpl = Mock()

    def __init__(self, name: str, calls: list[str]):
        self._name = name
        self._calls = calls
        self.model = Mock(model_name="claude-3-sonnet")

    async def render_message(self, variables):
        return HumanMessage(content=variables["inbound_messages"].text)

    async def ainvoke(self, input, config=None):
        self._calls.append(self._name)
        history = input.get("history") or []
        if any(isinstance(m, HumanMessage) and _THE_MESSAGE in m.text for m in history):
            return AIMessage(content="I read the message.")
        return AIMessage(content="the first answer")


@pytest.fixture(name="calls")
def calls_fixture() -> list[str]:
    return []


@pytest.fixture(name="build")
def build_fixture(calls) -> Callable[[str], CompiledStateGraph]:
    def build(kind: str):
        prompts = Mock(spec=LocalPromptRegistry)
        prompts.get_on_behalf.side_effect = lambda _user, prompt_id, *_a, **_k: _Prompt(
            prompt_id, calls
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
        developer = AgentComponent(
            name="developer",
            description="The developer.",
            prompt_id="developer",
            **fields,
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
        {
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": {},
            "ui_chat_log": [],
            "context": {"goal": "Ship the feature", "inputs": {}},
            "agent_context_limits": {},
        },
        _CONFIG,
        context=RunInbox(),
        interrupt_after=["supervisor#agent"],
    )
    calls.clear()
    inbox = RunInbox()
    inbox.put(
        Message(
            id="use-bar",
            content=(TextPart(type="text", text=_THE_MESSAGE),),
            sender=User(),
        )
    )

    result = await graph.ainvoke(
        Command(update={"status": "recovery", "context": {"inputs": {}}}),
        _CONFIG,
        context=inbox,
    )

    # The supervisor's agent is the only thing the model was asked for, and it read the message.
    assert calls == ["supervisor"]
    history = [m.text for m in result["conversation_history"]["supervisor"]]
    assert history[-2:] == [_THE_MESSAGE, "I read the message."]
    assert result["status"] == WorkflowStatusEnum.EXECUTION
