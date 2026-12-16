import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from structlog.testing import capture_logs

from ai_gateway.prompts.config.base import InMemoryPromptConfig
from ai_gateway.prompts.config.template import Template
from contract import contract_pb2
from duo_workflow_service.agent_platform.core.inbox import (
    Claimant,
    InternalDirective,
    Question,
    TaskId,
)
from duo_workflow_service.agent_platform.v1.catalog import WorkspaceAgent
from duo_workflow_service.agent_platform.v1.chat_engine import ChatFlow
from duo_workflow_service.agent_platform.v1.chat_engine.dispatch import (
    LEGACY_SESSION_MESSAGE,
    EntryRejectedException,
)
from duo_workflow_service.agent_platform.v1.chat_engine.graph_builder import (
    ChatGraphBuilder,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes import (
    tool_approval_fetch_node,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node import (
    ToolApprovalFetchNode,
)
from duo_workflow_service.agent_platform.v1.components.base import BaseComponent
from duo_workflow_service.agent_platform.v1.components.supervisor.delegate_task import (
    DelegateTask,
)
from duo_workflow_service.agent_platform.v1.flows.base import Flow
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    FlowConfig,
    PartialFlowConfig,
)
from duo_workflow_service.agent_platform.v1.state import FlowStateKeys
from duo_workflow_service.audit_events.context import audit_collector_context
from duo_workflow_service.audit_events.event_types import (
    SessionEndedEvent,
    UserInputReceivedEvent,
)
from duo_workflow_service.checkpointer.gitlab_workflow import GitLabWorkflow
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.state import MessageTypeEnum, WorkflowStatusEnum
from duo_workflow_service.errors.typing import (
    InvalidRequestException,
    NotifiableAgentException,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.gitlab.mailbox import MAILBOX_CAPABILITY, MailboxListError
from duo_workflow_service.workflows.abstract_workflow import GraphInvocation
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    AdditionalContext,
)
from lib.context import client_capabilities, gitlab_version
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context
from tests.duo_workflow_service.agent_platform.v1.chat_engine.chat_session import (
    ChatRequest,
    ChatSession,
    Killed,
    ScriptedModel,
    tool_after_each_user_message,
    tool_then_done,
)
from tests.duo_workflow_service.agent_platform.v1.chat_engine.template_chat import (
    AGENT,
    RecordingModel,
    chat_graph,
    template_chat_flow,
)
from tests.duo_workflow_service.checkpointer.in_memory_rails import (
    GraphQLTipRails,
    InMemoryRails,
)
from tests.duo_workflow_service.checkpointer.mailbox_rails import (
    DIE_AFTER,
    DIE_BEFORE,
    GraphQLTipMailboxRails,
    MailboxRails,
)

_SESSION = "chat-session-1"
_GRAPH_CONFIG: Any = {"configurable": {"thread_id": _SESSION}}
_FLOW_CHANNELS = {
    "status": None,
    "conversation_history": None,
    "ui_chat_log": None,
    "context": None,
}
_APPROVED = contract_pb2.Approval(approval=contract_pb2.Approval.Approved())
_REJECTED = contract_pb2.Approval(
    rejection=contract_pb2.Approval.Rejected(message="Not that one")
)
_REJECTION = (
    "Tool execution was rejected by user. Do not proceed with this tool call. Consider alternative approaches or"
    " ask the user for guidance."
)
# What LangGraph reads from a session's first input checkpoint: every reducer channel at its default.
_NO_TURN: dict[str, Any] = {
    "conversation_history": {},
    "ui_chat_log": [],
    "context": {},
    "agent_context_limits": {},
}
_EARLIER_TURN = {
    "conversation_history": {"chat_agent": [AIMessage("hello"), AIMessage("answer")]}
}


def _config(template: bool = True) -> FlowConfig:
    """A chat-partial version with one agent, on the `template` format or on the old one."""
    partial_config = PartialFlowConfig(
        version="v1",
        environment="chat-partial",
        components=[{"name": "chat_agent", "type": "AgentComponent", "toolset": []}],
        prompts=[
            InMemoryPromptConfig(
                prompt_id="agent_prompt",
                name="agent_prompt",
                unit_primitives=["duo_agent_platform"],
                # Only the `template` format delivers through an inbox.
                **(
                    {"template": Template(system="instructions")}
                    if template
                    else {"prompt_template": {"system": "a", "user": "{{ goal }}"}}
                ),
            )
        ],
    )
    # The identity the registry loader gives a version from this repository: only those may declare `template`.
    partial_config._config_id = "developer"
    return partial_config.to_config()


def _chat_flow(user, config: Optional[FlowConfig] = None, **kwargs: Any) -> ChatFlow:
    if config is None:
        config = _config()
    factory = partial(ChatFlow, config=config)

    flow = factory(
        workflow_id=_SESSION,
        workflow_metadata={
            "git_url": "https://gitlab.com/test/project",
            "git_sha": "abc",
        },
        workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
        user=user,
        **kwargs,
    )
    # What a run fetches before its graph compiles.
    flow._project = None
    flow._namespace = None
    return flow


def _stand_in_graph(
    *next_nodes: str,
    values: Optional[dict[str, Any]] = None,
    channels: Optional[dict[str, Any]] = None,
    source: Optional[str] = None,
    has_checkpoint: bool = True,
    waiting: Sequence[Question] = (),
) -> Mock:
    """A compiled graph whose tip reads as given, for the classification wiring alone.

    `waiting` are the questions its paused gates ask, one gate each.
    """
    graph = Mock()
    graph.aget_state = AsyncMock(
        return_value=SimpleNamespace(
            next=next_nodes,
            values=values or {},
            config={},
            tasks=tuple(
                SimpleNamespace(
                    result=None,
                    interrupts=(
                        SimpleNamespace(value=question.model_dump(mode="json")),
                    ),
                )
                for question in waiting
            ),
        )
    )
    graph.checkpointer.aget_tuple = AsyncMock(
        return_value=(
            SimpleNamespace(
                checkpoint={"channel_values": channels or _FLOW_CHANNELS},
                metadata={"source": source} if source else {},
            )
            if has_checkpoint
            else None
        )
    )
    return graph


# A recovery that saved a step and ended before its agent claimed the message.
_RECOVERING_TIP = _stand_in_graph(
    "chat_agent#agent",
    values=_EARLIER_TURN,
    channels={**_FLOW_CHANNELS, "status": WorkflowStatusEnum.RECOVERY.value},
)


@pytest.fixture(name="enter")
def enter_fixture(mock_checkpointer, mock_state_graph):
    """Enter a session through ``AbstractWorkflow.run`` and return what the run handed the graph.

    The graph is a stand-in whose tip reads as the test says, and its components are stand-ins too. A rejected entry
    hands the graph nothing: ``run`` records why in ``last_error`` and returns.
    """
    component = MagicMock(spec=BaseComponent)
    component.name = "chat_agent"
    component.inputs = []  # A real router revalidates the components it joins.
    component.__entry_hook__.return_value = "chat_agent#agent"
    component.max_iterations.return_value = 1
    component.graph_steps.side_effect = lambda added_nodes: added_nodes
    tools_registry = Mock()
    tools_registry.toolset.return_value = []
    tools_registry.mcp_tool_names.return_value = []

    async def enter(
        flow: ChatFlow, graph: Mock, status_event: str, goal: str = "hello"
    ) -> Optional[GraphInvocation]:
        mock_checkpointer.initial_status_event = status_event
        # The run and the entry read the same checkpoints.
        mock_checkpointer.aget_tuple = graph.checkpointer.aget_tuple
        compiled = mock_state_graph.compile.return_value
        compiled.aget_state = graph.aget_state
        compiled.checkpointer = mock_checkpointer

        await flow.run(goal)

        if not compiled.astream.called:
            return None
        streamed = compiled.astream.call_args.kwargs
        return GraphInvocation(
            streamed["input"], streamed["config"], streamed.get("context")
        )

    with (
        patch(
            "duo_workflow_service.agent_platform.v1.flows.graph_builder.load_component_class",
            return_value=MagicMock(return_value=component),
        ),
        patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
            AsyncMock(return_value=tools_registry),
        ),
    ):
        yield enter


def _rejection(flow: ChatFlow) -> str:
    """Why the entry was rejected."""
    assert isinstance(flow.last_error, EntryRejectedException)
    return str(flow.last_error)


def _delivered(invocation: GraphInvocation) -> list[str]:
    """The text of each message the entry put in the run's inbox, as the agent that claims them renders them."""
    claimed = invocation.context.claim(
        TaskId("the-agent"), Claimant(accepts_unaddressed=True)
    )
    return [
        message.text
        for message in claimed
        if not isinstance(message, InternalDirective)
    ]


def _in_the_inbox(invocation: GraphInvocation) -> list[str]:
    """The kind of each item the entry put in the run's inbox, in order, without claiming it."""
    return [item.type for item in invocation.context.peek()]


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
def test_chat_flow_builds_through_the_registry_factory(user):
    flow = _chat_flow(user)

    assert isinstance(flow, Flow)


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
def test_chat_flow_builds_its_graph_with_the_chat_graph_builder(user):
    flow = _chat_flow(user)

    builder = flow._graph_builder(Mock(spec=ToolsRegistry))

    assert isinstance(builder, ChatGraphBuilder)
    assert builder._workflow_id == _SESSION


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "workflow_config,expected",
    [
        ({"allow_agent_to_request_user": True}, True),
        ({"allow_agent_to_request_user": False}, False),
        ({}, False),
    ],
)
def test_chat_flow_wires_allow_agent_to_request_user_into_the_builder(
    user, workflow_config, expected, monkeypatch
):
    """Guard the ``_graph_builder`` override against a dropped ``allow_agent_to_request_user``.

    Dropping the kwarg defaults ``ChatGraphBuilder`` to ``False``, which flips every chat
    approval to a halt with no one to answer it, so the wiring needs its own assertion
    here rather than relying on the base ``Flow`` seam test.
    """
    flow = _chat_flow(user)
    monkeypatch.setattr(flow, "_workflow_config", workflow_config)

    with patch(
        "duo_workflow_service.agent_platform.v1.chat_engine.flow.ChatGraphBuilder"
    ) as mock_builder_class:
        flow._graph_builder(Mock(spec=ToolsRegistry))

    assert (
        mock_builder_class.call_args.kwargs["allow_agent_to_request_user"] is expected
    )


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "entry", ["_first_message_state", "_message_input", "_recovery_input"]
)
@pytest.mark.parametrize(
    "bound",
    [
        None,
        {
            "workspace_agents": [
                {"name": "tester", "description": "Runs tests.", "prompt": "Run tests."}
            ]
        },
    ],
    ids=["nothing bound", "bound"],
)
def test_every_entry_saves_the_catalog_items_it_bound(user, entry, bound):
    """A branch forked from a checkpoint without the agents keeps them.

    A failed pull binds nothing, so nothing is saved and the next turn pulls again.
    """
    flow = _chat_flow(user)
    if bound is not None:
        flow._catalog_items = flow._catalog_items.with_workspace_agents(
            bound["workspace_agents"]
        )

    built = getattr(flow, entry)("next", ["next"])
    update = built.update if isinstance(built, Command) else built

    assert ("ai_catalog" in update) is (bound is not None)
    assert update.get("ai_catalog") == bound


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestEntryClassification:
    """``ChatFlow`` keeps what belongs to the boundary and hands ``Flow`` everything that waits."""

    @pytest.mark.asyncio
    async def test_the_first_message_starts_the_session_with_its_goal(
        self, user, enter
    ):
        graph = _stand_in_graph(has_checkpoint=False)

        invocation = await enter(
            _chat_flow(user), graph, WorkflowStatusEventEnum.START, goal="hello"
        )
        state = invocation.graph_input

        assert _delivered(invocation) == ["hello"]
        assert state["conversation_history"] == {}
        (entry,) = state["ui_chat_log"]
        assert entry["message_type"] == MessageTypeEnum.USER
        assert entry["content"] == "hello"
        assert state["context"]["goal"] == "hello"
        graph.aget_state.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "values,starts",
        [
            (_NO_TURN, True),
            (_EARLIER_TURN, False),
        ],
        ids=[
            "the_first_turns_starts_the_session",
            "a_later_turns_keeps_the_earlier_ones",
        ],
    )
    async def test_a_message_pinned_to_an_input_checkpoint_forks_from_it(
        self, user, enter, values, starts
    ):
        """``AbstractWorkflow`` restarts a pinned input checkpoint as START, so its input applies once."""
        graph = _stand_in_graph("__start__", source="input", values=values)

        invocation = await enter(
            _chat_flow(user, resume_checkpoint_ts="cp-input"),
            graph,
            WorkflowStatusEventEnum.RESUME,
            goal="edited",
        )
        graph_input = invocation.graph_input

        assert invocation.graph_config["configurable"]["checkpoint_id"] == "cp-input"
        assert _delivered(invocation) == ["edited"]
        # Only a session that starts sets the goal, which stays the first message's,
        # and only a later turn leaves the history the checkpoint holds as it is.
        assert ("goal" in graph_input["context"]) is starts
        assert ("conversation_history" in graph_input) is starts

    @pytest.mark.asyncio
    async def test_a_session_whose_checkpoints_are_gone_starts_over(self, user, enter):
        """Rails still says the session is waiting, but it has no checkpoint left to continue from."""
        graph = _stand_in_graph(has_checkpoint=False)

        invocation = await enter(
            _chat_flow(user), graph, WorkflowStatusEventEnum.RESUME, goal="hello"
        )
        state = invocation.graph_input

        assert _delivered(invocation) == ["hello"]
        assert state["context"]["goal"] == "hello"

    @pytest.mark.asyncio
    async def test_a_message_at_the_boundary_enters_as_plain_input(self, user, enter):
        earlier = AIMessage(content="earlier answer")
        graph = _stand_in_graph(
            values={
                "conversation_history": {"chat_agent": [earlier]},
            },
        )

        invocation = await enter(
            _chat_flow(user), graph, WorkflowStatusEventEnum.RESUME, goal="next"
        )
        graph_input = invocation.graph_input

        assert graph_input["status"] == WorkflowStatusEnum.EXECUTION.value
        # Nothing was interrupted, so the engine puts no recovery beside the message.
        assert _in_the_inbox(invocation) == ["message"]
        assert _delivered(invocation) == ["next"]
        # The run continues from the tip: nothing pins it elsewhere.
        assert "checkpoint_id" not in invocation.graph_config["configurable"]
        # The agent appends what it renders, so the entry leaves its history alone.
        assert "conversation_history" not in graph_input
        (entry,) = graph_input["ui_chat_log"]
        assert entry["message_type"] == MessageTypeEnum.USER
        assert entry["content"] == "next"
        # The agent starts its own cycle budget again when it claims the message.
        assert graph_input["context"] == {"inputs": {}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "goal,approval,expected",
        [
            ("", _APPROVED, ("approve", "")),
            ("use a branch", None, (None, "use a branch")),
        ],
        ids=[
            "a_decision_answers_what_waits",
            "a_message_answers_what_waits",
        ],
    )
    async def test_flow_resumes_what_waits_inside_a_turn(
        self, user, enter, goal, approval, expected
    ):
        question = Question(in_reply_to="question-1", asker="chat_agent")
        graph = _stand_in_graph("chat_agent#tool_approval_fetch", waiting=[question])

        invocation = await enter(
            _chat_flow(user, approval=approval),
            graph,
            WorkflowStatusEventEnum.RESUME,
            goal=goal,
        )

        # A resume only wakes the gate. Its answer waits in the inbox, under the ID of the question it answers.
        assert invocation.graph_input is None
        (answer,) = invocation.context.claim(
            TaskId("the-gate"), Claimant(in_reply_to="question-1")
        )
        assert (
            answer.decision.choice if answer.decision else None,
            answer.text,
        ) == expected
        # Nothing waits in the inbox for another task.
        assert _delivered(invocation) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,rails_status",
        [
            (WorkflowStatusEventEnum.RESUME, "tool_call_approval_required"),
            (WorkflowStatusEventEnum.RETRY, "running"),
            (WorkflowStatusEventEnum.RETRY, "failed"),
        ],
        ids=["while_waiting", "while_running", "after_a_failure"],
    )
    async def test_a_reconnect_in_a_turn_replays_through_flows_retry(
        self, user, enter, workflow_config, status_event, rails_status
    ):
        """Resuming with no answer would fail the approval; ``Flow``'s retry path replays the tip instead."""
        # Rails reports the session's checkpoints, which is what tells a retry to replay and not to start over.
        workflow_config["first_checkpoint"] = {"checkpoint": "{}"}
        workflow_config["workflow_status"] = rails_status
        graph = _stand_in_graph("chat_agent#tool_approval_fetch")

        invocation = await enter(_chat_flow(user), graph, status_event, goal="")

        assert invocation.graph_input is None

    @pytest.mark.asyncio
    async def test_a_decision_on_a_running_turn_is_stale(
        self, user, enter, workflow_config
    ):
        """The run that would have asked is gone, so nothing paused waits for the answer."""
        workflow_config["workflow_status"] = "running"
        graph = _stand_in_graph("chat_agent#tool_approval_fetch")
        flow = _chat_flow(user, approval=_APPROVED)

        assert await enter(flow, graph, WorkflowStatusEventEnum.RETRY, "") is None
        assert "decision is stale" in _rejection(flow)

    @pytest.mark.asyncio
    async def test_a_pinned_checkpoint_takes_a_message_as_plain_input(
        self, user, enter
    ):
        graph = _stand_in_graph("chat_agent#tool_approval_fetch")

        invocation = await enter(
            _chat_flow(user, resume_checkpoint_ts="cp-3"),
            graph,
            WorkflowStatusEventEnum.RESUME,
        )

        # A plain input on a pinned checkpoint is what makes LangGraph fork from it.
        assert invocation.graph_config["configurable"]["checkpoint_id"] == "cp-3"
        assert not isinstance(invocation.graph_input, Command)
        assert invocation.graph_input["status"] == WorkflowStatusEnum.EXECUTION.value

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "flow_kwargs,graph,goal,reason",
        [
            ({"approval": _APPROVED}, _stand_in_graph(), "", "decision is stale"),
            ({}, _stand_in_graph(), "", "waiting for your next message"),
            (
                {},
                _stand_in_graph(channels={**_FLOW_CHANNELS, "plan": None}),
                "hello",
                LEGACY_SESSION_MESSAGE,
            ),
            (
                {"approval": _APPROVED, "resume_checkpoint_ts": "cp-3"},
                _stand_in_graph("chat_agent#tool_approval_fetch"),
                "",
                "takes a new message",
            ),
        ],
        ids=[
            "a_decision_at_the_boundary",
            "a_reconnect_at_the_boundary",
            "a_legacy_session",
            "a_decision_on_a_pin",
        ],
    )
    async def test_a_rejected_entry_hands_the_graph_nothing(
        self, user, enter, flow_kwargs, graph, goal, reason
    ):
        flow = _chat_flow(user, **flow_kwargs)

        assert await enter(flow, graph, WorkflowStatusEventEnum.RESUME, goal) is None
        assert reason in _rejection(flow)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "flow_kwargs,graph,reason",
        [
            (
                {"approval": _APPROVED},
                _stand_in_graph(has_checkpoint=False),
                "no checkpoints",
            ),
            ({}, _stand_in_graph(has_checkpoint=False), "no checkpoints"),
            (
                {"approval": _APPROVED, "resume_checkpoint_ts": "cp-1"},
                _stand_in_graph(source="input"),
                "takes a new message",
            ),
        ],
        ids=[
            "a_decision_on_a_new_session",
            "a_reconnect_on_a_new_session",
            "a_decision_on_a_pinned_input_checkpoint",
        ],
    )
    async def test_a_start_without_a_message_is_rejected(
        self, user, enter, flow_kwargs, graph, reason
    ):
        """Only a message starts a session: anything else that arrives as START goes through the table."""
        flow = _chat_flow(user, **flow_kwargs)

        assert await enter(flow, graph, WorkflowStatusEventEnum.START, "") is None
        assert reason in _rejection(flow)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,rails_status",
        [
            (WorkflowStatusEventEnum.STOP_RECOVERY, "stopped"),
            (WorkflowStatusEventEnum.RETRY, "failed"),
            (WorkflowStatusEventEnum.RETRY, "running"),
        ],
        ids=["after_a_stop", "after_a_failure", "after_its_run_was_lost"],
    )
    @pytest.mark.parametrize(
        "graph",
        [
            _stand_in_graph("chat_agent#tools", values=_EARLIER_TURN),
            _stand_in_graph("chat_agent#tool_approval_fetch", values=_EARLIER_TURN),
        ],
        ids=["while_a_tool_ran", "while_an_approval_waited"],
    )
    async def test_a_message_after_a_turn_ended_early_rolls_the_tip_forward(
        self,
        user,
        enter,
        workflow_config,
        mock_checkpointer,
        status_event,
        rails_status,
        graph,
    ):
        """The turn is over where it ended: what the tip still had to run runs again, with the message in the inbox."""
        workflow_config["workflow_status"] = rails_status

        invocation = await enter(_chat_flow(user), graph, status_event, goal="next")

        # Nothing walks back through the checkpoints, and nothing pins the run away from the tip.
        mock_checkpointer.checkpoints_reversed.assert_not_called()
        assert "checkpoint_id" not in invocation.graph_config["configurable"]
        # A `Command` leaves what the tip still had to run, so an approval that waited is not dropped by input.
        assert isinstance(invocation.graph_input, Command)
        update = invocation.graph_input.update
        assert update["context"] == {"inputs": {}}
        assert [
            entry["content"]
            for entry in update["ui_chat_log"]
            if entry["message_type"] == MessageTypeEnum.USER
        ] == ["next"]
        # The status is RECOVERY, not EXECUTION: EXECUTION would send the approval's router past an approval nobody gave,
        # and RECOVERY is what the nodes that would act on what the user interrupted read.
        assert update["status"] == WorkflowStatusEnum.RECOVERY.value
        assert "conversation_history" not in update
        # No node is named, so a flow of several components resumes in the one the turn was in.
        assert invocation.graph_input.goto == ()
        # The engine's recovery goes beside the message, for the node that can't read the status.
        assert _in_the_inbox(invocation) == ["message", "recovery"]
        assert _delivered(invocation) == ["next"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,rails_status",
        [
            (WorkflowStatusEventEnum.STOP_RECOVERY, "stopped"),
            (WorkflowStatusEventEnum.RETRY, "failed"),
            (WorkflowStatusEventEnum.RETRY, "running"),
        ],
        ids=["after_a_stop", "after_a_failure", "after_its_run_was_lost"],
    )
    async def test_a_message_after_a_turn_ended_before_its_first_node_starts_a_turn(
        self, user, enter, workflow_config, status_event, rails_status
    ):
        """The tip is the turn's pre-run input checkpoint: the turn ran nothing, and that checkpoint queues its input.

        A ``Command`` would have LangGraph apply the queued input after the update, so plain input, which drops it.
        """
        workflow_config["workflow_status"] = rails_status
        graph = _stand_in_graph("__start__", source="input", values=_EARLIER_TURN)

        invocation = await enter(_chat_flow(user), graph, status_event, goal="next")

        assert "checkpoint_id" not in invocation.graph_config["configurable"]
        assert not isinstance(invocation.graph_input, Command)
        assert invocation.graph_input["status"] == WorkflowStatusEnum.EXECUTION.value
        assert [
            entry["content"] for entry in invocation.graph_input["ui_chat_log"]
        ] == ["next"]
        # The turn has an earlier one, so the session isn't started again.
        assert "goal" not in invocation.graph_input["context"]
        # Nothing ran, so nothing has to step aside, and no node needs the engine's recovery.
        assert _in_the_inbox(invocation) == ["message"]
        assert _delivered(invocation) == ["next"]

    @pytest.mark.asyncio
    async def test_a_message_on_a_recovery_that_ended_early_recovers_the_turn(
        self, user, enter, workflow_config
    ):
        """The tip holds ``recovery``, though Rails reports the session running."""
        workflow_config["workflow_status"] = "running"

        invocation = await enter(
            _chat_flow(user), _RECOVERING_TIP, WorkflowStatusEventEnum.RETRY, "go on"
        )

        assert isinstance(invocation.graph_input, Command)
        assert (
            invocation.graph_input.update["status"] == WorkflowStatusEnum.RECOVERY.value
        )
        assert _in_the_inbox(invocation) == ["message", "recovery"]
        assert _delivered(invocation) == ["go on"]

    @pytest.mark.asyncio
    async def test_a_reconnect_on_a_recovery_that_ended_early_asks_for_a_message(
        self, user, enter, workflow_config
    ):
        """The message the recovery was for lived only in its run's inbox, so a replay would recover without it."""
        workflow_config["first_checkpoint"] = {"checkpoint": "{}"}
        workflow_config["workflow_status"] = "running"
        flow = _chat_flow(user)

        assert (
            await enter(flow, _RECOVERING_TIP, WorkflowStatusEventEnum.RETRY, "")
            is None
        )
        assert "waiting for your next message" in _rejection(flow)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,rails_status",
        [
            (WorkflowStatusEventEnum.STOP_RECOVERY, "stopped"),
            (WorkflowStatusEventEnum.RETRY, "failed"),
            (WorkflowStatusEventEnum.RETRY, "running"),
        ],
        ids=["after_a_stop", "after_a_failure", "after_its_run_was_lost"],
    )
    async def test_a_message_after_the_first_turn_never_ran_starts_the_session(
        self, user, enter, workflow_config, status_event, rails_status
    ):
        """The tip is the session's first input checkpoint, whose queued state a new input drops."""
        workflow_config["workflow_status"] = rails_status
        graph = _stand_in_graph("__start__", source="input", values=_NO_TURN)

        invocation = await enter(_chat_flow(user), graph, status_event, goal="next")

        assert "checkpoint_id" not in invocation.graph_config["configurable"]
        assert _delivered(invocation) == ["next"]
        assert invocation.graph_input["context"]["goal"] == "next"

    @pytest.mark.asyncio
    async def test_a_message_is_refused_where_no_inbox_would_hold_it(self, user, enter):
        """A version on the old format has no inbox, so reaching ``ChatFlow`` with one is a routing mistake."""
        flow = _chat_flow(user, _config(template=False))

        invocation = await enter(
            flow, _stand_in_graph(has_checkpoint=False), WorkflowStatusEventEnum.START
        )

        assert invocation is None
        assert isinstance(flow.last_error, ValueError)
        assert "no inbox" in str(flow.last_error)


async def _turn(
    flow: ChatFlow, compiled: Any, status_event: str, goal: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Enter the session with a message, run the turn, and return the graph input and the state it ended in."""
    invocation = await flow._resolve_graph_invocation(
        compiled_graph=compiled,
        graph_config=_GRAPH_CONFIG,
        goal=goal,
        status_event=status_event,
        checkpoint_tuple={"threadTs": "tip"},
    )
    # The run hands the graph its inbox as runtime context, as `AbstractWorkflow` does.
    state = await compiled.ainvoke(
        invocation.graph_input, invocation.graph_config, context=invocation.context
    )
    return invocation.graph_input, state


def _history(state: dict[str, Any]) -> list[str]:
    return [
        message.text for message in state[FlowStateKeys.CONVERSATION_HISTORY][AGENT]
    ]


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestAMessageIsDeliveredOnce:
    """``ChatFlow`` delivers a message and the agent renders it: only the model is faked."""

    @pytest.fixture(name="model")
    def model_fixture(self):
        return RecordingModel(
            responses=[AIMessage(content="answer"), AIMessage(content="next answer")]
        )

    @pytest.fixture(name="flow")
    def flow_fixture(self, model):
        return template_chat_flow(model, _SESSION)

    @pytest.fixture(name="compiled")
    def compiled_fixture(self, flow):
        return chat_graph(flow).compile(checkpointer=MemorySaver())

    @pytest.mark.asyncio
    async def test_the_first_message_reaches_the_model_once(
        self, flow, compiled, model
    ):
        _, state = await _turn(flow, compiled, WorkflowStatusEventEnum.START, "hello")

        assert model.conversation() == ["hello"]
        assert _history(state) == ["hello", "answer"]
        assert state[FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE
        assert [
            entry["content"]
            for entry in state[FlowStateKeys.UI_CHAT_LOG]
            if entry["message_type"] == MessageTypeEnum.USER
        ] == ["hello"]

    @pytest.mark.asyncio
    async def test_a_follow_up_on_an_idle_session_is_delivered_after_the_first_turn(
        self, flow, compiled, model
    ):
        await _turn(flow, compiled, WorkflowStatusEventEnum.START, "hello")

        _, state = await _turn(flow, compiled, WorkflowStatusEventEnum.RESUME, "next")

        assert model.conversation() == ["hello", "answer", "next"]
        assert _history(state) == ["hello", "answer", "next", "next answer"]
        assert state[FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE

    @pytest.mark.asyncio
    async def test_a_blank_first_message_is_rejected_instead_of_starting_the_session(
        self, flow, compiled, model
    ):
        with pytest.raises(EntryRejectedException, match="isn't blank"):
            await _turn(flow, compiled, WorkflowStatusEventEnum.START, "   ")

        assert model.calls == []

    @pytest.mark.asyncio
    async def test_a_blank_message_is_rejected_before_its_context_is_read(
        self, flow, compiled, model
    ):
        """A context that can't be read fails the session, so the message is checked first."""
        with (
            patch.object(
                flow,
                "_process_additional_context",
                side_effect=ValueError("a bad envelope"),
            ),
            pytest.raises(EntryRejectedException, match="isn't blank"),
        ):
            await _turn(flow, compiled, WorkflowStatusEventEnum.START, "   ")

        assert model.calls == []

    @pytest.mark.asyncio
    async def test_a_blank_follow_up_is_rejected_instead_of_starting_a_turn(
        self, flow, compiled, model
    ):
        await _turn(flow, compiled, WorkflowStatusEventEnum.START, "hello")

        with pytest.raises(EntryRejectedException, match="isn't blank"):
            await _turn(flow, compiled, WorkflowStatusEventEnum.RESUME, "   ")

        assert len(model.calls) == 1

    @pytest.mark.asyncio
    async def test_each_message_carries_the_files_attached_to_it(
        self, flow, compiled, model
    ):
        flow._additional_context = [
            AdditionalContext(category="file", id="/repo/a.py", content="a = 1"),
            AdditionalContext(category="snippet", id="/repo/b.py", content="b = 2"),
        ]
        with capture_logs() as logs:
            await _turn(flow, compiled, WorkflowStatusEventEnum.START, "hello")
        flow._additional_context = []
        _, state = await _turn(flow, compiled, WorkflowStatusEventEnum.RESUME, "next")

        # The documents reach the agent with the message, so no envelope is reported as skipped.
        assert not [log for log in logs if "Unknown additional context" in log["event"]]
        first, follow_up = (m.content for m in model.calls[-1] if m.type == "human")
        # What the user wrote comes first, then each document, as text every model reads.
        assert first == [
            {"type": "text", "text": "hello"},
            {
                "type": "text",
                "text": '<attached_document title="/repo/a.py">\na = 1\n</attached_document>',
            },
            {
                "type": "text",
                "text": (
                    '<attached_document title="/repo/b.py" context="A selection from this file">\n'
                    "b = 2\n</attached_document>"
                ),
            },
        ]
        # A follow-up without a file brings none back, and the transcript keeps only what the user wrote.
        assert follow_up == "next"
        assert [
            entry["content"]
            for entry in state[FlowStateKeys.UI_CHAT_LOG]
            if entry["message_type"] == MessageTypeEnum.USER
        ] == ["hello", "next"]


_DEVELOPER_4 = Path(__file__).parents[5] / "ai/features/code/developer/config/4.0.0.yml"
_PLAN_MODE = "Plan mode is on: this session is read-only."
_PLAN_OFF = "Plan mode is off."


def _client_context(text: str, version: Optional[str] = None) -> AdditionalContext:
    return AdditionalContext(
        category="agent_platform_client_context",
        id="agent_platform_client_context",
        content=json.dumps({"content": text}),
        metadata={"version": version} if version else None,
    )


def _plan(enabled: bool) -> AdditionalContext:
    return AdditionalContext(
        category="plan_context",
        id="plan_context",
        content=json.dumps({"plan_enabled": enabled}),
    )


def _context(text: str) -> str:
    return f"<context>\n{text}\n</context>\n\n"


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestDeveloperFourTurnContext:
    @pytest.fixture(name="model")
    def model_fixture(self):
        return RecordingModel(
            responses=[AIMessage(content=f"answer {n}") for n in range(7)]
        )

    @pytest.fixture(name="flow")
    def flow_fixture(self, model):
        return template_chat_flow(model, _SESSION, config_path=_DEVELOPER_4)

    @pytest.fixture(name="compiled")
    def compiled_fixture(self, flow):
        return chat_graph(flow).compile(checkpointer=MemorySaver())

    @staticmethod
    async def _turn(flow, compiled, status_event, goal, context):
        flow._additional_context = context
        _, state = await _turn(flow, compiled, status_event, goal)
        return state

    @pytest.mark.asyncio
    async def test_a_turn_without_context_reaches_the_model_as_written(
        self, flow, compiled, model
    ):
        await self._turn(flow, compiled, WorkflowStatusEventEnum.START, "hello", [])

        assert model.conversation() == ["hello"]

    @pytest.mark.asyncio
    async def test_a_client_context_reaches_the_model_with_its_own_request_only(
        self, flow, compiled, model
    ):
        start, resume = WorkflowStatusEventEnum.START, WorkflowStatusEventEnum.RESUME
        for status, goal, context in [
            (start, "mention", [_client_context("Mentioned in !1.")]),
            (resume, "reply", []),
            (resume, "mention again", [_client_context("Mentioned in #5.")]),
        ]:
            await self._turn(flow, compiled, status, goal, context)

        assert model.conversation()[::2] == [
            f"{_context('Mentioned in !1.')}mention",
            "reply",
            f"{_context('Mentioned in #5.')}mention again",
        ]

    @pytest.mark.asyncio
    async def test_the_mode_a_client_sent_is_stated_on_every_turn(
        self, flow, compiled, model
    ):
        start, resume = WorkflowStatusEventEnum.START, WorkflowStatusEventEnum.RESUME
        for status, goal, context in [
            (start, "plan it", [_plan(True)]),
            (resume, "build it", [_plan(False)]),
            # The mode stays in `context.inputs`, so a request that leaves it out keeps it.
            (resume, "thanks", []),
        ]:
            await self._turn(flow, compiled, status, goal, context)

        assert model.conversation()[::2] == [
            f"{_context(_PLAN_MODE)}plan it",
            f"{_context(_PLAN_OFF)}build it",
            f"{_context(_PLAN_OFF)}thanks",
        ]

    @pytest.mark.asyncio
    async def test_the_mode_comes_before_the_client_context(
        self, flow, compiled, model
    ):
        await self._turn(
            flow,
            compiled,
            WorkflowStatusEventEnum.START,
            "mention",
            [_client_context("Mentioned in !1."), _plan(False)],
        )

        assert model.conversation() == [
            f"{_context(_PLAN_OFF)}{_context('Mentioned in !1.')}mention"
        ]

    @pytest.mark.asyncio
    async def test_the_system_prompt_is_the_same_whatever_a_turn_brings(
        self, flow, compiled, model
    ):
        await self._turn(flow, compiled, WorkflowStatusEventEnum.START, "one", [])
        await self._turn(
            flow,
            compiled,
            WorkflowStatusEventEnum.RESUME,
            "two",
            [_plan(True), _client_context("ctx")],
        )

        first, second = (
            [m.content for m in call if m.type == "system"] for call in model.calls
        )
        assert first == second
        assert "ctx" not in str(second)
        assert _PLAN_MODE not in str(second)

    @pytest.mark.asyncio
    async def test_ui_chat_log_holds_only_what_the_user_wrote(
        self, flow, compiled, model
    ):
        state = await self._turn(
            flow,
            compiled,
            WorkflowStatusEventEnum.START,
            "first",
            [_plan(True), _client_context("ctx")],
        )
        state = await self._turn(
            flow, compiled, WorkflowStatusEventEnum.RESUME, "second", []
        )

        user_entries = [
            entry["content"]
            for entry in state[FlowStateKeys.UI_CHAT_LOG]
            if entry["message_type"] == MessageTypeEnum.USER
        ]
        assert user_entries == ["first", "second"]
        (history,) = state[FlowStateKeys.CONVERSATION_HISTORY].values()
        assert history[0].text == f"{_context(_PLAN_MODE)}{_context('ctx')}first"

    @pytest.mark.parametrize(
        ("declared", "expected"),
        [
            ({"plan_context"}, ["plan_context"]),
            (
                {"plan_context", "agent_platform_client_context"},
                ["plan_context", "agent_platform_client_context"],
            ),
        ],
        ids=["as_a_notice", "read_by_the_flow"],
    )
    def test_the_inputs_keep_the_client_context_only_for_a_flow_that_reads_it(
        self, flow, declared, expected
    ):
        with (
            patch.object(
                type(flow), "_declared_categories", return_value=frozenset(declared)
            ),
            patch.object(
                Flow, "_process_additional_context", return_value={}
            ) as processed,
        ):
            flow._process_additional_context([_plan(True), _client_context("ctx")])

        (items, _discarded), _ = processed.call_args
        assert [item.category for item in items] == expected

    @pytest.mark.parametrize(
        "versions",
        [("1.0.0", "2.0.0"), ("2.0.0", "1.0.0")],
        ids=["1x_first", "2x_first"],
    )
    def test_the_notice_takes_the_client_context_in_the_engines_version(
        self, flow, versions
    ):
        # During a breaking change, GitLab sends the old and the new major side by side.
        flow._additional_context = [
            _client_context(f"from {version}", version) for version in versions
        ]

        notices = flow._notices([flow._message("hi")])

        assert [notice.text for notice in notices] == ["from 1.0.0"]

    def test_a_flow_that_reads_the_client_context_itself_gets_no_notice(self, flow):
        flow._additional_context = [_client_context("ctx")]

        with patch.object(
            type(flow),
            "_declared_categories",
            return_value=frozenset({"agent_platform_client_context"}),
        ):
            assert flow._notices([flow._message("hi")]) == []

    def test_a_client_context_in_no_version_the_engine_reads_fails_the_turn(self, flow):
        flow._additional_context = [_client_context("from 2.0.0", "2.0.0")]

        with pytest.raises(NotifiableAgentException, match="incompatible version"):
            flow._notices([flow._message("hi")])

    @pytest.mark.parametrize(
        "content",
        ["not json", json.dumps({"text": "In !1."}), json.dumps({"content": 42})],
        ids=["not_json", "no_content", "not_text"],
    )
    def test_a_client_context_that_cant_be_read_fails_the_turn(self, flow, content):
        flow._additional_context = [
            AdditionalContext(
                category="agent_platform_client_context",
                id="agent_platform_client_context",
                content=content,
            )
        ]

        with pytest.raises(ValueError):
            flow._notices([flow._message("hi")])


@pytest.fixture(
    name="supervisor",
    params=[
        pytest.param(set(), id="sequential"),
        pytest.param({FeatureFlag.DAP_PARALLEL_SUBAGENTS.value}, id="parallel"),
    ],
)
def supervisor_fixture(request):
    """Run a test on each supervisor the flow's agent is promoted to, with workspace agents on."""
    token = current_feature_flag_context.set(
        current_feature_flag_context.get()
        | {FeatureFlag.DAP_WORKSPACE_AGENTS.value}
        | request.param
    )
    yield
    current_feature_flag_context.reset(token)


def _stored_histories(saver: MemorySaver) -> list[list[str]]:
    """Every history a checkpoint of the session holds, wherever the supervisor keeps its subagent's."""
    return [
        [message.text for message in history]
        for checkpoint in saver.list(None)
        for history in checkpoint.checkpoint["channel_values"]
        .get(FlowStateKeys.CONVERSATION_HISTORY, {})
        .values()
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container", "supervisor")
async def test_a_workspace_agent_takes_its_delegation_as_a_message():
    """The prompt the platform ships for the agent follows the flow's format, so it has no ``goal`` to render.

    The delegation is a message: rendered once, read after the agent's own prompt, and kept in its history.
    """
    delegation = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "delegate-1",
                "name": DelegateTask.tool_title,
                "args": {
                    "subagent_name": "workspace/agents/tester",
                    "description": "Run the tests",
                    "prompt": "Run the unit tests.",
                },
            }
        ],
    )
    model = ScriptedModel(
        responses=[
            delegation,
            AIMessage(content="They pass."),
            AIMessage(content="The tests pass."),
        ]
    )
    flow = template_chat_flow(
        model,
        _SESSION,
        workspace_agents=[
            WorkspaceAgent(name="tester", description="Runs tests.", prompt="Be terse.")
        ],
    )
    saver = MemorySaver()
    compiled = chat_graph(flow).compile(checkpointer=saver)

    with capture_logs() as logs:
        _, state = await _turn(
            flow, compiled, WorkflowStatusEventEnum.START, "Do the tests pass?"
        )

    # The agent claimed the delegation from the run's inbox, under its call's ID, and didn't read it from its goal.
    assert [
        log["message_ids"]
        for log in logs
        if log["event"] == "Claimed messages from the run's inbox"
        and log["agent"] == "workspace/agents/tester#agent"
    ] == [["delegate-1"]]

    _, agent_call, _ = model.calls
    assert agent_call[0].text == "Be terse."
    assert model.conversation(1) == ["Run the unit tests."]
    assert ["Run the unit tests.", "They pass."] in _stored_histories(saver)
    assert state[FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "rails_class",
    [InMemoryRails, GraphQLTipRails],
    ids=["tip read over REST", "tip from the workflow config"],
)
class TestAReconnectAfterAFailedRun:
    """A failed run stores its error entry on top of what the run saved, so a reconnect goes on from there."""

    @pytest.mark.asyncio
    async def test_after_a_failed_first_run_it_runs_the_turn_again(self, rails_class):
        rails = rails_class()
        session = ChatSession(rails)
        failed = await session.request("created", "hello", fail_on_call=1)
        assert isinstance(failed.last_error, RuntimeError)
        last_of_the_run, error_entry = rails.stored()[-2:]
        assert error_entry["metadata"]["source"] == "update"
        assert error_entry["parent_ts"] == last_of_the_run["thread_ts"]

        retry = await session.request("failed")

        assert retry.last_error is None
        assert retry.client_events[-1][FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE
        assert len(retry.conversations()) == 1
        assert rails.status_events == ["start", "drop", "retry", "require_input"]

    @pytest.mark.asyncio
    async def test_after_a_failed_later_run_it_goes_on_from_the_step_that_failed(
        self, rails_class
    ):
        rails = rails_class()
        session = ChatSession(rails, tools=True)
        await session.request("created", "hello", respond=tool_then_done)
        # The second turn: the agent asks for a tool, the tool runs, and the next model call fails.
        failed = await session.request(
            "input_required",
            "next",
            respond=tool_after_each_user_message,
            fail_on_call=2,
        )
        assert isinstance(failed.last_error, RuntimeError)
        last_of_the_run, error_entry = rails.stored()[-2:]
        assert error_entry["metadata"]["source"] == "update"
        assert error_entry["parent_ts"] == last_of_the_run["thread_ts"]

        retry = await session.request("failed", respond=tool_after_each_user_message)

        assert retry.last_error is None
        # The turn's message and its tool result are still in the history the model reads.
        assert retry.conversations() == [
            ["hello", "", "ran ls", "done", "next", "", "ran ls"]
        ]
        assert retry.client_events[-1][FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE

    @pytest.mark.asyncio
    async def test_after_a_failed_pinned_run_it_goes_on_from_the_step_that_failed(
        self, rails_class
    ):
        rails = rails_class()
        session = ChatSession(rails, tools=True)
        await session.request("created", "hello", respond=tool_then_done)
        pinned = rails.stored()[-1]["thread_ts"]
        # The second turn is pinned to the end of the first one, as a client retry is. The agent asks for a tool, the
        # tool runs, and the next model call fails.
        failed = await session.request(
            "input_required",
            "next",
            respond=tool_after_each_user_message,
            fail_on_call=2,
            resume_checkpoint_ts=pinned,
        )
        assert isinstance(failed.last_error, RuntimeError)
        last_of_the_run, error_entry = rails.stored()[-2:]
        assert last_of_the_run["thread_ts"] != pinned
        assert error_entry["metadata"]["source"] == "update"
        # The error entry builds on what the run saved, not on the checkpoint the run was pinned to.
        assert error_entry["parent_ts"] == last_of_the_run["thread_ts"]

        retry = await session.request("failed", respond=tool_after_each_user_message)

        assert retry.last_error is None
        # The pinned turn's message and its tool result are still in the history the model reads.
        assert retry.conversations() == [
            ["hello", "", "ran ls", "done", "next", "", "ran ls"]
        ]
        assert retry.client_events[-1][FlowStateKeys.STATUS] == WorkflowStatusEnum.IDLE

    @pytest.mark.asyncio
    async def test_a_failed_run_pinned_to_an_earlier_checkpoint_stays_on_its_branch(
        self, rails_class
    ):
        rails = rails_class()
        session = ChatSession(rails, tools=True)
        await session.request("created", "hello", respond=tool_then_done)
        first_turn = rails.stored()
        pinned = first_turn[0]["thread_ts"]
        # Pinned to the session's first checkpoint, behind the first turn's tip, the run fails in its first model call.
        failed = await session.request(
            "input_required",
            "next",
            respond=tool_after_each_user_message,
            fail_on_call=1,
            resume_checkpoint_ts=pinned,
        )
        assert isinstance(failed.last_error, RuntimeError)
        new = [row for row in rails.stored() if row not in first_turn]
        *run_checkpoints, error_entry = new
        assert run_checkpoints, (
            "the run saved its input checkpoint before the model call failed"
        )
        assert error_entry["metadata"]["source"] == "update"
        # The run forks from the pin, and its error entry builds on what it saved, never on the pin or the old tip.
        assert run_checkpoints[0]["parent_ts"] == pinned
        assert error_entry["parent_ts"] == run_checkpoints[-1]["thread_ts"]
        assert all(row["parent_ts"] != first_turn[-1]["thread_ts"] for row in new)


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    ("workflow_config", "expected"),
    [({"web_search_denied_domains": ["evil.com"]}, ["evil.com"]), ({}, [])],
    ids=["denylist", "no_denylist"],
)
def test_chat_flow_wires_the_web_search_denylist_into_the_builder(
    user, workflow_config, expected, monkeypatch
):
    flow = _chat_flow(user)
    monkeypatch.setattr(flow, "_workflow_config", workflow_config)

    with patch(
        "duo_workflow_service.agent_platform.v1.chat_engine.flow.ChatGraphBuilder"
    ) as mock_builder_class:
        flow._graph_builder(Mock(spec=ToolsRegistry))

    assert mock_builder_class.call_args.kwargs["web_search_blocked_domains"] == expected


_FIRST = "MARKER-first-message"
_SECOND = "MARKER-second-message"
# The saves of a turn: 1 the input, 2 the step before the agent, 3 the first one that holds the message. A turn of
# one step has two more, and a turn of the agent, a tool and the agent again has five more.
_CARRYING_SAVE = 3
_SAVES_IN_A_TURN_OF_ONE_STEP = 5
_SAVES_IN_A_TOOL_TURN = 8


@pytest.fixture(name="mailbox")
def mailbox_fixture():
    """GitLab declares the mailbox for the session."""
    capabilities = client_capabilities.set({MAILBOX_CAPABILITY})
    version = gitlab_version.set("19.7.0")
    yield
    client_capabilities.reset(capabilities)
    gitlab_version.reset(version)


@pytest.fixture(name="rails")
def rails_fixture() -> MailboxRails:
    return MailboxRails()


@pytest.fixture(
    name="rails_on_either_tip",
    params=[MailboxRails, GraphQLTipMailboxRails],
    ids=["tip read over REST", "tip from the workflow config"],
)
def rails_on_either_tip_fixture(request: pytest.FixtureRequest) -> MailboxRails:
    """For the runs that read the tip again: a reconnect, and the error entry of a failed run."""
    return request.param()


# The two kills of the sweep that leave GitLab with the first turn's input checkpoint and nothing else.
_ONLY_THE_INPUT_CHECKPOINT_IS_STORED = {(1, DIE_AFTER), (2, DIE_BEFORE)}


def _delivered_once(
    session: ChatSession, rails: MailboxRails, text: str, message_id: str
) -> None:
    """No model call read the message twice, the newest checkpoint holds it once, and GitLab consumed it with a
    checkpoint that holds it."""
    assert max(session.times_read(text)) == 1, session.times_read(text)
    assert rails.renders(text) == 1
    assert rails.status_of(message_id) == "consumed"
    assert rails.violations == []
    assert rails.lost_messages() == []


def _save_bodies(rails: MailboxRails) -> list[dict[str, Any]]:
    return [
        body
        for method, path, body in rails.requests
        if method == "POST" and path.split("?")[0].endswith("/checkpoints")
    ]


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestAMailboxMessageIsDeliveredOnce:
    """With the mailbox, a run takes its messages from the queued rows, and the save of the first checkpoint that holds
    a message consumes its row."""

    @pytest.mark.asyncio
    async def test_a_queued_message_is_delivered_and_consumed_with_its_checkpoint(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        request = await session.request("created", _FIRST)

        assert request.last_error is None
        assert request.conversations() == [[_FIRST]]
        assert request.user_entries() == [_FIRST]
        assert rails.list_calls() == 1
        assert len(rails.saves) == _SAVES_IN_A_TURN_OF_ONE_STEP
        assert [
            number
            for number, save in enumerate(rails.saves, start=1)
            if save.consumed_message_ids == (message,)
        ] == [_CARRYING_SAVE]
        assert rails.status_events == ["start", "require_input"]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_the_goal_only_says_that_the_entry_brings_a_message(self, rails):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        request = await session.request("created", "another text")

        # The model and the transcript get the queued message. The goal stays what the flow's prompt reads as the
        # goal.
        assert request.conversations() == [[_FIRST]]
        assert request.user_entries() == [_FIRST]
        assert rails.stored()[-1]["checkpoint"]["channel_values"]["context"][
            "goal"
        ] == ("another text")
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_two_queued_messages_are_delivered_in_order_and_consumed_together(
        self, rails
    ):
        first, second = rails.queue(_FIRST), rails.queue(_SECOND)
        session = ChatSession(rails)

        request = await session.request("created", _SECOND)

        [[rendered]] = request.conversations()
        assert rendered.index(_FIRST) < rendered.index(_SECOND)
        assert request.user_entries() == [_FIRST, _SECOND]
        assert rails.consumed_message_ids_sent() == [(200, (first, second))]
        _delivered_once(session, rails, _FIRST, first)
        _delivered_once(session, rails, _SECOND, second)

    @pytest.mark.asyncio
    async def test_a_client_context_comes_with_the_queued_message_and_is_not_consumed(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        request = await session.request(
            "created", _FIRST, additional_context=[_client_context("Mentioned in !1.")]
        )

        # The row was queued before the request, so the notice is read after it, apart from what the user wrote, and
        # shows in no USER entry.
        assert request.conversations() == [
            [f"{_FIRST}\n\n{_context('Mentioned in !1.').rstrip()}"]
        ]
        assert request.user_entries() == [_FIRST]
        assert rails.consumed_message_ids_sent() == [(200, (message,))]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_a_document_the_request_attached_is_dropped_and_logged(self, rails):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        with capture_logs() as logs:
            request = await session.request(
                "created",
                _FIRST,
                additional_context=[
                    AdditionalContext(category="file", id="/repo/a.py", content="a = 1")
                ],
            )

        # A row carries text only, so the model gets the queued message without the document.
        assert request.conversations() == [[_FIRST]]
        [logged] = [
            log
            for log in logs
            if log["event"]
            == "The request's attached documents are dropped: mailbox messages carry text only"
        ]
        assert logged["dropped_documents"] == 1
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_a_goal_that_is_one_of_the_queued_messages_logs_no_mismatch(
        self, rails
    ):
        rails.queue(_FIRST)
        rails.queue(_SECOND)

        with capture_logs() as logs:
            await ChatSession(rails).request("created", _SECOND)

        assert not [log for log in logs if "The request's goal" in log["event"]]

    @pytest.mark.asyncio
    async def test_a_goal_that_is_none_of_the_queued_messages_is_logged(self, rails):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        with capture_logs() as logs:
            request = await session.request("created", "another text")

        assert request.user_entries() == [_FIRST]
        [logged] = [
            log
            for log in logs
            if log["event"]
            == "The request's goal is none of the queued mailbox messages"
        ]
        assert logged["queued_messages"] == 1
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_a_follow_up_with_a_blank_goal_delivers_its_queued_message(
        self, rails
    ):
        rails.queue(_FIRST)
        session = ChatSession(rails)
        await session.request("created", _FIRST)
        follow_up = rails.queue(_SECOND)

        # The rows are the turn's messages, so a goal the turn never delivers isn't checked.
        request = await session.request("input_required", "   ")

        assert request.last_error is None
        assert request.user_entries() == [_FIRST, _SECOND]
        _delivered_once(session, rails, _SECOND, follow_up)

    @pytest.mark.asyncio
    async def test_in_a_turn_of_several_steps_the_message_is_named_once(self, rails):
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)

        request = await session.request("created", _FIRST, respond=tool_then_done)

        assert len(request.conversations()) == 2
        assert len(rails.saves) == _SAVES_IN_A_TOOL_TURN
        assert [
            number
            for number, save in enumerate(rails.saves, start=1)
            if save.consumed_message_ids
        ] == [_CARRYING_SAVE]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_a_follow_up_turn_takes_its_own_message(self, rails):
        first = rails.queue(_FIRST)
        session = ChatSession(rails)
        await session.request("created", _FIRST)
        second = rails.queue(_SECOND)

        request = await session.request("input_required", _SECOND)

        assert request.conversations() == [[_FIRST, "answer", _SECOND]]
        assert request.user_entries() == [_FIRST, _SECOND]
        assert rails.consumed_message_ids_sent() == [(200, (first,)), (200, (second,))]
        assert rails.list_calls() == 2
        _delivered_once(session, rails, _FIRST, first)
        _delivered_once(session, rails, _SECOND, second)

    @pytest.mark.asyncio
    async def test_each_delivered_message_is_audited_as_user_input(self, rails):
        rails.queue(_FIRST)
        rails.queue(_SECOND)
        collector = Mock()
        token = audit_collector_context.set(collector)
        try:
            await ChatSession(rails).request("created", _SECOND)
        finally:
            audit_collector_context.reset(token)

        assert [
            (event.input_type, event.content, event.content_length)
            for event in (call.args[0] for call in collector.capture.call_args_list)
            if isinstance(event, UserInputReceivedEvent)
        ] == [
            ("mailbox_message", _FIRST, len(_FIRST)),
            ("mailbox_message", _SECOND, len(_SECOND)),
        ]


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestAGatewayThatDiesLeavesTheMessageQueued:
    """A message stays queued until GitLab stored a checkpoint that holds it, so the next request finds it again."""

    @pytest.fixture(name="rails")
    def rails_fixture(self, rails_on_either_tip: MailboxRails) -> MailboxRails:
        return rails_on_either_tip

    @pytest.mark.asyncio
    async def test_killed_in_its_first_model_call_the_reconnect_gets_the_message_again(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        killed = await session.request("created", _FIRST, kill_on_call=1)

        assert isinstance(killed.last_error, Killed)
        assert rails.status_of(message) == "queued"
        assert rails.consumed_message_ids_sent() == []

        # The client reconnects with no message.
        retry = await session.request("running")

        assert retry.last_error is None
        assert retry.conversations() == [[_FIRST]]
        assert retry.user_entries() == [_FIRST]
        assert rails.consumed_message_ids_sent() == [(200, (message,))]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_killed_after_the_save_that_consumed_the_message_the_reconnect_gets_nothing_again(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)

        killed = await session.request(
            "created", _FIRST, respond=tool_then_done, kill_on_call=2
        )
        assert isinstance(killed.last_error, Killed)
        assert rails.status_of(message) == "consumed"

        retry = await session.request("running", respond=tool_then_done)

        assert retry.last_error is None
        assert rails.list_calls() == 2
        assert rails.consumed_message_ids_sent() == [(200, (message,))]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "save,moment",
        [
            (save, moment)
            for save in range(1, _SAVES_IN_A_TOOL_TURN + 1)
            for moment in (DIE_BEFORE, DIE_AFTER)
            if (save, moment) not in _ONLY_THE_INPUT_CHECKPOINT_IS_STORED
        ],
    )
    async def test_killed_at_any_save_of_a_turn_the_message_is_read_once(
        self, rails, save, moment
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)

        await session.request(
            "created", _FIRST, respond=tool_then_done, faults={save: moment}
        )
        assert rails.dead

        await session.finish_turn(_FIRST, respond=tool_then_done)

        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "goal", ["", _FIRST], ids=["a reconnect", "a retry with the message"]
    )
    async def test_killed_with_only_the_input_checkpoint_stored_the_retry_starts_the_session(
        self, rails, goal
    ):
        """The input checkpoint holds no turn, and replaying it runs nothing, so the retry starts the session."""
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)

        save, moment = sorted(_ONLY_THE_INPUT_CHECKPOINT_IS_STORED)[0]
        await session.request(
            "created", _FIRST, respond=tool_then_done, faults={save: moment}
        )

        assert [stored["metadata"]["source"] for stored in rails.stored()] == ["input"]
        assert rails.status_of(message) == "queued"

        retry = await session.request("running", goal, respond=tool_then_done)

        assert retry.last_error is None
        assert retry.conversations()[0] == [_FIRST]
        assert retry.user_entries() == [_FIRST]
        _delivered_once(session, rails, _FIRST, message)


# The saves of a later tool turn whose cut-off leaves the turn mid-way: the agent, the approval request, the tool, the
# agent again and the final response still have to run. The run of the save after them, the final response's, already
# answered, and a roll forward from there ends the turn with the message unread, after a stop or a failure as well.
_A_TURN_CUT_OFF_MIDWAY = (2, 3, 4, 5, 6)
# The saves before which the next node is the tool, or its approval: the call reads as interrupted.
_A_TOOL_CALL_LEFT_OPEN = (3, 4)
_INTERRUPTED_CALL = "Tool execution was interrupted and no result is available. Please decide how to proceed."


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestAMessageAfterTheRunWasCutOff:
    """A run cut off with its connection leaves GitLab reporting the session running (ai-assist#4227).

    The Workhorse lock keeps a request out while a run streams, so the next message finds no live run, and it rolls the
    turn forward from where the run was cut off, as after a stop.
    """

    @pytest.fixture(name="rails")
    def rails_fixture(self, rails_on_either_tip: MailboxRails) -> MailboxRails:
        return rails_on_either_tip

    @staticmethod
    async def _cut_off_in_a_later_turn(rails: MailboxRails, save: int) -> ChatSession:
        session = ChatSession(rails, tools=True)
        await session.request("created", _FIRST, respond=tool_then_done)
        cut_off = await session.request(
            "input_required",
            _SECOND,
            respond=tool_after_each_user_message,
            faults={save: DIE_AFTER},
        )
        assert isinstance(cut_off.last_error, asyncio.CancelledError)
        return session

    @pytest.mark.asyncio
    @pytest.mark.parametrize("save", _A_TURN_CUT_OFF_MIDWAY)
    async def test_the_message_rolls_the_turn_forward(self, rails, save):
        session = await self._cut_off_in_a_later_turn(rails, save)

        request = await session.request(
            "running", "go on", respond=tool_after_each_user_message
        )

        assert request.last_error is None
        assert request.conversations()[0][-1] == "go on"
        assert max(session.times_read("go on")) == 1
        assert request.user_entries() == [_FIRST, _SECOND, "go on"]
        assert request.client_events[-1][FlowStateKeys.STATUS] == (
            WorkflowStatusEnum.IDLE
        )
        assert rails.status_events[-2:] == ["retry", "require_input"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("save", _A_TOOL_CALL_LEFT_OPEN)
    async def test_the_call_the_cut_off_left_open_is_closed_as_interrupted(
        self, rails, save
    ):
        """The tool doesn't run before the message, so the call reads as interrupted."""
        session = await self._cut_off_in_a_later_turn(rails, save)

        request = await session.request(
            "running", "go on", respond=tool_after_each_user_message
        )

        assert request.last_error is None
        assert request.conversations()[0][-3:] == ["", _INTERRUPTED_CALL, "go on"]

    @pytest.mark.asyncio
    async def test_cut_off_before_the_first_step_the_message_starts_the_turn(
        self, rails
    ):
        """The tip is the turn's pre-run input checkpoint, so the cut-off run ran nothing to roll forward."""
        session = await self._cut_off_in_a_later_turn(rails, save=1)
        assert rails.stored()[-1]["metadata"]["source"] == "input"

        request = await session.request(
            "running", "go on", respond=tool_after_each_user_message
        )

        assert request.last_error is None
        # Without the mailbox the message the cut-off run was started with lived only in its request.
        assert request.conversations()[0] == [_FIRST, "", "ran ls", "done", "go on"]
        assert request.client_events[-1][FlowStateKeys.STATUS] == (
            WorkflowStatusEnum.IDLE
        )

    @pytest.mark.asyncio
    async def test_a_decision_is_stale(self, rails):
        session = await self._cut_off_in_a_later_turn(rails, save=4)
        stored = len(rails.stored())

        request = await session.request(
            "running", respond=tool_after_each_user_message, approval=_APPROVED
        )

        assert isinstance(request.last_error, EntryRejectedException)
        assert "decision is stale" in str(request.last_error)
        assert request.conversations() == []
        assert len(rails.stored()) == stored


def _hands_back(
    rails: MailboxRails, message_id: str, then: Optional[Callable[[], None]] = None
) -> Callable[[int], None]:
    """Hand the message back while the first model call runs, as a stop of the session does, and run `then` while the
    second one runs."""

    def before_call(number: int) -> None:
        if number == 1:
            rails.hand_back(message_id)
        if number == 2 and then is not None:
            then()

    return before_call


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestARunThatFailsOnTheMailbox:
    """A failed run stores its error entry with a state update, which names no message, on top of what the run saved."""

    @pytest.fixture(name="rails")
    def rails_fixture(self, rails_on_either_tip: MailboxRails) -> MailboxRails:
        return rails_on_either_tip

    @pytest.mark.asyncio
    async def test_before_the_message_is_in_a_checkpoint_the_retry_delivers_it(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)

        failed = await session.request("created", _FIRST, fail_on_call=1)

        assert isinstance(failed.last_error, RuntimeError)
        assert rails.stored()[-1]["metadata"]["source"] == "update"
        assert rails.consumed_message_ids_sent() == []
        assert rails.status_of(message) == "queued"
        assert rails.violations == []

        retry = await session.request("failed")

        assert retry.last_error is None
        assert retry.conversations() == [[_FIRST]]
        assert retry.user_entries() == [_FIRST]
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "turns_before", [0, 1], ids=["in the first turn", "in a later turn"]
    )
    async def test_after_the_message_is_in_a_checkpoint_the_retry_goes_on_with_it(
        self, rails, turns_before
    ):
        session = ChatSession(rails, tools=True)
        history: list[str] = []
        for _ in range(turns_before):
            rails.queue("an earlier message")
            await session.request(
                "created", "an earlier message", respond=tool_then_done
            )
            history = ["an earlier message", "", "ran ls", "done"]
        message = rails.queue(_FIRST)

        # The agent asks for a tool, GitLab consumes the message with that step's save, and the next call fails.
        failed = await session.request(
            "input_required" if turns_before else "created",
            _FIRST,
            respond=tool_after_each_user_message,
            fail_on_call=2,
        )

        assert isinstance(failed.last_error, RuntimeError)
        assert rails.status_of(message) == "consumed"
        assert rails.stored()[-1]["metadata"]["source"] == "update"
        # The error entry is on top of the run's checkpoints, so the newest checkpoint still holds the message.
        assert rails.lost_messages() == []

        retry = await session.request("failed", respond=tool_after_each_user_message)

        assert retry.last_error is None
        assert retry.conversations() == [[*history, _FIRST, "", "ran ls"]]
        _delivered_once(session, rails, _FIRST, message)


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestAMessageThatGitLabHandedBack:
    """A stop of the session hands its queued messages back.

    GitLab then refuses the save that names one, and the run ends as a stop does.
    """

    @pytest.mark.asyncio
    async def test_the_run_ends_as_stopped_and_stores_nothing_more(self, rails):
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)
        collector = Mock()
        token = audit_collector_context.set(collector)
        try:
            with patch.object(GitLabWorkflow, "_track_billing_event") as billed:
                refused = await session.request(
                    "created",
                    _FIRST,
                    respond=tool_then_done,
                    before_call=_hands_back(rails, message),
                )
        finally:
            audit_collector_context.reset(token)

        assert str(refused.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
        # GitLab was asked once and refused. No later checkpoint, and no error entry, was sent or stored.
        assert [save.status_code for save in rails.saves] == [200, 200, 409]
        assert [stored["metadata"]["step"] for stored in rails.stored()] == [-1, 0]
        assert rails.renders(_FIRST) == 0
        assert rails.status_of(message) == "returned"
        # No `drop`. The stop path sends `stop`, which GitLab answers as "already stopped".
        assert rails.status_events == ["start", "stop"]
        # The run ended before the model was called again, and the client was told the session stopped.
        assert len(refused.conversations()) == 1
        assert refused.client_events[-1] == {
            "status": WorkflowStatusEnum.CANCELLED,
            "ui_chat_log": [],
        }
        [ended] = [
            call.args[0]
            for call in collector.capture.call_args_list
            if isinstance(call.args[0], SessionEndedEvent)
        ]
        assert ended.status == "stopped"
        billed.assert_called_once_with()

    async def _a_refusal_that_arrives_in_the_second_model_call(
        self, rails: MailboxRails, during_the_call: Callable[[ChatSession], None]
    ) -> ChatRequest:
        """The save that names the message waits, and GitLab refuses it while the second model call runs."""
        message = rails.queue(_FIRST)
        session = ChatSession(rails, tools=True)
        release = asyncio.Event()
        loop = asyncio.get_running_loop()

        def refuse_and_go_on() -> None:
            loop.call_soon_threadsafe(release.set)
            # The model call is still running when the refusal arrives.
            assert rails.refused.wait(timeout=5)
            during_the_call(session)

        return await session.request(
            "created",
            _FIRST,
            respond=tool_then_done,
            fail_on_call=2,
            holds={_CARRYING_SAVE: release},
            before_call=_hands_back(rails, message, then=refuse_and_go_on),
        )

    @pytest.mark.asyncio
    async def test_an_error_after_the_refusal_does_not_mark_the_session_failed(
        self, rails
    ):
        refused = await self._a_refusal_that_arrives_in_the_second_model_call(
            rails, during_the_call=lambda _session: None
        )

        # The refusal stopped the run before the failing model call could end it.
        assert str(refused.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
        assert rails.status_events == ["start", "stop"]
        assert [stored["metadata"]["source"] for stored in rails.stored()] == [
            "input",
            "loop",
        ]
        assert refused.client_events[-1]["status"] == WorkflowStatusEnum.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop",
        [AIO_CANCEL_STOP_WORKFLOW_REQUEST, AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST],
        ids=["a stop request", "an infrastructure stop"],
    )
    async def test_a_stop_that_arrives_after_the_refusal_finds_the_run_already_stopped(
        self, rails, stop
    ):
        loop = asyncio.get_running_loop()

        def stop_the_run(session: ChatSession) -> None:
            running = session.running
            assert running is not None

            async def cancel() -> None:
                running.cancel(stop)

            # Returns once the loop has cancelled the run, while the model call still runs.
            asyncio.run_coroutine_threadsafe(cancel(), loop).result(timeout=5)

        stopped = await self._a_refusal_that_arrives_in_the_second_model_call(
            rails, during_the_call=stop_the_run
        )

        # The refusal already stopped the run as the user's stop, which a later stop of either kind doesn't change.
        assert isinstance(stopped.last_error, asyncio.CancelledError)
        assert str(stopped.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
        assert rails.status_events == ["start", "stop"]
        assert [stored["metadata"]["source"] for stored in rails.stored()] == [
            "input",
            "loop",
        ]
        assert stopped.client_events[-1]["status"] == WorkflowStatusEnum.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "turns_before", [0, 1], ids=["in the first turn", "in a later turn"]
    )
    async def test_the_next_message_never_shows_the_model_the_message_that_was_handed_back(
        self, rails, turns_before
    ):
        session = ChatSession(rails)
        history: list[str] = []
        for _ in range(turns_before):
            rails.queue(_FIRST)
            await session.request("created", _FIRST)
            history = [_FIRST, "answer"]
        handed_back = rails.queue(_SECOND)
        refused = await session.request(
            "input_required" if turns_before else "created",
            _SECOND,
            before_call=_hands_back(rails, handed_back),
        )
        assert str(refused.last_error) == AIO_CANCEL_STOP_WORKFLOW_REQUEST

        # The stop left the session `stopped`, and the user sends the next message.
        third = rails.queue("MARKER-third-message")
        request = await session.request("stopped", "MARKER-third-message")

        assert request.last_error is None
        assert request.conversations() == [[*history, "MARKER-third-message"]]
        # The session rolls forward from where the stop left it, so the transcript keeps the stopped message's USER
        # entry. What the user sees for the returned row is ai-assist#2998.
        assert request.user_entries() == [
            *history[:1],
            _SECOND,
            "MARKER-third-message",
        ]
        assert rails.renders(_SECOND) == 0
        assert rails.status_of(handed_back) == "returned"
        assert rails.status_of(third) == "consumed"
        assert rails.violations == []
        assert rails.lost_messages() == []


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestAnEntryWithNoMessageToDeliver:
    """The entry is rejected, no run starts, and the session is not marked failed."""

    @staticmethod
    def _nothing_ran(request: ChatRequest, rails: MailboxRails) -> None:
        assert request.model.calls == []
        assert rails.stored() == []
        assert "drop" not in rails.status_events

    @pytest.mark.asyncio
    async def test_a_message_with_no_queued_row_is_rejected(self, rails):
        request = await ChatSession(rails).request("created", _FIRST)

        assert "No message is waiting for this session" in _rejection(request.flow)
        assert rails.list_calls() == 1
        self._nothing_ran(request, rails)

    @pytest.mark.asyncio
    async def test_a_follow_up_whose_message_was_consumed_already_is_rejected(
        self, rails
    ):
        message = rails.queue(_FIRST)
        session = ChatSession(rails)
        await session.request("created", _FIRST)
        saves = len(rails.saves)

        # The same message again, such as from a job that is run again after its turn.
        request = await session.request("input_required", _FIRST)

        assert "No message is waiting for this session" in _rejection(request.flow)
        assert request.model.calls == []
        assert len(rails.saves) == saves
        assert "drop" not in rails.status_events
        _delivered_once(session, rails, _FIRST, message)

    @pytest.mark.asyncio
    async def test_a_blank_queued_message_rejects_the_entry_and_nothing_is_audited(
        self, rails
    ):
        deliverable = rails.queue(_FIRST)
        blank = rails.queue("   ")
        collector = Mock()
        token = audit_collector_context.set(collector)
        try:
            with capture_logs() as logs:
                request = await ChatSession(rails).request("created", _FIRST)
        finally:
            audit_collector_context.reset(token)

        assert isinstance(request.last_error, InvalidRequestException)
        assert "can't be delivered" in str(request.last_error)
        # The row blocks every entry until GitLab removes it, so the log names it, without its text.
        [logged] = [
            log
            for log in logs
            if log["event"] == "A queued mailbox message can't be delivered"
        ]
        assert logged["correlation_id"] == blank
        assert "   " not in logged.values()
        assert rails.status_of(deliverable) == "queued"
        assert not any(
            isinstance(call.args[0], UserInputReceivedEvent)
            for call in collector.capture.call_args_list
        )
        self._nothing_ran(request, rails)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [GitLabHttpResponse(status_code=500, body={"message": "boom"}), None],
        # The answers GitLab can give are in `test_mailbox.py`.
        ids=["500", "the call raises"],
    )
    async def test_a_list_of_the_queued_messages_that_fails_starts_no_run(
        self, rails, answer, monkeypatch
    ):
        message = rails.queue(_FIRST)
        if answer is None:
            get = rails.aget

            async def raises_for_the_list(path: str, **kwargs: Any) -> Any:
                if path.endswith("/events"):
                    raise ToolException("The executor did not answer.")
                return await get(path, **kwargs)

            monkeypatch.setattr(rails, "aget", raises_for_the_list)
        else:
            rails.list_answer = answer

        request = await ChatSession(rails).request("created", _FIRST)

        assert isinstance(request.last_error, MailboxListError)
        assert str(request.last_error) == (
            "The session's messages could not be read from GitLab. Try again."
        )
        assert rails.status_of(message) == "queued"
        self._nothing_ran(request, rails)

    @pytest.mark.asyncio
    async def test_a_list_longer_than_one_save_can_name_is_cut_and_the_rest_stay_queued(
        self, rails
    ):
        messages = [rails.queue(f"MARKER-{number:03d}") for number in range(120)]
        # A GitLab that answers with more than the page the run asks for.
        rails.list_answer = GitLabHttpResponse(status_code=200, body=rails.queued())

        request = await ChatSession(rails).request("created", "MARKER-000")

        assert request.last_error is None
        assert rails.consumed_message_ids_sent() == [(200, tuple(messages[:100]))]
        assert [rails.status_of(message) for message in messages[100:]] == [
            "queued"
        ] * 20
        assert rails.violations == []
        assert rails.lost_messages() == []


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestWithoutTheMailboxNothingChanges:
    """A session for which GitLab doesn't declare the mailbox takes the request's message, as before."""

    @pytest.fixture(name="never_listed_or_named")
    def never_listed_or_named_fixture(self, rails):
        """A queued message that such a session must leave alone, and the checks that it did."""
        leftover = rails.queue("a queued message")
        with patch.object(GitLabWorkflow, "report_consumed_rows") as told_of_rows:
            yield
        assert rails.list_calls() == 0
        assert not any("consumed_message_ids" in body for body in _save_bodies(rails))
        assert rails.status_of(leftover) == "queued"
        told_of_rows.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("never_listed_or_named")
    @pytest.mark.parametrize(
        "capabilities",
        [set(), {"idle_status_event"}],
        ids=["no capability", "another capability"],
    )
    async def test_a_turn_and_its_follow_up_deliver_the_goal(self, rails, capabilities):
        token = client_capabilities.set(capabilities)
        version = gitlab_version.set("19.7.0")
        try:
            session = ChatSession(rails)
            first = await session.request("created", _FIRST)
            second = await session.request("input_required", _SECOND)
        finally:
            client_capabilities.reset(token)
            gitlab_version.reset(version)

        assert (first.last_error, second.last_error) == (None, None)
        assert first.conversations() == [[_FIRST]]
        assert second.conversations() == [[_FIRST, "answer", _SECOND]]
        assert second.user_entries() == [_FIRST, _SECOND]
        assert len(_save_bodies(rails)) == 2 * _SAVES_IN_A_TURN_OF_ONE_STEP

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("never_listed_or_named")
    async def test_a_turn_of_several_steps_a_failed_run_and_its_retry(self, rails):
        session = ChatSession(rails, tools=True)

        failed = await session.request(
            "created", _FIRST, respond=tool_then_done, fail_on_call=2
        )
        retry = await session.request("failed", respond=tool_then_done)

        assert isinstance(failed.last_error, RuntimeError)
        assert retry.last_error is None
        assert retry.conversations() == [[_FIRST, "", "ran ls"]]
        assert retry.user_entries() == [_FIRST]
        assert rails.status_events == ["start", "drop", "retry", "require_input"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("never_listed_or_named")
    async def test_killed_with_only_the_input_checkpoint_stored_a_retry_with_the_goal_starts_the_session(
        self, rails
    ):
        session = ChatSession(rails, tools=True)
        save, moment = sorted(_ONLY_THE_INPUT_CHECKPOINT_IS_STORED)[0]
        await session.request(
            "created", _FIRST, respond=tool_then_done, faults={save: moment}
        )

        reconnect = await session.request("running", respond=tool_then_done)
        retry = await session.request("running", _FIRST, respond=tool_then_done)

        # Without the mailbox nothing but the goal holds the message, so a reconnect has none to start with.
        assert isinstance(reconnect.last_error, EntryRejectedException)
        assert reconnect.conversations() == []
        assert retry.last_error is None
        assert retry.conversations() == [[_FIRST], [_FIRST, "", "ran ls"]]
        assert retry.user_entries() == [_FIRST]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mailbox")
    async def test_a_saver_that_cannot_report_rows_takes_the_goal(self):
        """Offline mode runs on LangGraph's memory saver, which would leave every row queued."""
        model = RecordingModel(responses=[AIMessage(content="answer")])
        flow = template_chat_flow(model, _SESSION)
        flow._http_client = AsyncMock()
        compiled = chat_graph(flow).compile(checkpointer=MemorySaver())

        graph_input, _ = await _turn(
            flow, compiled, WorkflowStatusEventEnum.START, "hello"
        )

        assert model.conversation() == ["hello"]
        assert [entry["content"] for entry in graph_input["ui_chat_log"]] == ["hello"]
        flow._http_client.aget.assert_not_called()


_GATE_QUESTION = Question(in_reply_to="question-1", asker="chat_agent")


@pytest.mark.usefixtures("mock_duo_workflow_service_container", "mailbox")
class TestEachKindOfEntryOnTheMailbox:
    """Every entry lists the queued messages once, and only an entry that brings a message needs one."""

    @staticmethod
    def _flow(user, rails: MailboxRails, **kwargs: Any) -> ChatFlow:
        flow = _chat_flow(user, **kwargs)
        flow._http_client = cast(Any, rails)
        # Tool governance is not what these entries are about.
        flow._merge_governance_policies = AsyncMock()
        return flow

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "queued", [[], [_FIRST]], ids=["no queued message", "a queued message"]
    )
    async def test_a_decision_answers_the_gate_and_the_inbox_takes_what_is_queued(
        self, user, enter, mock_checkpointer, queued
    ):
        rails = MailboxRails()
        for text in queued:
            rails.queue(text)
        graph = _stand_in_graph(
            "chat_agent#tool_approval_fetch", waiting=[_GATE_QUESTION]
        )

        invocation = await enter(
            self._flow(user, rails, approval=_APPROVED),
            graph,
            WorkflowStatusEventEnum.RESUME,
            goal="",
        )

        # The answer goes beside the rows: they take the place of the request's message only.
        assert invocation.graph_input is None
        (answer,) = invocation.context.claim(
            TaskId("the-gate"), Claimant(in_reply_to=_GATE_QUESTION.in_reply_to)
        )
        assert answer.decision is not None and answer.decision.choice == "approve"
        assert rails.list_calls() == 1
        assert _delivered(invocation) == queued
        # The entry told the run's saver where to ask which rows a task claimed.
        mock_checkpointer.report_consumed_rows.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_typed_reply_to_a_gate_needs_no_queued_message(self, user, enter):
        rails = MailboxRails()
        flow = self._flow(user, rails)
        graph = _stand_in_graph(
            "chat_agent#tool_approval_fetch", waiting=[_GATE_QUESTION]
        )

        invocation = await enter(
            flow, graph, WorkflowStatusEventEnum.RESUME, goal="use a branch"
        )

        # The reply answers the wait, so it is an answer for the gate and no message for the inbox.
        assert flow.last_error is None
        (answer,) = invocation.context.claim(
            TaskId("the-gate"), Claimant(in_reply_to=_GATE_QUESTION.in_reply_to)
        )
        assert answer.text == "use a branch"
        assert _delivered(invocation) == []

    @pytest.mark.asyncio
    async def test_a_reconnect_replays_the_turn_and_takes_the_queued_message(
        self, user, enter, workflow_config
    ):
        workflow_config["first_checkpoint"] = {"checkpoint": "{}"}
        rails = MailboxRails()
        rails.queue(_FIRST)
        graph = _stand_in_graph("chat_agent#tool_approval_fetch")

        invocation = await enter(
            self._flow(user, rails), graph, WorkflowStatusEventEnum.RETRY, goal=""
        )

        assert invocation.graph_input is None
        assert _delivered(invocation) == [_FIRST]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,approval",
        [
            (WorkflowStatusEventEnum.RESUME, _APPROVED),
            (WorkflowStatusEventEnum.RETRY, None),
        ],
        ids=["a decision", "a reconnect"],
    )
    async def test_a_list_that_fails_starts_no_run_on_an_entry_without_a_message(
        self, user, enter, workflow_config, status_event, approval
    ):
        workflow_config["first_checkpoint"] = {"checkpoint": "{}"}
        rails = MailboxRails()
        rails.queue(_FIRST)
        rails.list_answer = GitLabHttpResponse(
            status_code=500, body={"message": "boom"}
        )
        flow = self._flow(user, rails, approval=approval)
        graph = _stand_in_graph(
            "chat_agent#tool_approval_fetch", waiting=[_GATE_QUESTION]
        )

        assert await enter(flow, graph, status_event, goal="") is None

        assert isinstance(flow.last_error, MailboxListError)

    @pytest.mark.asyncio
    async def test_an_entry_that_the_table_rejects_makes_no_list_call(
        self, user, enter
    ):
        rails = MailboxRails()
        rails.queue(_FIRST)
        flow = self._flow(user, rails, approval=_APPROVED)
        graph = _stand_in_graph("chat_agent#tool_approval_fetch")

        assert await enter(flow, graph, WorkflowStatusEventEnum.RETRY, "") is None

        assert "decision is stale" in _rejection(flow)
        assert rails.list_calls() == 0


async def _pauses_as_gates_did_before_they_asked_questions(
    session: ChatSession,
) -> None:
    with patch.object(tool_approval_fetch_node, "uses_inbox", return_value=False):
        await session.request("created", "list the files", respond=tool_then_done)


async def _is_cut_off_as_its_gate_runs(session: ChatSession) -> None:
    """The approval request's checkpoint is saved, and the pause never is.

    A process that is killed there tells GitLab nothing more, so the session still reads as waiting for the approval.
    The run loop here outlives the cut, and the `drop` it sends is not part of what is tested.
    """

    async def cut_off(*_args: Any, **_kwargs: Any) -> None:
        raise BaseException("The process was killed.")

    with patch.object(ToolApprovalFetchNode, "run", cut_off):
        await session.request("created", "list the files", respond=tool_then_done)


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "rails_class",
    [InMemoryRails, GraphQLTipRails],
    ids=["tip read over REST", "tip from the workflow config"],
)
class TestADecisionOnAnApprovalWhoseQuestionWasNeverRecorded:
    """The session waits for a tool approval and holds no question for the decision to answer."""

    @pytest.fixture(name="session")
    def session_fixture(self, rails_class):
        return ChatSession(rails_class(), tools=True, approvals=True)

    @pytest.fixture(
        name="first_turn",
        params=[
            _pauses_as_gates_did_before_they_asked_questions,
            _is_cut_off_as_its_gate_runs,
        ],
        ids=["paused before gates asked questions", "cut off as the gate ran"],
    )
    def first_turn_fixture(self, request):
        """Runs a first turn that stops at its approval gate with no question recorded."""
        return request.param

    @staticmethod
    async def _reply(session, goal="", approval=None):
        return await session.request(
            "tool_call_approval_required",
            goal,
            respond=tool_then_done,
            approval=approval,
        )

    @staticmethod
    def _status(request) -> str:
        return request.client_events[-1][FlowStateKeys.STATUS]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("goal", "approval"),
        [("", _APPROVED), ("", _REJECTED), ("Use another command", None)],
        ids=["an approval", "a rejection", "a typed message"],
    )
    async def test_the_reply_answers_nothing_and_the_gate_asks_again(
        self, session, first_turn, goal, approval
    ):
        await first_turn(session)

        asked_again = await self._reply(session, goal, approval)

        # No tool ran and the model read nothing: the run went to its gate, which recorded its question and paused.
        assert asked_again.last_error is None
        assert asked_again.conversations() == []
        assert (
            self._status(asked_again) == WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED
        )
        assert session.rails.status_events[-2:] == [
            "resume",
            "require_tool_call_approval",
        ]

    @pytest.mark.asyncio
    async def test_an_approval_sent_again_runs_the_tool(self, session, first_turn):
        await first_turn(session)
        await self._reply(session, approval=_APPROVED)

        answered = await self._reply(session, approval=_APPROVED)

        assert answered.last_error is None
        assert answered.conversations() == [["list the files", "", "ran ls"]]
        assert self._status(answered) == WorkflowStatusEnum.IDLE
        assert session.rails.status_events[-2:] == ["resume", "require_input"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("goal", "approval", "reason"),
        [
            ("", _REJECTED, "Not that one"),
            ("Use another command", None, "Use another command"),
        ],
        ids=["a rejection", "a typed message"],
    )
    async def test_a_refusal_sent_again_reaches_the_model_and_the_tool_does_not_run(
        self, session, first_turn, goal, approval, reason
    ):
        await first_turn(session)
        await self._reply(session, goal, approval)

        answered = await self._reply(session, goal, approval)

        assert answered.last_error is None
        assert answered.conversations() == [["list the files", "", _REJECTION, reason]]
        assert self._status(answered) == WorkflowStatusEnum.IDLE
