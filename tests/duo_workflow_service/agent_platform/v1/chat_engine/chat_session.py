"""One chat session on an in-memory GitLab, a request at a time, each through the production run loop.

A request builds a fresh ``ChatFlow`` and calls ``run``, as the server does. So the saver is the one the run loop
makes, and the entry, the stream, the failure handling and the saver's exit are production's. Nothing survives between
two requests but what the in-memory GitLab keeps, which is what a gateway that died leaves behind.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, cast
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from contract import contract_pb2
from duo_workflow_service.agent_platform.v1.chat_engine import ChatFlow
from duo_workflow_service.agent_platform.v1.components.agent.nodes import (
    tool_approval_request_node,
)
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.state import MessageTypeEnum
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.tools.toolset import Toolset
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from tests.duo_workflow_service.agent_platform.v1.chat_engine.template_chat import (
    RecordingModel,
    template_chat_flow,
)
from tests.duo_workflow_service.checkpointer.in_memory_rails import InMemoryRails
from tests.duo_workflow_service.checkpointer.mailbox_rails import MailboxRails

__all__ = [
    "SESSION",
    "ChatRequest",
    "ChatSession",
    "Killed",
    "ScriptedModel",
    "tool_after_each_user_message",
    "tool_then_done",
]

# The in-memory GitLab keeps one session, and `gitlab_savers` saves under the same ID.
SESSION = "1"


class Killed(Exception):
    """The gateway died inside a model call."""


class ScriptedModel(RecordingModel):
    """A fake model that can answer from what it reads, and can fail or die inside one of its calls."""

    # Answers each call from the messages it reads, in place of the scripted list.
    respond: Optional[Callable[[list[BaseMessage]], AIMessage]] = None
    # The number of the call that fails, counted from 1.
    fail_on_call: Optional[int] = None
    # The number of the call the gateway dies in, and what tells the in-memory GitLab so.
    kill_on_call: Optional[int] = None
    on_kill: Optional[Callable[[], None]] = None
    # Called with the call's number before the call is answered, from the model's worker thread.
    before_call: Optional[Callable[[int], None]] = None

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        number = len(self.calls) + 1
        if self.before_call is not None:
            self.before_call(number)
        if self.kill_on_call == number:
            # The model was called with this, and the gateway died before the answer came back.
            self.calls.append(list(messages))
            if self.on_kill is not None:
                self.on_kill()
            raise Killed("The gateway died inside a model call.")
        if self.fail_on_call == number:
            self.calls.append(list(messages))
            raise RuntimeError("The model call failed.")
        if self.respond is not None:
            self.calls.append(list(messages))
            return ChatResult(
                generations=[ChatGeneration(message=self.respond(messages))]
            )
        return super()._generate(messages, *args, **kwargs)


@tool
def run_command(command: str) -> str:
    """Run a shell command."""
    return f"ran {command}"


def tool_then_done(messages: list[BaseMessage]) -> AIMessage:
    """Ask for one tool call, and answer once a tool result is in the history."""
    if any(isinstance(message, ToolMessage) for message in messages):
        return AIMessage(content="done")
    return _tool_call(messages)


def tool_after_each_user_message(messages: list[BaseMessage]) -> AIMessage:
    """Ask for one tool call in every turn, and answer once its result is the last message."""
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content="done")
    return _tool_call(messages)


def _tool_call(messages: list[BaseMessage]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "run_command",
                "args": {"command": "ls"},
                "id": f"call-{len(messages)}",
            }
        ],
    )


def _tools_registry(tools: bool, approvals: bool) -> Mock:
    """A registry with no tool, or with `run_command`, which runs with no approval unless `approvals` is set."""
    registry = Mock(spec=ToolsRegistry)
    registry.mcp_tool_names.return_value = []
    registry.ask_listed_tool_names.return_value = set()
    registry.toolset.return_value = (
        Toolset(
            pre_approved=set() if approvals else {"run_command"},
            all_tools={"run_command": run_command},
        )
        if tools
        else Toolset(pre_approved=set(), all_tools={})
    )
    return registry


@dataclass
class ChatRequest:
    """What one request did."""

    flow: ChatFlow
    model: ScriptedModel
    # Every state the run sent to the client, oldest first.
    client_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def last_error(self) -> Optional[BaseException]:
        """What ended the run, as the server reads it to answer the client."""
        return self.flow.last_error

    def conversations(self) -> list[list[str]]:
        """What each model call of the request read, the system prompt left out."""
        return [self.model.conversation(call) for call in range(len(self.model.calls))]

    def user_entries(self) -> list[str]:
        """The user's messages in the transcript the client was sent last."""
        return [
            entry["content"]
            for entry in self.client_events[-1]["ui_chat_log"]
            if entry["message_type"] == MessageTypeEnum.USER
        ]


@dataclass
class ChatSession:
    """Every `request` is a new gateway request against the same in-memory GitLab."""

    rails: InMemoryRails
    # Whether the agent has a tool to call, so a turn can take several steps: the agent, the tool, the agent again.
    tools: bool = False
    requests: list[ChatRequest] = field(default_factory=list)
    # The task of the request that is running, for a test that stops it.
    running: Optional[asyncio.Task] = None
    # Whether the tool waits for the user's approval before it runs.
    approvals: bool = False

    async def request(
        self,
        status: str,
        goal: str = "",
        *,
        responses: Sequence[AIMessage] = (AIMessage(content="answer"),),
        respond: Optional[Callable[[list[BaseMessage]], AIMessage]] = None,
        fail_on_call: Optional[int] = None,
        kill_on_call: Optional[int] = None,
        before_call: Optional[Callable[[int], None]] = None,
        faults: Optional[dict[int, str]] = None,
        holds: Optional[dict[int, asyncio.Event]] = None,
        additional_context: Optional[list[AdditionalContext]] = None,
        approval: Optional[contract_pb2.Approval] = None,
        resume_checkpoint_ts: Optional[str] = None,
    ) -> ChatRequest:
        """Run one request to its end.

        Args:
            status: The session's status in GitLab when the request arrives, which decides the kind of entry.
            goal: The message the client sent, or nothing for a reconnect.
            responses: What the model answers, call by call.
            respond: Answers each model call from what it reads, in place of `responses`.
            fail_on_call: The number of the model call that fails, counted from 1.
            kill_on_call: The number of the model call the gateway dies in.
            before_call: Called with each model call's number before it is answered.
            faults: What happens to the nth checkpoint save of the request, on a `MailboxRails`.
            holds: The nth checkpoint save of the request waits for its event, on a `MailboxRails`.
            additional_context: The envelopes the request brings.
            approval: The user's decision on a tool approval, sent with the request.
            resume_checkpoint_ts: The checkpoint the client pins the request to, as a retry from an earlier turn does.
        """
        model = ScriptedModel(
            responses=list(responses),
            respond=respond,
            fail_on_call=fail_on_call,
            kill_on_call=kill_on_call,
            before_call=before_call,
        )
        if isinstance(self.rails, MailboxRails):
            self.rails.begin_request(faults, holds)
            # A gateway that died sends nothing more. The model answers in a worker thread, so it only sets the
            # mark, and the call's own error ends the run.
            model.on_kill = lambda: setattr(self.rails, "dead", True)
        flow = template_chat_flow(
            model,
            SESSION,
            toolset=["run_command"] if self.tools else [],
            approval=approval,
            resume_checkpoint_ts=resume_checkpoint_ts,
        )
        if self.approvals:
            flow._config.components[0]["require_tool_approval"] = True
        # The flow reads GitLab through the client its saver writes through.
        flow._http_client = cast(Any, self.rails)
        # Tool governance is not what these requests are about.
        flow._merge_governance_policies = AsyncMock()
        flow._additional_context = additional_context
        request = ChatRequest(flow=flow, model=model)

        send_event = UserInterface.send_event

        async def record_and_send(notifier: UserInterface, **event: Any) -> None:
            if event["type"] == "values":
                request.client_events.append(event["state"])
            await send_event(notifier, **event)

        with (
            patch(
                "duo_workflow_service.workflows.abstract_workflow.fetch_workflow_and_container_data",
                AsyncMock(
                    return_value=(
                        None,
                        None,
                        {**self.rails.workflow_config(), "workflow_status": status},
                    )
                ),
            ),
            patch(
                "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry.configure",
                AsyncMock(return_value=_tools_registry(self.tools, self.approvals)),
            ),
            patch.object(UserInterface, "send_event", record_and_send),
            # `run_command` is a plain tool with no text of its own for the approval card.
            patch.object(
                tool_approval_request_node,
                "format_tool_display_message",
                return_value="Run a command",
            ),
        ):
            self.running = asyncio.ensure_future(flow.run(goal))
            if isinstance(self.rails, MailboxRails):
                # A gateway that died at a save runs nothing more.
                self.rails.on_death = self.running.cancel
            await self.running

        self.requests.append(request)
        return request

    async def finish_turn(self, goal: str, **script: Any) -> ChatRequest:
        """Reconnect as the client does after its gateway died, until the turn is at rest.

        The client sends the goal again only while it has seen no checkpoint. After that it reconnects with nothing, and
        an entry that is rejected then found the turn at rest already.
        """
        for _ in range(5):
            request = await self.request(
                "running", "" if self.rails.stored() else goal, **script
            )
            if request.last_error is None or isinstance(
                request.last_error, InvalidRequestException
            ):
                return request
        raise AssertionError(f"The turn did not come to rest: {request.last_error!r}")

    def times_read(self, text: str) -> list[int]:
        """For each model call of the session, how many times it read `text`."""
        return [
            sum(message.count(text) for message in conversation)
            for request in self.requests
            for conversation in request.conversations()
        ]
