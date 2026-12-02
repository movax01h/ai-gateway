"""One chat session on an in-memory GitLab, a request at a time, each through the production run loop.

A request builds a fresh ``ChatFlow`` and calls ``run``, as the server does. So the saver is the one the run loop
makes, and the entry, the stream, the failure handling and the saver's exit are production's. Nothing survives between
two requests but what the in-memory GitLab keeps.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, cast
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from duo_workflow_service.agent_platform.v1.chat_engine import ChatFlow
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.tools.toolset import Toolset
from tests.duo_workflow_service.agent_platform.v1.chat_engine.template_chat import (
    RecordingModel,
    template_chat_flow,
)
from tests.duo_workflow_service.checkpointer.in_memory_rails import InMemoryRails

__all__ = [
    "SESSION",
    "ChatRequest",
    "ChatSession",
    "ScriptedModel",
    "tool_after_each_user_message",
    "tool_then_done",
]

# The in-memory GitLab keeps one session, and `gitlab_savers` saves under the same ID.
SESSION = "1"


class ScriptedModel(RecordingModel):
    """A fake model that can answer from what it reads, and can fail inside one of its calls."""

    # Answers each call from the messages it reads, in place of the scripted list.
    respond: Optional[Callable[[list[BaseMessage]], AIMessage]] = None
    # The number of the call that fails, counted from 1.
    fail_on_call: Optional[int] = None

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if self.fail_on_call == len(self.calls) + 1:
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


def _tools_registry(tools: bool) -> Mock:
    """A registry with no tool, or with `run_command`, which runs with no approval."""
    registry = Mock(spec=ToolsRegistry)
    registry.mcp_tool_names.return_value = []
    registry.ask_listed_tool_names.return_value = set()
    registry.toolset.return_value = (
        Toolset(pre_approved={"run_command"}, all_tools={"run_command": run_command})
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


@dataclass
class ChatSession:
    """Every `request` is a new gateway request against the same in-memory GitLab."""

    rails: InMemoryRails
    # Whether the agent has a tool to call, so a turn can take several steps: the agent, the tool, the agent again.
    tools: bool = False

    async def request(
        self,
        status: str,
        goal: str = "",
        *,
        responses: Sequence[AIMessage] = (AIMessage(content="answer"),),
        respond: Optional[Callable[[list[BaseMessage]], AIMessage]] = None,
        fail_on_call: Optional[int] = None,
    ) -> ChatRequest:
        """Run one request to its end.

        Args:
            status: The session's status in GitLab when the request arrives, which decides the kind of entry.
            goal: The message the client sent, or nothing for a reconnect.
            responses: What the model answers, call by call.
            respond: Answers each model call from what it reads, in place of `responses`.
            fail_on_call: The number of the model call that fails, counted from 1.
        """
        model = ScriptedModel(
            responses=list(responses),
            respond=respond,
            fail_on_call=fail_on_call,
        )
        flow = template_chat_flow(
            model, SESSION, toolset=["run_command"] if self.tools else []
        )
        # The flow reads GitLab through the client its saver writes through.
        flow._http_client = cast(Any, self.rails)
        # Tool governance is not what these requests are about.
        flow._merge_governance_policies = AsyncMock()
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
                AsyncMock(return_value=_tools_registry(self.tools)),
            ),
            patch.object(UserInterface, "send_event", record_and_send),
        ):
            await flow.run(goal)

        return request
