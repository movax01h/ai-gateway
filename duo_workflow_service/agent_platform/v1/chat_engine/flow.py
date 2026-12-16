from collections.abc import Collection
from datetime import datetime, timezone
from typing import Any, Callable, Final, Optional, Sequence, override
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.types import Command, StateSnapshot

from duo_workflow_service.agent_platform.core.inbox.message import (
    Answer,
    InboundMessage,
    InboxItem,
    InvalidInput,
    Notice,
    Recovery,
    User,
    inbound_message,
)
from duo_workflow_service.agent_platform.v1.chat_engine.client_context import (
    CLIENT_CONTEXT_CATEGORY,
    CLIENT_CONTEXT_SCHEMA,
    CLIENT_CONTEXT_VERSION_CONSTRAINT,
    client_context_notices,
)
from duo_workflow_service.agent_platform.v1.chat_engine.dispatch import (
    EntryEvent,
    EntryEventKind,
    EntryMode,
    EntryRejectedException,
    EntryTip,
    classify_entry,
)
from duo_workflow_service.agent_platform.v1.chat_engine.graph_builder import (
    ChatGraphBuilder,
)
from duo_workflow_service.agent_platform.v1.flows.base import Flow
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.graph_builder import FlowGraphBuilder
from duo_workflow_service.agent_platform.v1.state import FlowStateKeys
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    CheckpointSourceEnum,
    WorkflowStatusEventEnum,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.message_ingestion import (
    attached_document_blocks,
    is_attached_document,
)
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
)
from duo_workflow_service.workflows.abstract_workflow import GraphInvocation
from duo_workflow_service.workflows.type_definitions import AdditionalContext

__all__ = ["ChatFlow"]

# The path of ``Flow`` that each delegated mode takes. ``ChatFlow`` names it
# rather than passing on the status event Rails derived: a reconnect while an
# approval waits arrives as RESUME, and resuming it with no answer would fail.
_FLOW_PATH: Final = {
    EntryMode.RESUME: WorkflowStatusEventEnum.RESUME,
    EntryMode.RETRY: WorkflowStatusEventEnum.RETRY,
}


_NO_QUEUED_MESSAGE: Final = "No message is waiting for this session."


class ChatFlow(Flow):
    """The chat engine: a boundary policy over the shared executor for chat-partial flows.

    ``Flow`` and ``FlowGraphBuilder`` run the turn, and every component is the
    shared class ambient flows use. ``ChatFlow`` owns the conversational
    boundary and nothing else: where a turn ends (the graph builder), where it
    begins (entry classification once the graph is compiled), and how a user
    message is delivered when it crosses. What waits inside a turn is ``Flow``'s.
    A turn that stopped, failed or lost its run is over where it ended, and the
    session rolls forward: the next message starts a turn from the tip.
    The registry routes a chat-partial version here when its prompts declare
    the ``template`` format, and fills the flow-level fields the builder needs;
    the chat-surface defaults are ``AgentComponent``'s own under the
    ``chat-partial`` environment.

    See ``docs/flow_registry/chat_engine.md``.
    """

    def __init__(self, *, config: FlowConfig, **kwargs: Any):
        # Keyword-only: the registry binds ``config`` through ``functools.partial``
        # and the server passes every other argument by keyword.
        super().__init__(config=config, **kwargs)

    @override
    def _graph_builder(self, tools_registry: ToolsRegistry) -> FlowGraphBuilder:
        return ChatGraphBuilder(
            tools_registry=tools_registry,
            prompt_registry=self._flow_prompt_registry,
            schema_registry=self._flow_schema_registry,
            workflow_id=self._workflow_id,
            workflow_type=self._workflow_type,
            user=self._user,
            internal_event_client=self._internal_event_client,
            catalog_items=self._catalog_items,
            allow_agent_to_request_user=self._workflow_config.get(
                "allow_agent_to_request_user", False
            ),
            web_search_blocked_domains=self._workflow_config.get(
                "web_search_denied_domains", []
            ),
        )

    @override
    def _resolve_resume_checkpoint_ts(self) -> Optional[str]:
        # A pinned checkpoint takes a message only, as plain graph input, so
        # LangGraph forks from it instead of skipping time travel.
        return self._resume_checkpoint_ts

    @override
    async def _resolve_stop_recovery(
        self, checkpointer: BaseCheckpointSaver
    ) -> tuple[Optional[CheckpointTuple], WorkflowStatusEventEnum]:
        """Leave a stopped session where it stopped: the entry continues from the tip, and classification places it."""
        return None, WorkflowStatusEventEnum.RETRY

    @override
    async def _resolve_graph_invocation(
        self,
        *,
        compiled_graph: Any,
        graph_config: RunnableConfig,
        goal: str,
        status_event: str,
        checkpoint_tuple: Any,
    ) -> GraphInvocation:
        """Classify the entry, keep what belongs to the boundary, and hand ``Flow`` everything that waits in a turn.

        A START status event that carries a message is the first message of a session with no checkpoints. Anything
        else goes through the table. The parent restarts a pinned input checkpoint as START so its input applies
        once, and the table takes its message as a pinned TURN.

        A turn that stopped, failed or lost its run is recovered: the nodes the tip still had to run run again, with the
        message in the run's inbox. The entry applies the message's context and transcript entry as one update, and no
        node is named, so a flow of many components resumes at the one the turn was in.

        A recovery from LangGraph's pre-run input checkpoint is a TURN: the turn stopped before its first node, and
        plain input drops the input that checkpoint still queues. A TURN from an input checkpoint that holds no turn
        starts the session. That is the first turn's, pinned or left at the tip by a first turn that ended before its
        first step was saved, so the message brings the session's initial state with it.

        A retry there starts the session too: replaying that checkpoint streams its empty state and runs nothing, because
        LangGraph doesn't replay the input it queues. A retry that carries the message comes as START, because the parent
        restarts an unpinned retry at the first input checkpoint, and takes the shortcut above. One with no message
        delivers the queued mailbox rows, and without the mailbox it is rejected as a blank message.
        """
        event = EntryEvent.from_request(
            has_user_content=bool(goal),
            decision=self._decision(),
            pinned=self._resume_checkpoint_ts is not None,
        )
        if (
            status_event == WorkflowStatusEventEnum.START
            and event.kind is EntryEventKind.MESSAGE
            and not event.pinned
        ):
            return await self._enter_with(
                goal, self._first_message_state, graph_config, compiled_graph
            )

        snapshot = await compiled_graph.aget_state(graph_config)
        checkpoint = await compiled_graph.checkpointer.aget_tuple(graph_config)
        tip = _entry_tip(snapshot, checkpoint)
        dispatch = classify_entry(
            tip,
            event,
            waiting_on_user=status_event == WorkflowStatusEventEnum.RESUME,
            rails_status=self._workflow_config["workflow_status"],
        )

        match dispatch.mode:
            case EntryMode.REJECT:
                raise EntryRejectedException(dispatch.reason)
            case EntryMode.RETRY if _starts_session(tip, snapshot):
                return await self._enter_with(
                    goal, self._first_message_state, graph_config, compiled_graph
                )
            case EntryMode.RESUME | EntryMode.RETRY:
                return await super()._resolve_graph_invocation(
                    compiled_graph=compiled_graph,
                    graph_config=graph_config,
                    goal=goal,
                    status_event=_FLOW_PATH[dispatch.mode],
                    checkpoint_tuple=checkpoint_tuple,
                )
            case EntryMode.START:
                return await self._enter_with(
                    goal, self._first_message_state, graph_config, compiled_graph
                )
            case EntryMode.TURN:
                return await self._start_turn(
                    goal, graph_config, tip, snapshot, compiled_graph
                )
            case EntryMode.RECOVER_TURN:
                return await self._recover_turn(
                    goal, graph_config, tip, snapshot, compiled_graph
                )

    async def _start_turn(
        self,
        goal: str,
        graph_config: RunnableConfig,
        tip: Optional[EntryTip],
        snapshot: StateSnapshot,
        compiled_graph: Any,
    ) -> GraphInvocation:
        """Start a turn with plain graph input, which drops what the checkpoint still had to run.

        An input checkpoint that holds no turn starts the session instead: a new input drops the state queued there,
        so the message brings the session's initial state with it.
        """
        if _starts_session(tip, snapshot):
            return await self._enter_with(
                goal, self._first_message_state, graph_config, compiled_graph
            )
        return await self._enter_with(
            goal, self._message_input, graph_config, compiled_graph
        )

    async def _recover_turn(
        self,
        goal: str,
        graph_config: RunnableConfig,
        tip: Optional[EntryTip],
        snapshot: StateSnapshot,
        compiled_graph: Any,
    ) -> GraphInvocation:
        """Recover a turn that stopped, failed or lost its run: continue the tip, with ``Recovery`` beside the message.

        A turn that stopped before its first node left LangGraph's pre-run input checkpoint at the tip, so it ran
        nothing and there is nothing to continue: the message starts a turn there. A ``Command`` would be wrong, because
        that checkpoint still queues the stopped turn's input, and LangGraph applies the input after the ``Command``'s
        update, so the stopped turn's status, context and transcript entry would win over the recovery's. Plain input
        drops it. An input checkpoint that holds no turn starts the session, as for a first message.
        """
        if tip is not None and tip.pre_run_input:
            return await self._start_turn(
                goal, graph_config, tip, snapshot, compiled_graph
            )
        return await self._enter_with(
            goal, self._recovery_input, graph_config, compiled_graph, recovering=True
        )

    async def _enter_with(
        self,
        goal: str,
        graph_input_for: Callable[[str, Sequence[str]], dict[str, Any] | Command],
        graph_config: RunnableConfig,
        compiled_graph: Any,
        *,
        recovering: bool = False,
    ) -> GraphInvocation:
        """Enter the graph with a message, delivered through the run's inbox like any other input.

        On the mailbox the run takes the queued rows and never delivers ``goal``, so it does not check ``goal`` either,
        and the USER entries are the rows'. An entry that finds no row is rejected: delivering ``goal`` would deliver
        the message again. Without the mailbox the message is made from ``goal``, and one it refuses is rejected before
        the run starts. A recovery's ``Recovery`` goes beside the message, or beside the rows.

        What the client said about the request's situation goes into the same inbox as a notice, in arrival order: before
        the message it came with, and after the rows, which were queued before the request. Each recipient of the
        message or the rows gets it, so every agent that claims one of them claims the notice too.

        Raises:
            EntryRejectedException: When the message can't be delivered, or no row is queued for it.
            InvalidRequestException: When the rows can't be listed, or one of them can't be delivered.
        """
        beside: list[InboxItem] = (
            [Recovery(id=f"recover-{uuid4()!s}")] if recovering else []
        )
        rows = await self._mailbox_rows(compiled_graph)
        if rows is None:
            # Made first, so a message it refuses is rejected before anything else reads it.
            message = self._message(goal)
            return self._with_inbox(
                GraphInvocation(graph_input_for(goal, [goal]), graph_config),
                [*self._notices([message]), message, *beside],
            )

        if not rows.messages:
            raise EntryRejectedException(_NO_QUEUED_MESSAGE)
        if documents := attached_document_blocks(self._additional_context):
            # A row carries text only. The request's envelopes can't stand in: on this path GitLab sends a resumed
            # run the envelopes of the run before, so a document put on a row would come back with every reply.
            self.log.warning(
                "The request's attached documents are dropped: mailbox messages carry text only",
                workflow_id=self._workflow_id,
                dropped_documents=len(documents),
            )
        delivered = [row.text for row in rows.messages]
        if goal not in delivered:
            # The rows win. A goal that is none of them means GitLab and the client disagree on
            # the turn's message. More rows are fine: one an earlier job never delivered goes too.
            self.log.warning(
                "The request's goal is none of the queued mailbox messages",
                workflow_id=self._workflow_id,
                queued_messages=len(delivered),
            )
        # Arrival order: the rows were written before this request, so its notice comes after them. Once clients write
        # notices to the mailbox, they set the order themselves, so context text must not rely on its position.
        return self._with_inbox(
            GraphInvocation(graph_input_for(goal, delivered), graph_config),
            [*self._notices(rows.messages), *beside],
            rows=rows,
        )

    def _decision(self) -> Optional[str]:
        if self._approval is None:
            return None
        return self._approval.WhichOneof("user_decision")

    def _message(self, goal: str) -> InboundMessage:
        """The message a request brought, which nothing waits for, the first included.

        The engine delivers and never renders. The message goes into the run's inbox, and the agent renders it once
        through its prompt's ``message`` block, into its own history.

        Args:
            goal: The request's text.

        Raises:
            EntryRejectedException: When the message can't be delivered, such as a blank one.
        """
        message = inbound_message(
            id=f"turn-{uuid4()!s}",
            # What the user attached is part of the message, so it never enters `context.inputs`.
            content=[
                {"type": "text", "text": goal},
                *attached_document_blocks(self._additional_context),
            ],
            sender=User(),
        )
        if isinstance(message, InvalidInput):
            raise EntryRejectedException(message.reason)

        return message

    def _declared_categories(self) -> Collection[str]:
        return self._config.input_json_schemas_by_category().keys()

    def _notices(self, messages: Sequence[InboundMessage]) -> list[Notice]:
        """The notices for the client context the request brought, addressed where the turn's messages go.

        Raises:
            NotifiableAgentException: When no client context satisfies the engine's version constraint.
            ValueError: When the one that does can't be read or doesn't match the engine's schema.
        """
        envelopes = [
            item
            for item in self._additional_context or []
            if item.category == CLIENT_CONTEXT_CATEGORY
        ]
        if not envelopes or CLIENT_CONTEXT_CATEGORY in self._declared_categories():
            return []
        payload = self._resolve_envelope_content(
            CLIENT_CONTEXT_CATEGORY,
            envelopes,
            CLIENT_CONTEXT_SCHEMA,
            CLIENT_CONTEXT_VERSION_CONSTRAINT,
        )
        return client_context_notices(
            payload,
            recipients=[
                None if isinstance(message, Answer) else message.recipient
                for message in messages
            ],
        )

    @override
    def _process_additional_context(
        self,
        additional_context: list[AdditionalContext],
        discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
    ) -> dict[str, Any]:
        """The envelopes a request brought, without what reaches the agent another way.

        The documents attached to the message stay with it (`_message` keeps them), and a client context reaches the
        agent as a notice instead.
        """
        additional_context = [
            item for item in additional_context if not is_attached_document(item)
        ]
        if CLIENT_CONTEXT_CATEGORY not in self._declared_categories():
            additional_context = [
                item
                for item in additional_context
                if item.category != CLIENT_CONTEXT_CATEGORY
            ]
        return super()._process_additional_context(
            additional_context, discarded_ui_chat_log
        )

    def _first_message_state(
        self, goal: str, delivered: Sequence[str]
    ) -> dict[str, Any]:
        # ``Flow``'s initial state, with the message's USER transcript entry in place of its "Starting Flow" entry.
        return {
            **self.get_workflow_state(goal),
            FlowStateKeys.UI_CHAT_LOG: [_user_entry(text) for text in delivered],
        }

    def _recovery_input(self, goal: str, delivered: Sequence[str]) -> Command:
        """A message recovering a turn that stopped, failed or lost its run, as one update to the state the tip holds.

        Not graph input: input makes LangGraph drop what the tip still had to run, and a `Command` leaves it. The
        update is written before any node runs, as a pending write on the tip, and reaches a checkpoint's stored state
        with the checkpoint saved after the first step.

        The status is ``RECOVERY``, not ``EXECUTION``. The approval's router reads the status, and ``EXECUTION`` would
        send the flow past an approval nobody gave, as it did when this entry wrote it. ``RECOVERY`` is what the nodes
        that would act on what the user interrupted read, and the agent that claims the message sets ``EXECUTION``
        again. No node is named, so a flow of many components resumes at the one the turn was in.

        The envelope inputs sent with the message refresh ``context.inputs``, and the message's USER entry joins the
        transcript. The agent that claims the message starts its own cycle budget again.
        """
        return Command(
            update={
                FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY.value,
                FlowStateKeys.CONTEXT: {
                    "inputs": self._process_additional_context(
                        self._additional_context or []
                    ),
                },
                FlowStateKeys.UI_CHAT_LOG: [_user_entry(text) for text in delivered],
                **self._catalog_items_update(),
            }
        )

    def _message_input(self, goal: str, delivered: Sequence[str]) -> dict[str, Any]:
        """A message starting a turn as plain graph input, at the boundary or on a checkpoint a client pinned.

        Plain input makes LangGraph drop what the checkpoint still had to run, a pending approval included, so the
        turn starts at the entry point with the state the checkpoint holds.

        The envelope inputs sent with the message refresh ``context.inputs``. The agent that claims the message starts
        its own cycle budget again.
        """
        return {
            FlowStateKeys.STATUS: WorkflowStatusEnum.EXECUTION.value,
            FlowStateKeys.CONTEXT: {
                "inputs": self._process_additional_context(
                    self._additional_context or []
                ),
            },
            FlowStateKeys.UI_CHAT_LOG: [_user_entry(text) for text in delivered],
            **self._catalog_items_update(),
        }


def _starts_session(tip: Optional[EntryTip], snapshot: StateSnapshot) -> bool:
    """Whether a message entering at the tip starts the session: the tip is an input checkpoint that holds no turn."""
    return tip is not None and tip.pre_run_input and _holds_no_turn(snapshot)


def _holds_no_turn(snapshot: StateSnapshot) -> bool:
    # A checkpoint from before the session's first node still reads every reducer channel at its empty default.
    return not any(snapshot.values.values())


def _entry_tip(
    snapshot: StateSnapshot, checkpoint: Optional[CheckpointTuple]
) -> Optional[EntryTip]:
    if checkpoint is None:
        return None
    channel_values = checkpoint.checkpoint.get("channel_values", {})
    return EntryTip(
        next_nodes=snapshot.next,
        channels=frozenset(channel_values),
        pre_run_input=(checkpoint.metadata or {}).get("source")
        == CheckpointSourceEnum.INPUT,
        status=channel_values.get(FlowStateKeys.STATUS),
    )


def _user_entry(text: str) -> UiChatLog:
    return UiChatLog(
        message_type=MessageTypeEnum.USER,
        content=text,
        message_id=f"user-{uuid4()!s}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        status=ToolStatus.SUCCESS,
        correlation_id=None,
        tool_info=None,
        additional_context=None,
        message_sub_type=None,
    )
