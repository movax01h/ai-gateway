from typing import Any, Callable, NamedTuple, Optional, Self

import structlog
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from pydantic import ValidationError

from duo_workflow_service.agent_platform.core.inbox import (
    Address,
    Component,
    Message,
    RunInbox,
    TextPart,
    uses_inbox,
)
from duo_workflow_service.agent_platform.node_naming import component_name_from_node
from duo_workflow_service.agent_platform.v1.components.agent.framework_messages import (
    FRAMEWORK_WRITTEN_KWARG,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    is_recovering,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.delegate_task import (
    DelegateTask,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.ui_log import (
    UILogEventsSupervisor,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.state.base import RuntimeIOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities import build_tool_info
from duo_workflow_service.tracking.subagent_delegation import (
    DelegationRejectionReason,
    SubagentDelegationTracker,
)

# Factory that builds a subsession-scoped conversation-history IOKey given the
# subagent type name and subsession ID.  Defined as a named type so callers
# can annotate constructor parameters without importing Callable directly.
SubsessionHistoryKeyFactory = Callable[[str, int], IOKey]

SUBSESSION_KEY_SEPARATOR = "__"

# UI log text for a rejected delegate_task call the LLM can correct by itself.
_DELEGATION_FAILED_UI_MESSAGE = "The task could not be delegated due to an error."

log = structlog.stdlib.get_logger("delegation_node")


class ExtractedDelegateCall(NamedTuple):
    """A single delegate_task tool call extracted and parsed from supervisor history.

    Attributes:
        call_id: The tool call ID, used to match the corresponding ToolMessage response.
        delegation: The parsed DelegateTask instance containing subagent_name,
            subsession_id, and prompt.
    """

    call_id: str
    delegation: DelegateTask


class SubsessionResult(NamedTuple):
    """Result of starting or resuming a subagent subsession.

    Attributes:
        subsession_id: The ID of the subsession (new or resumed).
        new_max_id: The updated maximum subsession ID.  For new subsessions
            this equals ``subsession_id``; for resumed ones it is unchanged.
        state_updates: All state writes produced by the subsession processing,
            ready to be merged into the graph state by ``run()``.  For new
            subsessions this includes both the empty conversation-history write
            and the subsession-scoped goal IOKey write; for resumed subsessions
            it contains the updated conversation history with the new
            HumanMessage appended.
    """

    subsession_id: int
    new_max_id: int
    state_updates: dict[str, Any]


class DelegationFatalError(Exception):
    """Unrecoverable delegation error indicating a graph wiring or state corruption bug.

    These errors propagate up and stop execution — they should never occur during normal operation and cannot be
    meaningfully handled by the LLM.
    """


class DelegationError(Exception):
    """Recoverable delegation error that the supervisor LLM can react to.

    Carries ``call_ids`` — the IDs of all delegate_task tool calls that need a
    ToolMessage response.  Normally this is a single-element list, but when the
    LLM issues multiple delegate_task calls in one turn ``run()`` must respond
    with one ToolMessage per call to satisfy the AIMessage/ToolMessage pairing
    requirement.

    Also carries ``reason``, the coarse cause reported to analytics, so the
    emit site does not have to re-derive it from the message text.

    The message is the content of the ToolMessage the LLM receives.
    ``ui_message`` is the content of the UI log entry: a short text for the
    user, without the LLM's instructions.
    """

    def __init__(
        self,
        message: str,
        call_ids: list[str],
        reason: DelegationRejectionReason,
        ui_message: str,
    ) -> None:
        super().__init__(message)
        self.call_ids = call_ids
        self.reason = reason
        self.ui_message = ui_message

    @classmethod
    def from_invalid_args(
        cls,
        error: ValidationError | TypeError,
        call_id: str,
        available_subagents: list[str],
    ) -> Self:
        """Build the error for delegate_task arguments that fail to parse.

        When the only problem is a subagent name that is not available, the LLM is told the available names, and the
        UI log entry's content names the unavailable subagent. Any other failure is passed to the LLM in pydantic's words,
        and the UI log entry's content is ``_DELEGATION_FAILED_UI_MESSAGE``.

        Args:
            error: The failure raised while building the delegate_task model from the call's arguments.
            call_id: ID of the delegate_task tool call.
            available_subagents: Names of the subagents the supervisor can delegate to.

        Returns:
            The error to raise for the call.
        """
        errors = error.errors() if isinstance(error, ValidationError) else []
        if (
            len(errors) == 1
            and errors[0]["loc"] == ("subagent_name",)
            and errors[0]["type"] == "enum"
        ):
            unavailable = (
                f"Subagent '{errors[0]['input']}' is not available in this session."
            )
            available = ", ".join(f"'{name}'" for name in available_subagents)
            return cls(
                f"{unavailable} The available subagents are: {available}.",
                call_ids=[call_id],
                reason=DelegationRejectionReason.INVALID_ARGS,
                ui_message=unavailable,
            )

        return cls(
            f"Invalid delegate_task arguments: {error}",
            call_ids=[call_id],
            reason=DelegationRejectionReason.INVALID_ARGS,
            ui_message=_DELEGATION_FAILED_UI_MESSAGE,
        )


class DelegationNode:  # pylint: disable=too-many-instance-attributes
    """Handles delegate_task tool calls from the supervisor.

    Responsibilities:
    - Assigns or validates subsession IDs
    - For new subsessions: writes the delegation prompt to the subsession-scoped goal IOKey;
        conversation history starts empty (subagent reads goal via inputs)
    - For resumed subsessions: appends a HumanMessage to the existing conversation history
    - In a run with an inbox, for a subagent whose prompt renders messages: puts the delegation in the
        run's inbox as a message for the subagent's agent to claim, and appends nothing to a resumed
        subsession's history. Nothing about the message is stored: a subagent that finds nothing to
        claim when its delegation starts reads a new subsession's task from its goal, and hands any
        other back as an undelivered delegation, to be made again.
    - Sets the active subsession context
    - Tracks delegation count for safety limits
    - Emits a ``delegation`` UI log entry for each successful delegation
    - Emits a ``delegation_error`` UI log entry for each recoverable delegation failure
    - Emits a ``duo_workflow_subagent_delegated`` internal event for each successful delegation

    Routing after this node is handled by
    ``SupervisorAgentComponent._delegation_router``, which owns all routing
    decisions for the supervisor graph.

    All state interactions are performed exclusively through ``IOKey`` instances,
    following the Flow Registry guideline of avoiding direct state dictionary access.
    """

    MESSAGE_SUB_TYPE = "delegation"
    MESSAGE_SUB_TYPE_ERROR = "delegation_error"

    def __init__(
        self,
        *,
        name: str,
        max_delegations: Optional[int],
        delegate_task_cls: type[DelegateTask],
        delegation_count_key: IOKey,
        active_subsession_key: IOKey,
        active_subagent_name_key: IOKey,
        max_subsession_id_key: IOKey,
        supervisor_history_key: RuntimeIOKey,
        # The subsession history includes subsession id
        # within IOKey. This node is responsible for resolving new
        # active subsession id (either assigns new id value
        # or selects one to resume), therefore at the execution time
        # active subsession id is not present within graph state
        # which prevents RuntimeIOKey abstraction from being applicable
        # in this case
        subsession_history_key_factory: SubsessionHistoryKeyFactory,
        subsession_goal_key_factory: Callable[[str, int], IOKey],
        # Whether a subagent takes its delegation as a message, which only a
        # prompt with a `message` block renders. Asked when a delegation is
        # processed, once every subagent is attached.
        delivers_as_message: Callable[[str], bool],
        ui_history: UIHistory,
        tracker: SubagentDelegationTracker,
    ):
        self.name = name
        self._max_delegations = max_delegations
        self._delegate_task_cls = delegate_task_cls
        self._delegation_count_key = delegation_count_key
        self._active_subsession_key = active_subsession_key
        self._active_subagent_name_key = active_subagent_name_key
        self._max_subsession_id_key = max_subsession_id_key
        self._supervisor_history_key = supervisor_history_key
        self._subsession_history_key_factory = subsession_history_key_factory
        self._subsession_goal_key_factory = subsession_goal_key_factory
        self._delivers_as_message = delivers_as_message
        self._ui_history = ui_history
        self._tracker = tracker

    async def run(
        self,
        state: FlowState,
        runtime: Optional[Runtime[Optional[RunInbox]]] = None,
    ) -> dict[str, Any]:
        """Process a delegate_task tool call from the supervisor."""
        supervisor_history_key = self._supervisor_history_key.to_iokey(state)
        supervisor_history = supervisor_history_key.value_from_state(state) or []
        delegate_tool_title: str = self._delegate_task_cls.tool_title

        try:
            call_id, delegation = self._extract_delegate_call(
                supervisor_history, supervisor_history_key
            )

            delegation_count = self._delegation_count_key.value_from_state(state) or 0
            max_subsession_id = self._max_subsession_id_key.value_from_state(state) or 0

            if (
                self._max_delegations is not None
                and delegation_count >= self._max_delegations
            ):
                raise DelegationError(
                    f"Maximum delegation limit ({self._max_delegations}) reached. "
                    f"You must call final_response_tool to complete the workflow.",
                    call_ids=[call_id],
                    reason=DelegationRejectionReason.LIMIT_REACHED,
                    ui_message="The delegation limit was reached.",
                )

            subagent_name = str(delegation.subagent_name)

            if delegation.subsession_id is None:
                subsession_result = self._start_new_subsession(
                    state=state,
                    max_subsession_id=max_subsession_id,
                    subagent_name=subagent_name,
                    prompt=delegation.prompt,
                    call_id=call_id,
                    runtime=runtime,
                )
            else:
                subsession_result = self._resume_subsession(
                    state=state,
                    subsession_id=delegation.subsession_id,
                    subagent_name=subagent_name,
                    max_subsession_id=max_subsession_id,
                    prompt=delegation.prompt,
                    call_id=call_id,
                    runtime=runtime,
                )

        except DelegationError as e:
            supervisor_key_id = (
                f"{supervisor_history_key.target}:{supervisor_history_key.subkeys}"
            )
            log.warning(str(e), supervisor=supervisor_key_id)

            # One event per rejection, not per call id: this supervisor makes at
            # most one delegation decision per turn, and a turn-level rejection
            # (mixed/parallel calls) spans call ids that are not all delegations.
            self._tracker.rejected(reason=e.reason)

            # Emit a tool-type UI log entry for the delegation error so that
            # the client's ui_chat_log contains a non-agent entry after the
            # supervisor's reasoning message.  This advances the client-side
            # message counter past the reasoning entry, preventing it from
            # being re-emitted as a new message on every streaming checkpoint.
            self._ui_history.log.error(
                e.ui_message,
                event=UILogEventsSupervisor.ON_DELEGATION_ERROR,
                message_sub_type=self.MESSAGE_SUB_TYPE_ERROR,
                tool_info=build_tool_info(delegate_tool_title, {}),
                message_id=e.call_ids[0],
                subsession_id=None,
            )
            ui_updates = self._ui_history.pop_state_updates()

            # One ToolMessage per call ID — required because every tool call in an
            # AIMessage must be matched by a corresponding ToolMessage.
            error_messages = [
                ToolMessage(content=str(e), tool_call_id=call_id)
                for call_id in e.call_ids
            ]
            return merge_nested_dict(
                supervisor_history_key.to_nested_dict(
                    supervisor_history + error_messages
                ),
                ui_updates,
            )

        is_resume = delegation.subsession_id is not None
        new_delegation_count = delegation_count + 1

        log.info(
            "Delegating task",
            supervisor=f"{supervisor_history_key.target}:{supervisor_history_key.subkeys}",
            subagent_name=subagent_name,
            subsession_id=subsession_result.subsession_id,
            delegation_count=new_delegation_count,
            is_resume=is_resume,
        )

        self._tracker.delegated(
            subagent_name=subagent_name,
            subsession_id=subsession_result.subsession_id,
            is_resume=is_resume,
            delegation_count=new_delegation_count,
        )

        delegate_args = {
            "subagent_name": subagent_name,
            "session_id": subsession_result.subsession_id,
            "prompt": delegation.prompt,
        }
        self._ui_history.log.success(
            "",
            event=UILogEventsSupervisor.ON_DELEGATION,
            message_sub_type=self.MESSAGE_SUB_TYPE,
            tool_info=build_tool_info(delegate_tool_title, delegate_args),
            message_id=call_id,
            subsession_id=None,
        )

        context_updates: dict[str, Any] = {}
        for iokey, value in (
            (self._max_subsession_id_key, subsession_result.new_max_id),
            (self._active_subsession_key, subsession_result.subsession_id),
            (self._active_subagent_name_key, subagent_name),
            (self._delegation_count_key, new_delegation_count),
        ):
            context_updates = merge_nested_dict(
                context_updates,
                iokey.to_nested_dict(value),
            )

        state_updates = merge_nested_dict(
            context_updates, subsession_result.state_updates
        )

        ui_updates = self._ui_history.pop_state_updates()
        state_updates = merge_nested_dict(state_updates, ui_updates)

        return state_updates

    def _extract_delegate_call(
        self,
        supervisor_history: list[BaseMessage],
        supervisor_history_key: IOKey,
    ) -> ExtractedDelegateCall:
        """Extract and parse the delegate_task tool call from supervisor history.

        Covers the full pipeline: validate history → validate last message →
        find tool call → parse arguments.

        Returns an ``ExtractedDelegateCall`` on success.
        Raises ``DelegationFatalError`` for state/wiring bugs.
        Raises ``DelegationError`` for recoverable parse failures.
        """
        if not supervisor_history:
            raise DelegationFatalError(
                f"No conversation history found for supervisor "
                f"{supervisor_history_key.target}:{supervisor_history_key.subkeys}"
            )

        last_message = supervisor_history[-1]
        if not isinstance(last_message, AIMessage):
            raise DelegationFatalError(
                f"Last message for supervisor "
                f"{supervisor_history_key.target}:{supervisor_history_key.subkeys} "
                f"is not AIMessage"
            )

        tool_title: str = self._delegate_task_cls.tool_title
        tool_calls = last_message.tool_calls or []
        all_tool_call_ids: list[str] = []
        for tc in tool_calls:
            assert isinstance(tc["id"], str), "Tool call id must be a string"
            all_tool_call_ids.append(tc["id"])

        delegate_calls = [tc for tc in tool_calls if tc["name"] == tool_title]

        if not delegate_calls:
            raise DelegationFatalError(
                f"No {tool_title} tool call found in "
                f"{supervisor_history_key.target}:{supervisor_history_key.subkeys}"
            )

        if len(tool_calls) > len(delegate_calls):
            # Other tool calls are mixed with delegate_task in the same turn.
            # This is not allowed — delegate_task must be the only tool call.
            # Every call in the AIMessage must receive a corresponding ToolMessage.
            other_names = sorted(
                {tc["name"] for tc in tool_calls if tc["name"] != tool_title}
            )
            raise DelegationError(
                f"You mixed {tool_title} with other tool calls ({', '.join(other_names)}) "
                f"in a single turn. When delegating, {tool_title} must be the only tool "
                f"call. Please retry using only {tool_title}.",
                call_ids=all_tool_call_ids,
                reason=DelegationRejectionReason.MIXED_TOOL_CALLS,
                ui_message=_DELEGATION_FAILED_UI_MESSAGE,
            )

        if len(delegate_calls) > 1:
            # Parallel delegation is not supported — subagents execute sequentially.
            # Every call in the AIMessage must receive a corresponding ToolMessage,
            # so we collect all call IDs and let run() fan out one ToolMessage each.
            raise DelegationError(
                f"You called {tool_title} {len(delegate_calls)} times in a single turn. "
                f"Parallel delegation is not supported — "
                f"you must delegate to one subagent at a time. "
                f"Please call {tool_title} again with a single delegation.",
                call_ids=all_tool_call_ids,
                reason=DelegationRejectionReason.PARALLEL_CALL,
                ui_message=_DELEGATION_FAILED_UI_MESSAGE,
            )

        raw_call = delegate_calls[0]
        assert isinstance(raw_call["id"], str), "Tool call id must be a string"
        call_id: str = raw_call["id"]
        try:
            delegation = self._delegate_task_cls(**raw_call["args"])
        except (ValidationError, TypeError) as e:
            raise DelegationError.from_invalid_args(
                e, call_id, self._delegate_task_cls.subagent_names()
            ) from e

        return ExtractedDelegateCall(call_id=call_id, delegation=delegation)

    def _start_new_subsession(
        self,
        *,
        state: FlowState,
        max_subsession_id: int,
        subagent_name: str,
        prompt: str,
        call_id: str,
        runtime: Optional[Runtime[Optional[RunInbox]]],
    ) -> SubsessionResult:
        """Start a new subsession with an empty conversation history.

        Writes the delegation prompt to the subsession-scoped goal IOKey
        (``context:<supervisor>__<subagent>__<id>/goal``) so the subagent reads
        it as its ``{{goal}}`` template variable.  No ``HumanMessage`` is seeded
        into the conversation history — the subagent starts fresh and receives
        the goal through its prompt inputs.

        Returns a ``SubsessionResult`` with ``subsession_id == new_max_id``
        (both equal ``max_subsession_id + 1``) and ``state_updates`` containing
        only the subsession-scoped goal IOKey write. A subagent that renders
        messages also gets the delegation in the run's inbox.  The conversation history
        for the new subsession is implicitly empty (no key exists in state yet),
        so no explicit empty-list write is needed.

        Note: for a new subsession ``subsession_id == new_max_id``, whereas for
        a resumed subsession they differ (``new_max_id`` stays unchanged).  The
        uniform return type keeps the call-site consistent for both branches.
        """
        subsession_id = max_subsession_id + 1
        goal_iokey = self._subsession_goal_key_factory(subagent_name, subsession_id)
        self._deliver(
            state=state,
            runtime=runtime,
            subagent_name=subagent_name,
            call_id=call_id,
            prompt=prompt,
        )
        return SubsessionResult(
            subsession_id=subsession_id,
            new_max_id=subsession_id,
            state_updates=goal_iokey.to_nested_dict(prompt),
        )

    def _deliver(
        self,
        *,
        state: FlowState,
        runtime: Optional[Runtime[Optional[RunInbox]]],
        subagent_name: str,
        call_id: str,
        prompt: str,
    ) -> bool:
        """Say whether a delegation goes to its subagent as a message, and put it in the run's inbox when it does.

        Only a run with an inbox delivers one, and only to a subagent whose prompt renders messages. The message's ID
        is the ``delegate_task`` call's.

        A run that is recovering a turn puts nothing. The subagent steps aside there without claiming, so the message
        would stay in the inbox and the agent would claim it with the next delegation.

        Nothing about it is stored. A run that stops before the subagent renders it loses it, and the subagent tells:
        its delegation starts with nothing to claim. It reads a new subsession's task from its goal, and hands any
        other delegation back as undelivered.
        """
        if not uses_inbox(runtime):
            return False
        if not self._delivers_as_message(subagent_name):
            return False
        if is_recovering(state):
            return True

        runtime.context.put(
            Message(
                id=call_id,
                content=(TextPart(type="text", text=prompt),),
                sender=Component(name=component_name_from_node(self.name) or self.name),
                recipient=str(Address.of(subagent_name)),
            )
        )
        return True

    def _resume_subsession(
        self,
        *,
        state: FlowState,
        subsession_id: int,
        subagent_name: str,
        max_subsession_id: int,
        prompt: str,
        call_id: str,
        runtime: Optional[Runtime[Optional[RunInbox]]],
    ) -> SubsessionResult:
        """Resume an existing subsession, appending the new prompt as a HumanMessage.

        A subagent that renders messages gets the prompt in the run's inbox instead, and nothing is appended: the
        subagent's agent renders it into the history.

        Returns a ``SubsessionResult`` with ``new_max_id`` unchanged and
        ``state_updates`` containing the updated conversation history, or nothing for a delivered message.
        Raises ``DelegationError`` for recoverable failures (invalid ID, missing history).
        """
        if subsession_id < 1 or subsession_id > max_subsession_id:
            raise DelegationError(
                f"Invalid subsession ID {subsession_id}. "
                f"Valid range: 1 to {max_subsession_id}",
                call_ids=[call_id],
                reason=DelegationRejectionReason.INVALID_SUBSESSION,
                ui_message=_DELEGATION_FAILED_UI_MESSAGE,
            )

        subsession_history_iokey = self._subsession_history_key_factory(
            subagent_name, subsession_id
        )
        existing_history: list[BaseMessage] = (
            subsession_history_iokey.value_from_state(state) or []
        )

        # A subsession whose first delegation ended before its agent rendered it has a goal and no history yet. Only a
        # delegation that went as a message ends that way.
        ended_before_a_render = (
            uses_inbox(runtime)
            and self._delivers_as_message(subagent_name)
            and bool(
                self._subsession_goal_key_factory(
                    subagent_name, subsession_id
                ).value_from_state(state)
            )
        )
        if not existing_history and not ended_before_a_render:
            raise DelegationError(
                f"No conversation history found for subsession {subsession_id} "
                f"(subagent_name: {subagent_name}). The subsession may belong to "
                f"a different subagent.",
                call_ids=[call_id],
                reason=DelegationRejectionReason.INVALID_SUBSESSION,
                ui_message=_DELEGATION_FAILED_UI_MESSAGE,
            )

        if self._deliver(
            state=state,
            runtime=runtime,
            subagent_name=subagent_name,
            call_id=call_id,
            prompt=prompt,
        ):
            return SubsessionResult(
                subsession_id=subsession_id,
                new_max_id=max_subsession_id,
                state_updates={},
            )

        return SubsessionResult(
            subsession_id=subsession_id,
            new_max_id=max_subsession_id,
            state_updates=subsession_history_iokey.to_nested_dict(
                existing_history
                + [
                    # The supervisor wrote it, so the auto mode classifier never reads it as the user's reply.
                    HumanMessage(
                        content=prompt,
                        additional_kwargs={FRAMEWORK_WRITTEN_KWARG: True},
                    )
                ]
            ),
        )
