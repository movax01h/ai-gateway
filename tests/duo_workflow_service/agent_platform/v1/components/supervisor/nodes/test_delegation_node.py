"""Test suite for DelegationNode."""

from typing import Optional
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from duo_workflow_service.agent_platform.core.inbox import (
    Component,
    Message,
    RunInbox,
    TextPart,
)
from duo_workflow_service.agent_platform.experimental.components.supervisor.delegate_task import (
    DelegateTask,
)
from duo_workflow_service.agent_platform.experimental.state import FlowStateKeys
from duo_workflow_service.agent_platform.v1.components.agent.framework_messages import (
    FRAMEWORK_WRITTEN_KWARG,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.nodes.delegation_node import (
    DelegationFatalError,
    DelegationNode,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.ui_log import (
    UILogEventsSupervisor,
)
from duo_workflow_service.entities.state import WorkflowStatusEnum
from lib.internal_events.event_enum import EventEnum

_VALID_ARGS = {"subagent_name": "developer", "prompt": "A"}


def _delegate_call(args, call_id="c1"):
    return {"id": call_id, "name": DelegateTask.tool_title, "args": args}


class TestDelegationNodeNewSession:
    """Tests for DelegationNode creating new sessions."""

    @pytest.fixture(name="delegation_node")
    def delegation_node_fixture(
        self,
        supervisor_name,
        max_delegations,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        return DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=max_delegations,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

    @pytest.mark.asyncio
    async def test_new_session_assigns_id_1(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
    ):
        """Test that a new session gets ID 1 when no prior sessions exist."""
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        result = await delegation_node.run(state)

        ctx = result[FlowStateKeys.CONTEXT]
        supervisor_ctx = ctx[supervisor_name]
        assert supervisor_ctx["max_subsession_id"] == 1
        assert supervisor_ctx["active_subsession"] == 1
        assert supervisor_ctx["active_subagent_name"] == developer_name
        assert supervisor_ctx["delegation_count"] == 1

    @pytest.mark.asyncio
    async def test_new_session_does_not_write_conversation_history(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
    ):
        """Test that a new session does not write an empty conversation history entry.

        The delegation prompt is written to the subsession-scoped goal IOKey instead of being seeded as a HumanMessage.
        The subagent reads the goal via its prompt inputs (RuntimeIOKey), not from conversation history. No explicit
        empty-list write is needed — the history is implicitly absent until the subagent runs.
        """
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        result = await delegation_node.run(state)

        session_key = f"{supervisor_name}__{developer_name}__1"
        # No conversation_history entry is written for a new subsession
        assert session_key not in result.get(FlowStateKeys.CONVERSATION_HISTORY, {})

    @pytest.mark.asyncio
    async def test_new_session_increments_from_existing(
        self,
        delegation_node,
        supervisor_name,
        ai_message_with_delegate,
        base_flow_state,
    ):
        """Test that new subsession ID increments from existing max_subsession_id."""
        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 3,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 2,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate],
        }

        result = await delegation_node.run(state)

        ctx = result[FlowStateKeys.CONTEXT][supervisor_name]
        assert ctx["max_subsession_id"] == 4
        assert ctx["active_subsession"] == 4
        assert ctx["delegation_count"] == 3

    @pytest.mark.asyncio
    async def test_new_session_writes_goal_to_subsession_key(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
    ):
        """Test that a new session writes the delegation prompt to the subsession-scoped goal IOKey."""
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        result = await delegation_node.run(state)

        # The goal should be written to context:<supervisor>__<subagent>__<subsession_id>/goal
        goal_key = f"{supervisor_name}__{developer_name}__1"
        ctx = result[FlowStateKeys.CONTEXT]
        assert ctx[goal_key]["goal"] == "Implement the feature"


class TestDelegationNodeResumeSession:
    """Tests for DelegationNode resuming existing sessions."""

    @pytest.fixture(name="delegation_node")
    def delegation_node_fixture(
        self,
        supervisor_name,
        max_delegations,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        return DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=max_delegations,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

    @pytest.mark.asyncio
    async def test_resume_appends_human_message(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        ai_message_with_delegate_resume,
        base_flow_state,
    ):
        """Test that resuming a session appends a HumanMessage to existing history."""
        session_key = f"{supervisor_name}__{developer_name}__1"
        existing_history = [HumanMessage(content="Original task")]

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate_resume],
            session_key: existing_history,
        }

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][session_key]
        assert len(history) == 2
        assert history[0].content == "Original task"
        assert isinstance(history[1], HumanMessage)
        assert history[1].content == "Fix the bug in the implementation"
        # The supervisor wrote it, so the auto mode classifier never reads it as the user's reply.
        assert history[1].additional_kwargs == {FRAMEWORK_WRITTEN_KWARG: True}

    @pytest.mark.asyncio
    async def test_resume_does_not_write_goal_key(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        ai_message_with_delegate_resume,
        base_flow_state,
    ):
        """Test that resuming a session does NOT write the goal to the subsession-scoped goal IOKey.

        For resumed sessions, the delegation prompt is appended as a HumanMessage to the conversation history instead.
        """
        session_key = f"{supervisor_name}__{developer_name}__1"
        goal_key = f"{supervisor_name}__{developer_name}__1"

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate_resume],
            session_key: [HumanMessage(content="Original task")],
        }

        result = await delegation_node.run(state)

        # Goal key should NOT be written for resumed sessions
        ctx = result.get(FlowStateKeys.CONTEXT, {})
        assert goal_key not in ctx

    @pytest.mark.asyncio
    async def test_resume_does_not_increment_max_id(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        ai_message_with_delegate_resume,
        base_flow_state,
    ):
        """Test that resuming a session does not increment max_subsession_id."""
        session_key = f"{supervisor_name}__{developer_name}__1"

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate_resume],
            session_key: [HumanMessage(content="Original task")],
        }

        result = await delegation_node.run(state)

        ctx = result[FlowStateKeys.CONTEXT][supervisor_name]
        assert ctx["max_subsession_id"] == 1

    @pytest.mark.asyncio
    async def test_resume_invalid_subsession_id_too_high(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        base_flow_state,
        delegate_tool_call_id,
    ):
        """Test that resuming with an ID higher than max returns error ToolMessage."""
        tool_call = {
            "id": delegate_tool_call_id,
            "name": DelegateTask.tool_title,
            "args": {
                "subagent_name": developer_name,
                "subsession_id": 5,
                "prompt": "Resume",
            },
        }
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [tool_call]

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_msg],
        }

        result = await delegation_node.run(state)

        # Should return error ToolMessage in supervisor history
        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        assert len(history) == 2  # original + error
        assert isinstance(history[-1], ToolMessage)
        assert "Invalid subsession ID 5" in history[-1].content

    @pytest.mark.asyncio
    async def test_resume_invalid_subsession_id_zero(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        base_flow_state,
        delegate_tool_call_id,
    ):
        """Test that resuming with subsession ID 0 returns error ToolMessage."""
        tool_call = {
            "id": delegate_tool_call_id,
            "name": DelegateTask.tool_title,
            "args": {
                "subagent_name": developer_name,
                "subsession_id": 0,
                "prompt": "Resume",
            },
        }
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [tool_call]

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_msg],
        }

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        assert isinstance(history[-1], ToolMessage)
        assert "Invalid subsession ID 0" in history[-1].content

    @pytest.mark.asyncio
    async def test_resume_nonexistent_history_returns_error(
        self,
        delegation_node,
        supervisor_name,
        ai_message_with_delegate_resume,
        base_flow_state,
    ):
        """Test that resuming a session with no history returns error ToolMessage."""
        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 0,
            }
        }
        # No session history exists for subsession 1
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate_resume],
        }

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        assert isinstance(history[-1], ToolMessage)
        assert "No conversation history found for subsession 1" in history[-1].content


class TestDelegationNodeDeliversADelegation:
    """In a run with an inbox, a subagent that renders messages gets its delegation there, and nothing is stored."""

    @pytest.fixture(name="delegation_node")
    def delegation_node_fixture(
        self,
        supervisor_name,
        max_delegations,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        def build(delivers_as_message: bool = True) -> DelegationNode:
            return DelegationNode(
                name=f"{supervisor_name}#delegation",
                max_delegations=max_delegations,
                delegate_task_cls=delegate_task_cls,
                delegation_count_key=delegation_count_key,
                active_subsession_key=active_subsession_key,
                active_subagent_name_key=active_subagent_name_key,
                max_subsession_id_key=max_subsession_id_key,
                supervisor_history_key=supervisor_history_runtime_key,
                subsession_history_key_factory=subsession_history_key_factory,
                subsession_goal_key_factory=subsession_goal_key_factory,
                delivers_as_message=lambda _: delivers_as_message,
                ui_history=ui_history,
                tracker=delegation_tracker,
            )

        return build

    @pytest.fixture(name="resumed_state")
    def resumed_state_fixture(
        self, base_flow_state, supervisor_name, developer_name, delegate_tool_call_id
    ):
        """A state whose supervisor delegates to subsession 1 again."""

        def state(
            prompt: str = "Fix the bug in the implementation",
            history: Optional[list] = None,
            goal: Optional[str] = None,
        ):
            resume = AIMessage(
                content="",
                tool_calls=[
                    _delegate_call(
                        {
                            "subagent_name": developer_name,
                            "subsession_id": 1,
                            "prompt": prompt,
                        },
                        delegate_tool_call_id,
                    )
                ],
            )
            subsession = f"{supervisor_name}__{developer_name}__1"
            context: dict = {supervisor_name: {"max_subsession_id": 1}}
            if goal is not None:
                context[subsession] = {"goal": goal}

            return {
                **base_flow_state,
                "context": context,
                "conversation_history": {
                    supervisor_name: [resume],
                    **(
                        {subsession: history}
                        if history is not None
                        else {subsession: [HumanMessage(content="Original task")]}
                    ),
                },
            }

        return state

    @staticmethod
    def _runtime(inbox: RunInbox) -> Runtime[RunInbox]:
        return Runtime[RunInbox](context=inbox)

    @pytest.mark.asyncio
    async def test_a_new_subsession_gets_its_delegation_in_the_inbox(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
        delegate_tool_call_id,
    ):
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]
        inbox = RunInbox()

        result = await delegation_node().run(state, self._runtime(inbox))

        assert inbox.peek() == (
            Message(
                id=delegate_tool_call_id,
                content=(TextPart(type="text", text="Implement the feature"),),
                sender=Component(name=supervisor_name),
                recipient=developer_name,
            ),
        )
        # Only the goal is stored, for whatever reads it.
        assert result[FlowStateKeys.CONTEXT][
            f"{supervisor_name}__{developer_name}__1"
        ] == {"goal": "Implement the feature"}

    @pytest.mark.asyncio
    async def test_a_resumed_subsession_gets_its_delegation_in_the_inbox_and_nothing_appended(
        self, delegation_node, resumed_state, supervisor_name, developer_name
    ):
        inbox = RunInbox()

        result = await delegation_node().run(resumed_state(), self._runtime(inbox))

        assert [message.text for message in inbox.peek()] == [
            "Fix the bug in the implementation"
        ]
        assert f"{supervisor_name}__{developer_name}__1" not in result.get(
            FlowStateKeys.CONVERSATION_HISTORY, {}
        )

    @pytest.mark.asyncio
    async def test_a_subsession_whose_first_delegation_ended_before_a_render_can_be_resumed(
        self, delegation_node, resumed_state
    ):
        # It has its goal and no history yet: a recovery ended the delegation before its agent rendered anything.
        inbox = RunInbox()

        await delegation_node().run(
            resumed_state(history=[], goal="Original task"), self._runtime(inbox)
        )

        assert [message.text for message in inbox.peek()] == [
            "Fix the bug in the implementation"
        ]

    @pytest.mark.parametrize("case", ["renders_no_messages", "no_inbox"])
    @pytest.mark.asyncio
    async def test_a_subsession_with_no_history_is_refused_as_before_when_nothing_is_delivered(
        self, delegation_node, resumed_state, supervisor_name, case
    ):
        # Only a delegation delivered as a message can end before a render and leave a goal with no history.
        runtime = None if case == "no_inbox" else self._runtime(RunInbox())

        result = await delegation_node(
            delivers_as_message=case != "renders_no_messages"
        ).run(resumed_state(history=[], goal="Original task"), runtime)

        refusal = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name][-1]
        assert "No conversation history found for subsession 1" in refusal.content

    @pytest.mark.parametrize(
        "resumed", [False, True], ids=["new_subsession", "resumed_subsession"]
    )
    @pytest.mark.asyncio
    async def test_a_recovering_run_delivers_nothing(
        self,
        delegation_node,
        supervisor_flow_state,
        resumed_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
        resumed,
    ):
        """The subagent steps aside while a turn is recovered, so a delegation put in the inbox then would stay there
        and be claimed with the next one."""
        if resumed:
            state = resumed_state()
        else:
            state = supervisor_flow_state
            state["conversation_history"][supervisor_name] = [ai_message_with_delegate]
        state["status"] = WorkflowStatusEnum.RECOVERY
        subsession = f"{supervisor_name}__{developer_name}__1"
        before = state["conversation_history"].get(subsession)
        inbox = RunInbox()

        result = await delegation_node().run(state, self._runtime(inbox))

        assert inbox.peek() == ()
        # Nothing is appended in its place either: the subagent won't read it.
        assert (
            result.get(FlowStateKeys.CONVERSATION_HISTORY, {}).get(subsession, before)
            == before
        )

    @pytest.mark.parametrize("case", ["renders_no_messages", "no_inbox"])
    @pytest.mark.asyncio
    async def test_a_delegation_that_isnt_delivered_as_a_message_is_appended_as_before(
        self, delegation_node, resumed_state, supervisor_name, developer_name, case
    ):
        prompt = "Fix the bug"
        inbox = RunInbox()
        runtime = None if case == "no_inbox" else self._runtime(inbox)

        result = await delegation_node(
            delivers_as_message=case != "renders_no_messages"
        ).run(resumed_state(prompt=prompt), runtime)

        assert inbox.peek() == ()
        assert result[FlowStateKeys.CONVERSATION_HISTORY][
            f"{supervisor_name}__{developer_name}__1"
        ] == [
            HumanMessage(content="Original task"),
            HumanMessage(
                content=prompt, additional_kwargs={FRAMEWORK_WRITTEN_KWARG: True}
            ),
        ]


class TestDelegationNodeErrorHandling:
    """Tests for DelegationNode error handling."""

    @pytest.fixture(name="delegation_node")
    def delegation_node_fixture(
        self,
        supervisor_name,
        max_delegations,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        return DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=max_delegations,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

    @pytest.mark.asyncio
    async def test_max_delegations_reached(
        self,
        supervisor_name,
        delegate_task_cls,
        ai_message_with_delegate,
        base_flow_state,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        """Test that exceeding max_delegations returns error ToolMessage."""
        node = DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=2,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 2,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 2,  # Already at max
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate],
        }

        result = await node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        assert isinstance(history[-1], ToolMessage)
        assert "Maximum delegation limit" in history[-1].content
        assert "final_response_tool" in history[-1].content

    @pytest.mark.asyncio
    async def test_none_max_delegations_does_not_enforce_limit(
        self,
        supervisor_name,
        developer_name,
        delegate_task_cls,
        ai_message_with_delegate,
        base_flow_state,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        """Test that None max_delegations imposes no delegation limit."""
        node = DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=None,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

        # Set delegation_count to a very high value — should not trigger any limit
        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 0,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 9999,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate],
        }

        result = await node.run(state)

        # Verify delegation actually happened by asserting on the success-path outputs.
        # The context must reflect the incremented delegation_count, the newly assigned
        # active_subagent_name, and the new subsession ID — none of which are set when
        # the node returns an error ToolMessage instead of delegating.
        ctx = result[FlowStateKeys.CONTEXT][supervisor_name]
        assert ctx["delegation_count"] == 10000  # 9999 + 1
        assert ctx["active_subagent_name"] == developer_name
        assert ctx["active_subsession"] == 1
        assert ctx["max_subsession_id"] == 1

        delegation_goal = subsession_goal_key_factory(
            developer_name, 1
        ).value_from_state(result)
        assert delegation_goal == "Implement the feature"

    @pytest.mark.asyncio
    async def test_no_conversation_history_raises(
        self, delegation_node, base_flow_state
    ):
        """Test that missing supervisor conversation history raises DelegationFatalError."""
        state = {**base_flow_state}
        state["conversation_history"] = {}

        with pytest.raises(DelegationFatalError, match="No conversation history found"):
            await delegation_node.run(state)

    @pytest.mark.asyncio
    async def test_last_message_not_ai_message_raises(
        self, delegation_node, base_flow_state, supervisor_name
    ):
        """Test that non-AIMessage last message raises DelegationFatalError."""
        state = {**base_flow_state}
        state["conversation_history"] = {
            supervisor_name: [HumanMessage(content="Hello")]
        }

        with pytest.raises(DelegationFatalError, match="is not AIMessage"):
            await delegation_node.run(state)

    @pytest.mark.asyncio
    async def test_no_delegate_task_call_raises(
        self, delegation_node, base_flow_state, supervisor_name
    ):
        """Test that missing delegate_task tool call raises DelegationFatalError."""
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [
            {"id": "call_1", "name": "read_file", "args": {"file_path": "test.py"}}
        ]

        state = {**base_flow_state}
        state["conversation_history"] = {supervisor_name: [ai_msg]}

        with pytest.raises(
            DelegationFatalError, match="No delegate_task tool call found"
        ):
            await delegation_node.run(state)

    @pytest.mark.asyncio
    async def test_multiple_delegate_calls_returns_error_per_call(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        delegate_tool_call_id,
    ):
        """Test that multiple delegate_task calls return one ToolMessage per call."""
        tool_call_1 = {
            "id": delegate_tool_call_id,
            "name": DelegateTask.tool_title,
            "args": {"subagent_name": developer_name, "prompt": "Task A"},
        }
        tool_call_2 = {
            "id": "second_call_id",
            "name": DelegateTask.tool_title,
            "args": {"subagent_name": developer_name, "prompt": "Task B"},
        }
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [tool_call_1, tool_call_2]

        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_msg]

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        # Original AIMessage + one ToolMessage per delegate_task call
        tool_messages = [m for m in history if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2
        assert tool_messages[0].tool_call_id == delegate_tool_call_id
        assert tool_messages[1].tool_call_id == "second_call_id"
        assert "Parallel delegation is not supported" in tool_messages[0].content
        assert tool_messages[0].content == tool_messages[1].content

    @pytest.mark.asyncio
    async def test_mixed_tool_calls_returns_error_per_call(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        delegate_tool_call_id,
    ):
        """Test that mixing delegate_task with other tool calls returns one ToolMessage per call."""
        delegate_call = {
            "id": delegate_tool_call_id,
            "name": DelegateTask.tool_title,
            "args": {"subagent_name": developer_name, "prompt": "Task A"},
        }
        other_call = {
            "id": "other_call_id",
            "name": "read_file",
            "args": {"file_path": "test.py"},
        }
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [delegate_call, other_call]

        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_msg]

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        tool_messages = [m for m in history if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2
        assert {tm.tool_call_id for tm in tool_messages} == {
            delegate_tool_call_id,
            "other_call_id",
        }
        assert all("mixed" in tm.content for tm in tool_messages)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            (
                {"subagent_name": "nonexistent", "prompt": "Do work"},
                "Subagent 'nonexistent' is not available in this session. "
                "The available subagents are: 'developer', 'tester'.",
            ),
            (
                {"subagent_name": "developer"},
                "Invalid delegate_task arguments: 1 validation error",
            ),
            (
                {"subagent_name": "nonexistent"},
                "Invalid delegate_task arguments: 2 validation errors",
            ),
            (
                ["developer", "Do work"],
                "Invalid delegate_task arguments: ",
            ),
            (
                {"subagent_name": "developer", "prompt": " \n"},
                "Invalid delegate_task arguments: 1 validation error",
            ),
        ],
        ids=[
            "unknown_subagent",
            "missing_prompt",
            "unknown_subagent_and_missing_prompt",
            "args_not_a_mapping",
            "blank_prompt",
        ],
    )
    async def test_invalid_arguments_return_a_correction(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        delegate_tool_call_id,
        args,
        expected,
    ):
        """The LLM is told how to fix its call; an unknown subagent alone is named with the valid ones."""
        tool_call = {
            "id": delegate_tool_call_id,
            "name": DelegateTask.tool_title,
            "args": args,
        }
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [tool_call]

        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_msg]

        result = await delegation_node.run(state)

        history = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name]
        assert isinstance(history[-1], ToolMessage)
        assert history[-1].content.startswith(expected)


class TestDelegationNodeUILog:
    """Tests for DelegationNode UI log emission."""

    def _make_node_with_ui_history(
        self,
        supervisor_name,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        tracker,
        max_delegations=None,
    ):
        return DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=max_delegations,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=tracker,
        )

    @pytest.mark.asyncio
    async def test_emits_delegation_ui_log_on_success(
        self,
        supervisor_name,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        supervisor_flow_state,
        ai_message_with_delegate,
        delegate_tool_call_id,
        ui_history,
        delegation_tracker,
    ):
        """DelegationNode calls ui_history.log.success and includes pop_state_updates in result."""
        sentinel = {"ui_chat_log": ["sentinel_log_entry"]}
        ui_history.pop_state_updates.return_value = sentinel

        node = self._make_node_with_ui_history(
            supervisor_name=supervisor_name,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_runtime_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        result = await node.run(state)

        ui_history.log.success.assert_called_once()
        call_kwargs = ui_history.log.success.call_args.kwargs
        assert call_kwargs["event"] == UILogEventsSupervisor.ON_DELEGATION
        assert call_kwargs["message_sub_type"] == DelegationNode.MESSAGE_SUB_TYPE
        assert call_kwargs["tool_info"] is not None
        assert call_kwargs["tool_info"]["name"] == delegate_task_cls.tool_title
        assert call_kwargs["message_id"] == delegate_tool_call_id
        ui_history.pop_state_updates.assert_called_once()
        assert result["ui_chat_log"] == ["sentinel_log_entry"]
        # Error log should not be called on the success path
        ui_history.log.error.assert_not_called()

    @pytest.mark.asyncio
    async def test_emits_delegation_error_ui_log_on_delegation_error(
        self,
        supervisor_name,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        supervisor_flow_state,
        ai_message_with_delegate,
        delegate_tool_call_id,
        ui_history,
        delegation_tracker,
    ):
        """DelegationNode emits ON_DELEGATION_ERROR via ui_history.log.error when delegation fails."""
        sentinel = {"ui_chat_log": ["sentinel_error_log_entry"]}
        ui_history.pop_state_updates.return_value = sentinel

        # Set max_delegations to 1 to force an error when delegation_count is already 1
        node = self._make_node_with_ui_history(
            supervisor_name=supervisor_name,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_runtime_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            ui_history=ui_history,
            tracker=delegation_tracker,
            max_delegations=1,
        )

        state = supervisor_flow_state
        state["context"][supervisor_name]["delegation_count"] = 1  # Already at max
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        result = await node.run(state)

        # Success log should not be called on the error path
        ui_history.log.success.assert_not_called()
        ui_history.log.error.assert_called_once()
        call_kwargs = ui_history.log.error.call_args.kwargs
        assert call_kwargs["event"] == UILogEventsSupervisor.ON_DELEGATION_ERROR
        assert call_kwargs["message_sub_type"] == DelegationNode.MESSAGE_SUB_TYPE_ERROR
        assert call_kwargs["tool_info"] is not None
        assert call_kwargs["tool_info"]["name"] == delegate_task_cls.tool_title
        assert call_kwargs["message_id"] == delegate_tool_call_id
        ui_history.pop_state_updates.assert_called_once()
        assert result["ui_chat_log"] == ["sentinel_error_log_entry"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_calls", "max_delegations", "max_subsession_id", "expected"),
        [
            pytest.param(
                [_delegate_call({"subagent_name": "nonexistent", "prompt": "A"})],
                None,
                0,
                "Subagent 'nonexistent' is not available in this session.",
                id="unknown_subagent",
            ),
            pytest.param(
                [_delegate_call({"subagent_name": "developer"})],
                None,
                0,
                "The task could not be delegated due to an error.",
                id="missing_prompt",
            ),
            pytest.param(
                [_delegate_call(["developer", "A"])],
                None,
                0,
                "The task could not be delegated due to an error.",
                id="args_not_a_mapping",
            ),
            pytest.param(
                [
                    _delegate_call(_VALID_ARGS),
                    {"id": "c2", "name": "read_file", "args": {}},
                ],
                None,
                0,
                "The task could not be delegated due to an error.",
                id="mixed_tool_calls",
            ),
            pytest.param(
                [
                    _delegate_call(_VALID_ARGS),
                    _delegate_call(_VALID_ARGS, call_id="c2"),
                ],
                None,
                0,
                "The task could not be delegated due to an error.",
                id="parallel_call",
            ),
            pytest.param(
                [_delegate_call({**_VALID_ARGS, "subsession_id": 99})],
                None,
                0,
                "The task could not be delegated due to an error.",
                id="subsession_out_of_range",
            ),
            pytest.param(
                [_delegate_call({**_VALID_ARGS, "subsession_id": 1})],
                None,
                1,
                "The task could not be delegated due to an error.",
                id="subsession_without_history",
            ),
            pytest.param(
                [_delegate_call(_VALID_ARGS)],
                0,
                0,
                "The delegation limit was reached.",
                id="limit_reached",
            ),
        ],
    )
    async def test_each_rejection_logs_a_short_message_for_the_user(
        self,
        tool_calls,
        max_delegations,
        max_subsession_id,
        expected,
        supervisor_name,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        supervisor_flow_state,
        ui_history,
        delegation_tracker,
    ):
        """The entry's content is a short message for the user, and the entry has no tool response."""
        node = self._make_node_with_ui_history(
            supervisor_name=supervisor_name,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_runtime_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            ui_history=ui_history,
            tracker=delegation_tracker,
            max_delegations=max_delegations,
        )
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = tool_calls
        state = supervisor_flow_state
        state["context"][supervisor_name]["max_subsession_id"] = max_subsession_id
        state["conversation_history"][supervisor_name] = [ai_msg]

        result = await node.run(state)

        llm_message = result[FlowStateKeys.CONVERSATION_HISTORY][supervisor_name][-1]
        assert isinstance(llm_message, ToolMessage)
        assert llm_message.content != expected
        ui_history.log.error.assert_called_once()
        assert ui_history.log.error.call_args.args == (expected,)
        call_kwargs = ui_history.log.error.call_args.kwargs
        assert call_kwargs["tool_info"] == {
            "name": delegate_task_cls.tool_title,
            "args": {},
        }
        assert call_kwargs["message_id"] == "c1"


class TestDelegationNodeInternalEvents:
    """Tests for DelegationNode internal event emission."""

    @pytest.fixture(name="delegation_node")
    def delegation_node_fixture(
        self,
        supervisor_name,
        max_delegations,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
    ):
        return DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=max_delegations,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )

    @pytest.mark.asyncio
    async def test_emits_delegated_event_for_new_subsession(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        developer_name,
        ai_message_with_delegate,
        mock_internal_event_client,
    ):
        """A new subsession emits the delegated event with is_resume False."""
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        await delegation_node.run(state)

        mock_internal_event_client.track_event.assert_called_once()
        call_kwargs = mock_internal_event_client.track_event.call_args.kwargs
        additional_properties = call_kwargs["additional_properties"]
        assert call_kwargs["event_name"] == EventEnum.WORKFLOW_SUBAGENT_DELEGATED.value
        assert call_kwargs["category"] == "software_development"
        assert additional_properties.label == supervisor_name
        assert additional_properties.property == developer_name
        assert additional_properties.value == "test_flow_id"
        assert additional_properties.extra == {
            "subsession_id": 1,
            "is_resume": False,
            "delegation_count": 1,
            "parallel": False,
        }

    @pytest.mark.asyncio
    async def test_emits_delegated_event_with_is_resume_for_resumed_subsession(
        self,
        delegation_node,
        supervisor_name,
        developer_name,
        ai_message_with_delegate_resume,
        base_flow_state,
        mock_internal_event_client,
    ):
        """Resuming an existing subsession emits the delegated event with is_resume True."""
        session_key = f"{supervisor_name}__{developer_name}__1"
        state = {**base_flow_state}
        state["context"] = {
            supervisor_name: {
                "max_subsession_id": 1,
                "active_subsession": None,
                "active_subagent_name": None,
                "delegation_count": 1,
            }
        }
        state["conversation_history"] = {
            supervisor_name: [ai_message_with_delegate_resume],
            session_key: [HumanMessage(content="Original task")],
        }

        await delegation_node.run(state)

        additional_properties = mock_internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ]
        assert additional_properties.extra == {
            "subsession_id": 1,
            "is_resume": True,
            "delegation_count": 2,
            "parallel": False,
        }

    @pytest.mark.asyncio
    async def test_emits_rejected_event_instead_of_delegated(
        self,
        supervisor_name,
        delegate_task_cls,
        delegation_count_key,
        active_subsession_key,
        active_subagent_name_key,
        max_subsession_id_key,
        supervisor_history_runtime_key,
        subsession_history_key_factory,
        subsession_goal_key_factory,
        ui_history,
        delegation_tracker,
        mock_internal_event_client,
        supervisor_flow_state,
        ai_message_with_delegate,
    ):
        """A refused call is a rejection, never a delegation: the adoption count must not move."""
        node = DelegationNode(
            name=f"{supervisor_name}#delegation",
            max_delegations=0,
            delegate_task_cls=delegate_task_cls,
            delegation_count_key=delegation_count_key,
            active_subsession_key=active_subsession_key,
            active_subagent_name_key=active_subagent_name_key,
            max_subsession_id_key=max_subsession_id_key,
            supervisor_history_key=supervisor_history_runtime_key,
            subsession_history_key_factory=subsession_history_key_factory,
            subsession_goal_key_factory=subsession_goal_key_factory,
            delivers_as_message=lambda _: False,
            ui_history=ui_history,
            tracker=delegation_tracker,
        )
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_message_with_delegate]

        await node.run(state)

        mock_internal_event_client.track_event.assert_called_once()
        call_kwargs = mock_internal_event_client.track_event.call_args.kwargs
        additional_properties = call_kwargs["additional_properties"]
        assert (
            call_kwargs["event_name"]
            == EventEnum.WORKFLOW_SUBAGENT_DELEGATION_REJECTED.value
        )
        assert additional_properties.label == supervisor_name
        assert additional_properties.property == "limit_reached"
        assert additional_properties.value == "test_flow_id"
        assert additional_properties.extra == {
            "subagent_name": None,
            "parallel": False,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_calls,expected_reason",
        [
            pytest.param(
                [
                    {
                        "id": "c1",
                        "name": DelegateTask.tool_title,
                        "args": {"subagent_name": "developer", "prompt": "A"},
                    },
                    {
                        "id": "c2",
                        "name": DelegateTask.tool_title,
                        "args": {"subagent_name": "developer", "prompt": "B"},
                    },
                ],
                "parallel_call",
                id="parallel_call",
            ),
            pytest.param(
                [
                    {
                        "id": "c1",
                        "name": DelegateTask.tool_title,
                        "args": {"subagent_name": "developer", "prompt": "A"},
                    },
                    {"id": "c2", "name": "read_file", "args": {}},
                ],
                "mixed_tool_calls",
                id="mixed_tool_calls",
            ),
            pytest.param(
                [
                    {
                        "id": "c1",
                        "name": DelegateTask.tool_title,
                        "args": {"subagent_name": "nonexistent_agent", "prompt": "A"},
                    }
                ],
                "invalid_args",
                id="invalid_args",
            ),
            pytest.param(
                [
                    {
                        "id": "c1",
                        "name": DelegateTask.tool_title,
                        "args": {
                            "subagent_name": "developer",
                            "subsession_id": 99,
                            "prompt": "A",
                        },
                    }
                ],
                "invalid_subsession",
                id="invalid_subsession",
            ),
        ],
    )
    async def test_each_rejection_path_reports_its_own_reason(
        self,
        delegation_node,
        supervisor_flow_state,
        supervisor_name,
        mock_internal_event_client,
        tool_calls,
        expected_reason,
    ):
        """The reason is the dimension the dashboard slices on, so each path must be distinguishable."""
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = tool_calls
        state = supervisor_flow_state
        state["conversation_history"][supervisor_name] = [ai_msg]

        await delegation_node.run(state)

        call_kwargs = mock_internal_event_client.track_event.call_args.kwargs
        assert (
            call_kwargs["event_name"]
            == EventEnum.WORKFLOW_SUBAGENT_DELEGATION_REJECTED.value
        )
        assert call_kwargs["additional_properties"].property == expected_reason
