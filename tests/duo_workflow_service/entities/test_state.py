import json
import random
import string
from typing import Dict, List, Optional

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from structlog.testing import capture_logs

from contract import contract_pb2
from duo_workflow_service.entities.state import (
    _DISPLAY_REDACTION_WINDOW,
    _DISPLAY_REORDER_MAX,
    TOOL_RESPONSE_MAX_DISPLAY_MSG,
    ApprovalSource,
    ChatWorkflowState,
    MessageTypeEnum,
    Plan,
    Task,
    TaskStatus,
    ToolInfo,
    UiChatLog,
    WorkflowState,
    _conversation_history_reducer,
    _plan_reducer,
    _short_values_first,
    _ui_chat_log_reducer,
    build_tool_error,
    build_tool_info,
    policy_ref_to_log_dict,
    render_for_display,
    tool_calls_to_run,
)
from duo_workflow_service.security.secret_redaction import (
    REDACTED_PLACEHOLDER,
    redact_secrets_for_ui,
)
from tests.duo_workflow_service.ui_chat_log_contract import (
    assert_client_valid_tool_info,
)


class TestApprovalSourceFromProto:
    """Documents the mapping between the proto enum and the StrEnum."""

    def test_every_proto_value_maps_to_a_loggable_string(self):
        for name, value in contract_pb2.Approval.ApprovalSource.items():
            mapped = ApprovalSource.from_proto(value)
            short = name.removeprefix("APPROVAL_SOURCE_")
            if short == "UNSPECIFIED":
                assert mapped == "unspecified"
            else:
                assert mapped == ApprovalSource[short].value

    def test_every_proto_value_is_prefixed(self):
        for name in contract_pb2.Approval.ApprovalSource.keys():
            assert name.startswith("APPROVAL_SOURCE_"), (
                f"{name} lacks the APPROVAL_SOURCE_ prefix; proto enum values "
                "share the enclosing message's namespace, so keep them prefixed."
            )

    def test_every_member_has_a_proto_counterpart(self):
        proto_names = {
            name.removeprefix("APPROVAL_SOURCE_")
            for name in contract_pb2.Approval.ApprovalSource.keys()
        }
        for member in ApprovalSource:
            assert member.name in proto_names, (
                f"{member.name} has no APPROVAL_SOURCE_{member.name} counterpart in the proto enum; "
                "add it to contract.proto and regenerate the stubs."
            )

    def test_unknown_value_does_not_raise(self):
        assert ApprovalSource.from_proto(99) == "unknown(99)"


class TestApprovalSourceFromApproval:
    """Documents ApprovalSource.from_approval."""

    def test_uses_client_reported_source_when_present(self):
        approved = contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_PRETOOLUSE_HOOK
        )
        assert (
            ApprovalSource.from_approval(approved)
            == ApprovalSource.PRETOOLUSE_HOOK.value
        )

    def test_defaults_to_user_explicit_when_source_unset(self):
        # An Approved message with no approval_source field (never sent) defaults
        # to user_explicit (a human clicked approve without an explicit source).
        assert (
            ApprovalSource.from_approval(contract_pb2.Approval.Approved())
            == ApprovalSource.USER_EXPLICIT.value
        )

    def test_none_defaults_to_user_explicit(self):
        assert ApprovalSource.from_approval(None) == ApprovalSource.USER_EXPLICIT.value

    def test_explicit_unspecified_is_distinct_from_never_sent(self):
        # Proto3 optional presence: explicitly stamping APPROVAL_SOURCE_UNSPECIFIED
        # (value 0) sets the field, so from_approval resolves it to "unspecified"
        # rather than the user_explicit default returned for the never-sent case.
        approved = contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_UNSPECIFIED
        )
        assert ApprovalSource.from_approval(approved) == "unspecified"

    def test_clamps_client_sent_session_approval_to_user_explicit(self):
        """SESSION_APPROVAL is server-produced only; a client claiming it is untrusted."""
        approved = contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_SESSION_APPROVAL
        )
        assert (
            ApprovalSource.from_approval(approved) == ApprovalSource.USER_EXPLICIT.value
        )

    def test_clamps_client_sent_auto_mode_to_user_explicit(self):
        """AUTO_MODE is server-produced only: it means a signed promote list skipped the prompt."""
        approved = contract_pb2.Approval.Approved(
            approval_source=contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_AUTO_MODE
        )
        with capture_logs() as logs:
            source = ApprovalSource.from_approval(approved)

        assert source == ApprovalSource.USER_EXPLICIT.value
        assert {
            "event": "Recording a client-sent server-only approval source as user_explicit",
            "claimed_approval_source": "auto_mode",
            "log_level": "info",
        } in logs

    def test_from_proto_itself_still_reports_auto_mode_unclamped(self):
        assert (
            ApprovalSource.from_proto(
                contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_AUTO_MODE
            )
            == ApprovalSource.AUTO_MODE.value
        )

    def test_from_proto_itself_still_reports_session_approval_unclamped(self):
        """from_proto stays a pure wire mapper; the clamp lives only in from_approval."""
        assert (
            ApprovalSource.from_proto(
                contract_pb2.Approval.ApprovalSource.APPROVAL_SOURCE_SESSION_APPROVAL
            )
            == ApprovalSource.SESSION_APPROVAL.value
        )


class TestPolicyRefToLogDict:
    """Documents the PolicyRef -> log dict conversion.

    Like ApprovalSource, PolicyRef values are client-provided and informational only; the helper is presence-aware so
    logs distinguish "client set this field" from proto3 empty-string defaults.
    """

    def test_all_fields_set(self):
        policy_ref = contract_pb2.Approval.PolicyRef(
            origin="gitlab_default",
            file=".gitlab/duo/pretooluse.rego",
            hash="sha256:deadbeef",
            version="1.2.3",
        )
        assert policy_ref_to_log_dict(policy_ref) == {
            "origin": "gitlab_default",
            "file": ".gitlab/duo/pretooluse.rego",
            "hash": "sha256:deadbeef",
            "version": "1.2.3",
        }

    def test_partial_fields_only_includes_set_fields(self):
        policy_ref = contract_pb2.Approval.PolicyRef(
            origin="customer_policy",
            file="policies/custom.rego",
        )
        assert policy_ref_to_log_dict(policy_ref) == {
            "origin": "customer_policy",
            "file": "policies/custom.rego",
        }

    def test_empty_message_maps_to_empty_dict(self):
        # A present-but-empty PolicyRef maps to {}, keeping "client sent an
        # empty policy_ref" distinguishable from "client never sent one"
        # (callers log None for the absent-submessage case).
        assert policy_ref_to_log_dict(contract_pb2.Approval.PolicyRef()) == {}

    def test_explicitly_set_empty_string_is_kept_but_unset_fields_are_omitted(self):
        # Proto3 optional tracks presence: an explicitly-set empty string is
        # emitted, while unset fields never surface as "".
        policy_ref = contract_pb2.Approval.PolicyRef(origin="")
        result = policy_ref_to_log_dict(policy_ref)
        assert result == {"origin": ""}
        for unset in ("file", "hash", "version"):
            assert unset not in result


def _task(
    task_id: str,
    description: str = "",
    status: TaskStatus = TaskStatus.NOT_STARTED,
    delete: Optional[bool] = None,
) -> Task:
    task = Task(id=task_id, description=description or task_id, status=status)
    if delete is not None:
        task["delete"] = delete
    return task


class TestPlanReducer:
    @pytest.mark.parametrize(
        ("current", "new", "expected_ids"),
        [
            pytest.param(None, None, [], id="no_current_no_update"),
            pytest.param(
                Plan(steps=[_task("task-0")]), None, ["task-0"], id="no_update"
            ),
            pytest.param({}, Plan(steps=[_task("task-0")]), ["task-0"], id="no_steps"),
            pytest.param(
                Plan(steps=[_task("task-0")]),
                Plan(steps=[_task("task-1")]),
                ["task-0", "task-1"],
                id="appends_new_id",
            ),
            pytest.param(
                Plan(steps=[_task("task-0"), _task("task-1")]),
                Plan(steps=[_task("task-0", delete=True)]),
                ["task-1"],
                id="deletes_known_id",
            ),
            pytest.param(
                Plan(steps=[_task("task-0")]),
                Plan(steps=[_task("task-9", delete=True)]),
                ["task-0"],
                id="ignores_delete_of_unknown_id",
            ),
            pytest.param(
                Plan(steps=[_task("task-0"), _task("task-1")]),
                Plan(steps=[_task("task-5")], reset=True),
                ["task-5"],
                id="reset_replaces_steps",
            ),
        ],
    )
    def test_merges_steps(self, current, new, expected_ids):
        result = _plan_reducer(current, new)

        assert [step["id"] for step in result["steps"]] == expected_ids
        assert "reset" not in result

    def test_updates_known_id(self):
        current = Plan(steps=[_task("task-0", "old")])

        result = _plan_reducer(
            current, Plan(steps=[_task("task-0", "new", status=TaskStatus.COMPLETED)])
        )

        assert result["steps"] == [
            {"id": "task-0", "description": "new", "status": TaskStatus.COMPLETED}
        ]

    @pytest.mark.parametrize(
        "new",
        [
            None,
            Plan(steps=[_task("task-0", "changed")]),
            Plan(steps=[_task("task-0", delete=True)]),
            Plan(steps=[_task("task-1")]),
            Plan(steps=[_task("task-1")], reset=True),
        ],
    )
    def test_returns_a_new_plan_and_leaves_inputs_unchanged(self, new):
        current = Plan(steps=[_task("task-0")])
        current_before = json.loads(json.dumps(current))
        new_before = json.loads(json.dumps(new))

        first = _plan_reducer(current, new)
        second = _plan_reducer(current, new)

        assert first == second
        assert first is not current
        assert all(step is not current["steps"][0] for step in first["steps"])
        assert current == current_before
        assert new == new_before


@pytest.mark.parametrize("state_type", [WorkflowState, ChatWorkflowState])
@pytest.mark.asyncio
async def test_plan_accepts_several_updates_in_one_step(state_type):
    """Planner tools called together in one model response each update `plan` in the same step.

    `ToolsExecutor.run` returns one Command per tool call, so `plan` must have a reducer, or LangGraph raises
    `InvalidUpdateError: At key 'plan': Can receive only one value per step`.
    """

    def run_tools(_state):
        return [
            Command(update={"plan": Plan(steps=[_task("task-0", "first")])}),
            Command(update={"plan": Plan(steps=[_task("task-1", "second")])}),
        ]

    graph = StateGraph(state_type)
    graph.add_node("run_tools", run_tools)
    graph.add_edge(START, "run_tools")
    graph.add_edge("run_tools", END)

    result = await graph.compile().ainvoke({"plan": Plan(steps=[])})

    assert [step["description"] for step in result["plan"]["steps"]] == [
        "first",
        "second",
    ]


@pytest.mark.parametrize(
    ("graph_input", "expected_ids"),
    [
        pytest.param(Plan(steps=[], reset=True), ["task-0"], id="reset_clears"),
        pytest.param(Plan(steps=[]), ["task-0", "task-1"], id="merge_keeps"),
    ],
)
@pytest.mark.asyncio
async def test_chat_plan_input_on_a_stored_thread(graph_input, expected_ids):
    def add_task(state):
        # Numbered like AddNewTask, from the plan the node reads
        return {"plan": Plan(steps=[_task(f"task-{len(state['plan']['steps'])}")])}

    graph = StateGraph(ChatWorkflowState)
    graph.add_node("add_task", add_task)
    graph.add_edge(START, "add_task")
    graph.add_edge("add_task", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}

    await compiled.ainvoke({"plan": Plan(steps=[], reset=True)}, config)
    second = await compiled.ainvoke({"plan": graph_input}, config)

    assert [step["id"] for step in second["plan"]["steps"]] == expected_ids


class TestConversationHistoryReducer:
    def test_appends_new_messages_to_existing(self):
        current = {"agent1": [HumanMessage(content="hello")]}
        new = {"agent1": [AIMessage(content="hi there")]}

        result = _conversation_history_reducer(current, new)

        assert len(result["agent1"]) == 2
        assert result["agent1"][0].content == "hello"
        assert result["agent1"][1].content == "hi there"

    def test_returns_copy_when_new_is_none(self):
        current = {"agent1": [HumanMessage(content="hello")]}

        result = _conversation_history_reducer(current, None)

        assert result == current
        assert result is not current

    def test_adds_new_agent_key(self):
        current = {"agent1": [HumanMessage(content="hello")]}
        new = {"agent2": [HumanMessage(content="world")]}

        result = _conversation_history_reducer(current, new)

        assert "agent1" in result
        assert "agent2" in result
        assert len(result["agent2"]) == 1

    def test_skips_empty_new_messages(self):
        current = {"agent1": [HumanMessage(content="hello")]}
        new = {"agent1": []}

        result = _conversation_history_reducer(current, new)

        assert len(result["agent1"]) == 1

    def test_handles_empty_current(self):
        current: Dict[str, List[BaseMessage]] = {}
        new = {"agent1": [HumanMessage(content="hello")]}

        result = _conversation_history_reducer(current, new)

        assert len(result["agent1"]) == 1
        assert result["agent1"][0].content == "hello"

    def test_does_not_mutate_current(self):
        original_messages = [HumanMessage(content="hello")]
        current = {"agent1": original_messages}
        new = {"agent1": [AIMessage(content="hi")]}

        result = _conversation_history_reducer(current, new)

        # Original current dict should not be mutated
        assert len(current["agent1"]) == 1
        assert len(result["agent1"]) == 2

    def test_handles_multiple_agents(self):
        current = {
            "planner": [HumanMessage(content="plan this")],
            "executor": [HumanMessage(content="execute this")],
        }
        new = {
            "planner": [AIMessage(content="here's the plan")],
            "executor": [AIMessage(content="done executing")],
        }

        result = _conversation_history_reducer(current, new)

        assert len(result["planner"]) == 2
        assert len(result["executor"]) == 2

    def test_does_not_trim_messages(self):
        """Verify the reducer appends without trimming.

        Token-based trimming is deferred to agent run time via the history-optimizer pipeline, so the reducer should
        never discard messages.
        """
        # Build a large history that would have triggered the old trim logic
        large_history = [HumanMessage(content=f"message {i}" * 500) for i in range(100)]
        current = {"agent1": large_history}
        new = {"agent1": [AIMessage(content="new response")]}

        result = _conversation_history_reducer(current, new)

        assert len(result["agent1"]) == 101

    def test_idempotency_returns_new_object_each_call(self):
        current = {"agent1": [HumanMessage(content="hello")]}
        new = {"agent1": [AIMessage(content="hi")]}

        result1 = _conversation_history_reducer(current, new)
        result2 = _conversation_history_reducer(current, new)

        assert result1 is not result2
        assert result1 == result2


def test_ui_chat_log_reducer():
    current: List[UiChatLog] = [
        {
            "message_type": MessageTypeEnum.AGENT,
            "message_sub_type": None,
            "content": "first message",
            "timestamp": "2024-01-01T10:00:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        },
        {
            "message_type": MessageTypeEnum.TOOL,
            "message_sub_type": None,
            "content": "second message",
            "timestamp": "2024-01-01T10:01:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": {"name": "read_file", "args": {"file_path": "a/b/c.py"}},
            "additional_context": None,
            "message_id": None,
        },
    ]

    new: Optional[List[UiChatLog]] = [
        {
            "message_type": MessageTypeEnum.USER,
            "message_sub_type": None,
            "content": "third message",
            "timestamp": "2024-01-01T10:02:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        }
    ]

    result = _ui_chat_log_reducer(current, new)

    assert result == [
        {
            "message_type": MessageTypeEnum.AGENT,
            "message_sub_type": None,
            "content": "first message",
            "timestamp": "2024-01-01T10:00:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        },
        {
            "message_type": MessageTypeEnum.TOOL,
            "message_sub_type": None,
            "content": "second message",
            "timestamp": "2024-01-01T10:01:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": {"name": "read_file", "args": {"file_path": "a/b/c.py"}},
            "additional_context": None,
            "message_id": None,
        },
        {
            "message_type": MessageTypeEnum.USER,
            "message_sub_type": None,
            "content": "third message",
            "timestamp": "2024-01-01T10:02:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        },
    ]


def test_ui_chat_log_reducer_idempotency():
    current: List[UiChatLog] = [
        {
            "message_type": MessageTypeEnum.AGENT,
            "message_sub_type": None,
            "content": "first message",
            "timestamp": "2024-01-01T10:00:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        }
    ]

    new: Optional[List[UiChatLog]] = [
        {
            "message_type": MessageTypeEnum.USER,
            "message_sub_type": None,
            "content": "second message",
            "timestamp": "2024-01-01T10:01:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        }
    ]

    _ui_chat_log_reducer(current, new)
    result = _ui_chat_log_reducer(current, new)

    assert result == [
        {
            "message_type": MessageTypeEnum.AGENT,
            "message_sub_type": None,
            "content": "first message",
            "timestamp": "2024-01-01T10:00:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        },
        {
            "message_type": MessageTypeEnum.USER,
            "message_sub_type": None,
            "content": "second message",
            "timestamp": "2024-01-01T10:01:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        },
    ]


def test_ui_chat_log_reducer_with_none():
    current: List[UiChatLog] = [
        {
            "message_type": MessageTypeEnum.AGENT,
            "message_sub_type": None,
            "content": "first message",
            "timestamp": "2024-01-01T10:00:00Z",
            "status": None,
            "correlation_id": None,
            "tool_info": None,
            "additional_context": None,
            "message_id": None,
        }
    ]

    new: Optional[List[UiChatLog]] = None

    result = _ui_chat_log_reducer(current, new)

    assert result == current
    assert result is not current


def test_ui_chat_log_reducer_with_empty_lists():
    current: List[UiChatLog] = []
    new: Optional[List[UiChatLog]] = []

    result = _ui_chat_log_reducer(current, new)

    assert not result
    assert result is not current


def test_build_tool_info_without_response():
    result = build_tool_info("my_tool", {"arg1": "val1"})

    assert result == ToolInfo(name="my_tool", args={"arg1": "val1"})
    assert "tool_response" not in result
    assert_client_valid_tool_info(result)


def test_build_tool_info_with_short_response():
    result = build_tool_info("my_tool", {"arg1": "val1"}, tool_response="short output")

    assert result["tool_response"] == "short output"
    assert_client_valid_tool_info(result)


def test_build_tool_info_truncates_long_string_response():
    long_response = "x" * (TOOL_RESPONSE_MAX_DISPLAY_MSG + 100)

    result = build_tool_info("my_tool", {}, tool_response=long_response)

    assert result["tool_response"].startswith("x" * TOOL_RESPONSE_MAX_DISPLAY_MSG)
    assert result["tool_response"].endswith(
        f"[... display truncated: {TOOL_RESPONSE_MAX_DISPLAY_MSG:,} of "
        f"{TOOL_RESPONSE_MAX_DISPLAY_MSG + 100:,} characters shown ...]"
    )
    assert_client_valid_tool_info(result)


class TestBuildToolError:
    def test_caps_message_and_details(self):
        long_text = "x" * (TOOL_RESPONSE_MAX_DISPLAY_MSG + 100)

        result = build_tool_error(long_text, tool_name="t", details=long_text)

        assert result["message"] == render_for_display(long_text, tool_name="t")
        assert result["details"] == render_for_display(long_text, tool_name="t")
        assert "display truncated" in result["message"]


class TestRenderForDisplay:
    """Render, redact, cap, in that order.

    Every card builder calls this once, so this is where the order and the cap are pinned.
    """

    def test_short_text_is_not_capped(self):
        text = "x" * TOOL_RESPONSE_MAX_DISPLAY_MSG

        assert render_for_display(text, tool_name="t") == text

    def test_long_text_keeps_the_head_and_says_so(self):
        text = "a" * TOOL_RESPONSE_MAX_DISPLAY_MSG + "b" * 500

        result = render_for_display(text, tool_name="t")

        assert result.startswith("a" * TOOL_RESPONSE_MAX_DISPLAY_MSG)
        assert "b" not in result.split("\n[... display truncated")[0]
        assert result.endswith(
            f"[... display truncated: {TOOL_RESPONSE_MAX_DISPLAY_MSG:,} of "
            f"{TOOL_RESPONSE_MAX_DISPLAY_MSG + 500:,} characters shown ...]"
        )

    def test_a_block_list_comes_out_as_one_redacted_capped_string(self):
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"
        blocks = [
            {"type": "text", "text": f"token {token}"},
            {"type": "image", "base64": "A" * 4096, "mime_type": "image/png"},
            {"type": "text", "text": "y" * TOOL_RESPONSE_MAX_DISPLAY_MSG},
        ]

        result = render_for_display(blocks, tool_name="read_file")

        assert result.startswith(
            "token [REDACTED]\n[image/png removed from history after its turn]\nyyyy"
        )
        assert token not in result
        assert "A" * 64 not in result
        assert result.endswith("characters shown ...]")

    def test_the_cap_measures_the_redacted_text(self):
        """Redaction runs before the cap, so the marker counts what the client sees, not what the tool returned."""
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"
        text = f"{token} " + "x" * TOOL_RESPONSE_MAX_DISPLAY_MSG

        result = render_for_display(text, tool_name="read_file")

        redacted_len = len("[REDACTED] ") + TOOL_RESPONSE_MAX_DISPLAY_MSG
        assert result.startswith("[REDACTED] xxxx")
        assert result.endswith(
            f"[... display truncated: {TOOL_RESPONSE_MAX_DISPLAY_MSG:,} of "
            f"{redacted_len:,} characters shown ...]"
        )


# "glpat-" and 50 characters: the longest GitLab token the detector matches, 56 characters, replaced by 10.
TOKEN = "glpat-" + "A" * 50

# A value in the head, cut from its closing quote or from the keyword that follows it. The window alone would leave
# ``hunter2`` raw.
SHAPES = {
    "unclosed": "password = {q}hunter2" + " ok" * 5000 + "{q}",
    "comparison": "if {q}hunter2{q}" + " " * 14000 + "== password:",
}


def head_of(rendered: str) -> str:
    return rendered.split("\n[... display truncated", maxsplit=1)[0]


class TestRenderForDisplayWindow:
    """A text over the window is cut before redaction, and the head shown is what redacting everything shows."""

    @pytest.mark.parametrize("seed", range(5))
    def test_head_is_the_head_of_redacting_everything(self, seed):
        rng = random.Random(seed)
        lines = [f"line {i} ok" for i in range(3000)]
        for _ in range(8):
            secret = "".join(rng.choices(string.ascii_letters, k=20))
            lines[rng.randrange(len(lines))] += f" glpat-{secret}"
        text = "\n".join(lines)
        assert len(text) > _DISPLAY_REDACTION_WINDOW

        result = render_for_display(text, tool_name="t")

        whole = redact_secrets_for_ui(text, tool_name="t")
        assert head_of(result) == whole[:TOOL_RESPONSE_MAX_DISPLAY_MSG]
        assert "glpat" not in result
        assert result.endswith(f"of {len(text):,} characters shown ...]")

    @pytest.mark.parametrize(
        "text, head",
        [
            # The window ends 5 characters into a token.
            (
                "x" * (_DISPLAY_REDACTION_WINDOW - 5) + TOKEN + "y" * 5000,
                "x" * TOOL_RESPONSE_MAX_DISPLAY_MSG,
            ),
            # Redacted, the window is shorter than the slack, so none of it is shown, not the fragment of the token.
            (
                "x" * ((_DISPLAY_REDACTION_WINDOW - 5) % (len(TOKEN) + 1))
                + (TOKEN + " ") * 400,
                "",
            ),
        ],
        ids=["split_token", "shrunk_window"],
    )
    def test_fragment_of_a_split_secret_is_not_shown(self, text, head):
        result = render_for_display(text, tool_name="t")

        assert head_of(result) == head
        assert "glpat" not in result

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("quote", ["'", '"', "`"])
    @pytest.mark.parametrize("position", [0, 2000])
    def test_value_cut_from_what_completes_its_match_is_masked(
        self, shape, quote, position
    ):
        text = "x" * position + SHAPES[shape].format(q=quote) + "y" * 5000

        head = head_of(render_for_display(text, tool_name="t"))

        whole = redact_secrets_for_ui(text, tool_name="t")
        assert "hunter2" not in head
        assert head.endswith(f"{quote}{REDACTED_PLACEHOLDER}")
        assert whole.startswith(head)


LONG_TEXT = "Lorem ipsum. " * 400
USER = {
    "id": 1,
    "username": "user",
    "name": "User",
    "web_url": "https://gitlab.com/user",
}
MR_URL = "https://gitlab.com/group/project/-/merge_requests/1"


class TestShortValuesFirst:
    """JSON over the display cap has its long values moved last, and parses to the same data."""

    @pytest.mark.parametrize(
        "payload,expected_order",
        [
            (
                {
                    "updated_merge_request": {
                        "id": 10,
                        "iid": 1,
                        "title": "Title",
                        "description": LONG_TEXT,
                        "state": "opened",
                        "weight": 1.5,
                        "author": USER,
                        "reviewers": [USER] * 10,
                        "web_url": MR_URL,
                        "references": {"full": "group/project!1"},
                    }
                },
                {
                    (): ["updated_merge_request"],
                    ("updated_merge_request",): [
                        "id",
                        "iid",
                        "title",
                        "state",
                        "weight",
                        "author",
                        "web_url",
                        "references",
                        "reviewers",
                        "description",
                    ],
                },
            ),
            (
                {
                    "status": "success",
                    "body": LONG_TEXT,
                    "response": {"id": 7, "body": LONG_TEXT, "author": USER},
                },
                {
                    (): ["status", "response", "body"],
                    ("response",): ["id", "author", "body"],
                },
            ),
            (
                {
                    "status": "success",
                    "data": [{"id": 1, "description": LONG_TEXT, "state": "opened"}],
                    "pagination": {"next_page": "2", "total": "50"},
                },
                {
                    (): ["status", "pagination", "data"],
                    ("data", 0): ["id", "state", "description"],
                },
            ),
        ],
        ids=["merge_request", "issue_note", "api_get_list"],
    )
    def test_long_values_move_last_and_data_is_unchanged(self, payload, expected_order):
        text = json.dumps(payload)

        result = _short_values_first(text)

        parsed = json.loads(result)
        assert parsed == payload
        for path, keys in expected_order.items():
            node = parsed
            for step in path:
                node = node[step]
            assert list(node) == keys

    @pytest.mark.parametrize(
        "text",
        [
            json.dumps({"description": "short", "id": 1}),
            "plain text " * 500,
            json.dumps(LONG_TEXT),
            '{"id": 1, "id": 2, "body": "' + LONG_TEXT + '"}',
            '{"body": "' + LONG_TEXT + '", "count": ' + "9" * 5000 + "}",
            "[" * 100_000 + "]" * 100_000,
            '{"body": "' + LONG_TEXT + 'é", "note": "\\ud800"}',
            json.dumps({"body": "x" * _DISPLAY_REORDER_MAX, "id": 1}),
        ],
        ids=[
            "under_cap",
            "not_json",
            "json_string",
            "duplicate_key",
            "too_many_digits",
            "too_deep",
            "lone_surrogate",
            "over_reorder_max",
        ],
    )
    def test_text_it_cannot_reorder_safely_is_unchanged(self, text):
        assert _short_values_first(text) is text

    @pytest.mark.parametrize(
        "text,expected",
        [
            (
                json.dumps({"body": "naïve " * 1000, "id": 1}),
                '{"id": 1, "body": "na\\u00efve',
            ),
            (
                json.dumps({"body": "naïve " * 1000, "id": 1}, ensure_ascii=False),
                '{"id": 1, "body": "naïve',
            ),
        ],
        ids=["ascii", "unicode"],
    )
    def test_keeps_the_text_ascii_only_if_it_was(self, text, expected):
        assert _short_values_first(text).startswith(expected)

    def test_indented_text_comes_out_compact_with_the_same_data(self):
        payload = {"note": {"body": LONG_TEXT, "id": 7}}
        text = json.dumps(payload, indent=2)

        result = _short_values_first(text)

        assert result.startswith('{"note": {"id": 7, "body": ')
        assert json.loads(result) == payload

    def test_display_keeps_the_short_values_of_a_long_response(self):
        text = json.dumps(
            {
                "updated_merge_request": {
                    "id": 10,
                    "description": LONG_TEXT,
                    "web_url": MR_URL,
                }
            }
        )
        assert MR_URL not in text[:TOOL_RESPONSE_MAX_DISPLAY_MSG]

        result = render_for_display(text, tool_name="update_merge_request")

        assert MR_URL in head_of(result)

    @pytest.mark.parametrize(
        "tool_name",
        [
            "read_file",
            "read_files",
            "get_repository_files",
            "run_command",
            "run_git_command",
            "run_tests",
        ],
    )
    def test_file_and_command_output_is_shown_as_it_is(self, tool_name):
        text = json.dumps({"description": LONG_TEXT, "name": "my-app"}, indent=2)

        head = head_of(render_for_display(text, tool_name=tool_name))

        assert head == text[:TOOL_RESPONSE_MAX_DISPLAY_MSG]

    @pytest.mark.parametrize(
        "padding",
        [LONG_TEXT, "x" * _DISPLAY_REDACTION_WINDOW],
        ids=["over_cap", "over_window"],
    )
    def test_short_value_moved_before_the_cut_is_redacted(self, padding):
        text = json.dumps({"description": padding, "token": TOKEN})

        result = render_for_display(text, tool_name="t")

        assert head_of(result).startswith(f'{{"token": "{REDACTED_PLACEHOLDER}"')
        assert "glpat" not in result


def test_contract_mirror_rejects_a_non_array_suggested_patterns():
    """The mirror must not be looser than the client, or it gives false safety.

    `all(isinstance(p, str) for p in value)` passes for a dict (its keys are strings) and for a bare string (its
    characters are), where the client's schema requires an array of strings.
    """
    info = ToolInfo(name="t", args={}, suggested_patterns={"git *": 1})

    with pytest.raises(AssertionError, match="must be an array"):
        assert_client_valid_tool_info(info)


class TestBuildToolInfoStructuredContent:
    """Every structured tool_response is rendered as one string.

    The CLI and the IDE validate `tool_response` as a string (or a message whose `content` is one) and discard the
    whole checkpoint's chat log on the first entry that is neither. That is true whether or not an image is involved,
    so the collapse is not gated on one.
    """

    def test_image_content_becomes_string_without_payload(self):
        payload = "B" * 8192
        tool_response = [
            {"type": "text", "text": "Read image file: ./shot.png (image/png, 6 KB)."},
            {"type": "image", "base64": payload, "mime_type": "image/png"},
        ]

        info = build_tool_info("read_file", {"file_path": "./shot.png"}, tool_response)

        assert info["tool_response"] == (
            "Read image file: ./shot.png (image/png, 6 KB).\n"
            "[image/png removed from history after its turn]"
        )
        assert payload not in info["tool_response"]
        assert_client_valid_tool_info(info)

    def test_text_only_list_becomes_string(self):
        # No image, ~30 bytes, and it still drops the chat log on the client
        # if it arrives as a list.
        info = build_tool_info("read_file", {}, [{"type": "text", "text": "x"}])

        assert info["tool_response"] == "x"
        assert_client_valid_tool_info(info)

    def test_dict_response_becomes_string(self):
        # Previously pinned as passing through untouched; a dict is not in the
        # client's union either.
        info = build_tool_info("my_tool", {}, {"key": "value", "data": [1, 2, 3]})

        assert isinstance(info["tool_response"], str)
        assert_client_valid_tool_info(info)

    def test_flattened_list_is_still_capped(self):
        # The cap used to be string-only, so list content was never capped.
        blocks = [{"type": "text", "text": "y" * TOOL_RESPONSE_MAX_DISPLAY_MSG}] * 2

        info = build_tool_info("my_tool", {}, blocks)

        assert info["tool_response"].startswith("y" * TOOL_RESPONSE_MAX_DISPLAY_MSG)
        assert "[... display truncated:" in info["tool_response"]
        assert_client_valid_tool_info(info)

    def test_flattened_list_is_still_redacted(self):
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"

        info = build_tool_info(
            "my_tool", {}, [{"type": "text", "text": f"token {token}"}]
        )

        assert token not in info["tool_response"]
        assert "[REDACTED]" in info["tool_response"]

    def test_string_responses_unchanged(self):
        info = build_tool_info("read_file", {}, "ordinary text output")

        assert info["tool_response"] == "ordinary text output"
        assert_client_valid_tool_info(info)


@pytest.mark.parametrize(
    ("used", "expected"),
    [(None, 25), (990, 10), (1000, 0)],
    ids=["no_budget_yet", "budget_below_model_call_limit", "budget_spent"],
)
def test_tool_calls_to_run(used, expected):
    budget = None if used is None else {"used": used, "wrap_up_notices": 0}

    assert tool_calls_to_run(budget) == expected
