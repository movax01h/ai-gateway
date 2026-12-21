import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, cast
from uuid import uuid4

import structlog
from anthropic import APIStatusError
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Overwrite

from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agents.project_utils import resolve_project_name_for_tool
from duo_workflow_service.agents.prompt_adapter import BasePromptAdapter
from duo_workflow_service.agents.tool_call_validator import (
    retry_malformed_tool_calls,
    validate_tool_calls,
)
from duo_workflow_service.audit_events.web_tools import capture_native_web_calls
from duo_workflow_service.checkpointer.write_mode import (
    compaction_ui_chat_log_update,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.conversation.history_optimizer.optimizers.compaction import (
    CompactionOptimizer,
    build_compaction_agent_message,
    build_compaction_tool_card,
)
from duo_workflow_service.conversation.history_optimizer.pipeline import (
    HistoryOptimizerPipeline,
)
from duo_workflow_service.entities.native_web_history import (
    drop_unsecured_native_blocks,
    to_history,
)
from duo_workflow_service.entities.server_tool_blocks import (
    AgentTextSegment,
    ServerToolResults,
    discarded_server_tool_cards,
    warn_unmatched_server_tool_results,
)
from duo_workflow_service.entities.state import (
    TIER_ACCESS_DENIED_SUB_TYPE,
    ApprovalSource,
    ApprovalStateRejection,
    ChatWorkflowState,
    MessageTypeEnum,
    ToolInfo,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
    tool_calls_to_run,
)
from duo_workflow_service.errors.typing import (
    NotifiableAgentException,
    NotifiableException,
    ToolApprovalUnavailableError,
)
from duo_workflow_service.gitlab.gitlab_instance_info_service import (
    GitLabInstanceInfoService,
)
from duo_workflow_service.gitlab.gitlab_service_context import GitLabServiceContext
from duo_workflow_service.policies.tool_call_policy import (
    ALLOW,
    ASK,
    ToolCallPolicyUnavailable,
    ToolCallVerdict,
    log_applied_verdict,
    record_tool_call_policy_verdict,
)
from duo_workflow_service.slash_commands.error_handler import (
    SlashCommandValidationError,
)
from duo_workflow_service.slash_commands.goal_parser import is_slash_command
from duo_workflow_service.slash_commands.goal_parser import parse as slash_command_parse
from duo_workflow_service.tools import Toolset
from duo_workflow_service.tools.version_compatibility import (
    supports_chat_tool_call_limits,
)
from duo_workflow_service.tools.web_search import (
    WebSearchState,
    all_searches_skipped,
    is_agentcore_search_only,
)
from duo_workflow_service.tracking.errors import log_exception
from lib.billing_events.service import LLMOperationType
from lib.context import (
    LLMFinishReason,
    extract_finish_reason,
    record_approval_source,
)
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events.event_enum import EventEnum

log = structlog.stdlib.get_logger("chat_agent")

_COMMAND_TOOL_NAMES = {"run_command", "run_git_command"}
_GIT_COMMAND_TOOL_NAME = "run_git_command"


def _suggest_patterns(tool_name: str, tool_args: dict[str, Any]) -> list[str]:
    """Suggest glob patterns for a tool call.

    For command tools, suggests up to two patterns: the most specific prefix
    (one level broader than the exact command) and the broadest useful prefix
    (program + subcommand). Users can also type a custom glob in the UI.

    Example: 'docker compose -f dev.yml up -d'
    suggests: ['docker compose -f dev.yml up *', 'docker compose *']

    Note: uses naive whitespace splitting, so commands with quoted arguments
    (e.g. echo "hello world") may produce imprecise patterns. This is
    acceptable — patterns are suggestions, not security boundaries.
    """
    if tool_name not in _COMMAND_TOOL_NAMES:
        return []

    if tool_name == _GIT_COMMAND_TOOL_NAME:
        # run_git_command uses command (subcommand) + args schema.
        # Prepend "git" so patterns like "git checkout *" work intuitively.
        subcommand = tool_args.get("command") or ""
        args = tool_args.get("args") or ""
        command = (
            f"git {subcommand} {args}".strip() if args else f"git {subcommand}".strip()
        )
    else:
        # run_command uses either "command" (current schema) or "program"+"args" (legacy)
        command = tool_args.get("command") or ""
        if not command and "program" in tool_args:
            program = tool_args.get("program", "")
            args = tool_args.get("args", "")
            command = f"{program} {args}".strip() if args else program

    if not command:
        return []

    parts = command.split()
    if len(parts) <= 2:
        return []

    most_specific = " ".join(parts[:-1]) + " *"
    broadest = " ".join(parts[:2]) + " *"

    if most_specific == broadest:
        return [most_specific]

    return [most_specific, broadest]


class ChatAgent:
    def __init__(
        self,
        name: str,
        prompt_adapter: BasePromptAdapter,
        tools_registry: ToolsRegistry,
        toolset: Toolset,
        system_template_override: str | None,
        optimizer_pipeline: HistoryOptimizerPipeline,
        manual_compactor: CompactionOptimizer | None = None,
        tracker: ToolEventTracker | None = None,
        web_search: WebSearchState = WebSearchState(),
        allow_agent_to_request_user: bool = True,
        memory_block: str | None = None,
    ):
        self.name = name
        self.prompt_adapter = prompt_adapter
        self.tools_registry = tools_registry
        self.system_template_override = system_template_override
        self._optimizer_pipeline = optimizer_pipeline
        self._manual_compactor = manual_compactor
        self.toolset = toolset
        self._tracker = tracker
        self.web_search = web_search
        self._allow_agent_to_request_user = allow_agent_to_request_user
        self.memory_block = memory_block

    async def _get_approvals(
        self,
        message: AIMessage,
        preapproved_tools: List[str],
        state: ChatWorkflowState,
        max_tool_calls: Optional[int] = None,
    ) -> tuple[bool, list[UiChatLog], list[str], dict[str, str], dict[str, str]]:
        approval_required = False
        approval_messages = []
        requested_ids: list[str] = []
        skip_sources: dict[str, str] = {}
        policy_denials: dict[str, str] = {}

        # Calls past the limit are skipped without running, so they need no approval.
        for call in message.tool_calls[:max_tool_calls]:
            tool_name = call["name"]
            tool_args = call["args"]
            auto_approved_by_agentic_mock_model = getattr(
                self.prompt_adapter.get_model(),
                "_is_auto_approved_by_agentic_mock_model",
                False,
            )

            # Component pre-approval and the mock-model auto-approve short-circuit
            # the policy check entirely, so don't consult the (possibly remote)
            # approval policy for them.
            if (
                not self.tools_registry
                or tool_name in preapproved_tools
                or auto_approved_by_agentic_mock_model
            ):
                needs_approval = False
                skip_source = ApprovalSource.PREAPPROVED_CONFIG
            else:
                needs_approval, skip_source = await self._resolve_approval(
                    tool_name, tool_args
                )

            policy_verdict = await self._tool_call_policy_verdict(
                tool_name, tool_args, call.get("id")
            )
            verdict = policy_verdict.stricter(ASK if needs_approval else ALLOW)
            if verdict.decision == "deny":
                if call_id := call.get("id"):
                    policy_denials[call_id] = verdict.message
                continue
            needs_approval = verdict.decision == "ask"

            if not needs_approval:
                record_approval_source(call.get("id"), skip_source)
                if call_id := call.get("id"):
                    skip_sources[call_id] = skip_source

            if needs_approval:
                approval_required = True
                call_id = call.get("id")
                if call_id:
                    requested_ids.append(call_id)

                # A session that cannot prompt never shows this request — the halt
                # in _build_tool_response tracks UNAVAILABLE for these calls instead,
                # so skip REQUESTED to avoid double-counting a prompt nobody saw.
                if self._tracker and self._allow_agent_to_request_user:
                    self._tracker.track_tool_governance_event(
                        EventEnum.WORKFLOW_TOOL_APPROVAL_REQUESTED,
                        tool_name=tool_name,
                    )

                project_name = resolve_project_name_for_tool(state.get("project"), call)
                if project_name:
                    tool_info_args = {
                        **tool_args,
                        "project_name": project_name,
                    }
                else:
                    tool_info_args = tool_args
                tool_info = ToolInfo(name=tool_name, args=tool_info_args)
                suggested = _suggest_patterns(tool_name, tool_args)
                if suggested:
                    tool_info["suggested_patterns"] = suggested

                log.debug(
                    "Tool call requires approval",
                    extra={
                        "tool_name": tool_name,
                        "tool_info_keys": list(tool_info.keys()),
                        "suggested_patterns": suggested,
                    },
                )

                if verdict.message:
                    approval_messages.append(
                        self._make_agent_entry(
                            verdict.message,
                            f"{call_id}-policy" if call_id else None,
                        )
                    )

                approval_messages.append(
                    UiChatLog(
                        message_type=MessageTypeEnum.REQUEST,
                        message_sub_type=None,
                        content=f"Tool {tool_name} requires approval. Please confirm if you want to proceed.",
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        status=ToolStatus.SUCCESS,
                        correlation_id=None,
                        tool_info=tool_info,
                        additional_context=None,
                        message_id=call["id"],
                    )
                )

        return (
            approval_required,
            approval_messages,
            requested_ids,
            skip_sources,
            policy_denials,
        )

    async def _resolve_approval(
        self, tool_name: str, tool_args: dict
    ) -> tuple[bool, ApprovalSource]:
        """Resolve, in one policy round-trip, whether a tool call needs approval and (when it skips) the source that
        authorized the skip.

        ``resolve_approval_source`` returns ``None`` exactly when a fresh human
        decision is needed, otherwise the authorizing source. The source is only
        meaningful for the skip case, so the returned ``ApprovalSource`` is a
        don't-care placeholder when ``needs_approval`` is True.

        Resolution is best-effort and must not raise into the approval flow, but it also must
        never turn a resolution failure into an unprompted tool call: on failure
        (UnknownToolError, a transport error from the policy check) it degrades to requiring a
        fresh human decision (fail-closed), not to a skip.
        """
        try:
            resolved = await self.toolset.resolve_approval_source(tool_name, tool_args)
        except Exception:  # pylint: disable=broad-except
            log.debug(
                "Could not resolve approval source; requiring approval",
                extra={"tool_name": tool_name},
            )
            return True, ApprovalSource.PREAPPROVED_CONFIG

        if resolved is None:
            return True, ApprovalSource.PREAPPROVED_CONFIG
        return False, resolved

    async def _tool_call_policy_verdict(
        self, tool_name: str, tool_args: dict, tool_call_id: str | None
    ) -> ToolCallVerdict:
        try:
            verdict = await self.toolset.tool_call_policy_verdict(
                tool_name, tool_args, tool_call_id
            )
        except ToolCallPolicyUnavailable:
            return ALLOW
        except Exception:
            log.warning(
                "Could not get the tool call policy verdict, leaving it to the check before the tool runs",
                tool_name=tool_name,
                exc_info=True,
            )
            return ALLOW

        if verdict.decision != "allow":
            log_applied_verdict(
                tool_name, tool_call_id, verdict.decision, verdict.decision
            )

        record_tool_call_policy_verdict(tool_call_id, tool_name, verdict)

        return verdict

    def _handle_wrong_messages_order_for_tool_execution(
        self, history: List[BaseMessage]
    ) -> bool:
        # A special fix for the following use case:
        #
        # - A user is asked to approve/deny a tool execution
        # - The user stops the chat instead and specifies a follow up message
        #
        # LLM returns an error because a tool call execution was followed by a human message instead of a tool result
        #
        # Expected to be refactored in:
        # - https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/1461
        if len(history) > 1:
            tool_call_message = history[-2]
            user_message = history[-1]

            if (
                isinstance(tool_call_message, AIMessage)
                and len(tool_call_message.tool_calls) > 0
                and isinstance(user_message, HumanMessage)
            ):
                messages: list[BaseMessage] = [
                    ToolMessage(
                        content="Tool is cancelled and a user will provide a follow up message.",
                        tool_call_id=tool_call.get("id"),
                    )
                    for tool_call in getattr(tool_call_message, "tool_calls", [])
                ]

                history[-2:] = [
                    tool_call_message,
                    *messages,
                    user_message,
                ]
                return True

        return False

    def _handle_approval_rejection(
        self, history: List[BaseMessage], approval_state: ApprovalStateRejection
    ) -> bool:
        last_message = history[-1] if history else None

        # An empty text box for tool cancellation results in a 'null' message. Converting to None
        # todo: remove this line once we have fixed the frontend to return None instead of 'null'
        # https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/1259
        normalized_message = (
            None if approval_state.message == "null" else approval_state.message
        )

        tool_message = (
            f"Tool is cancelled temporarily as user has a comment. Comment: {normalized_message}"
            if normalized_message
            else "Tool is cancelled by user. Don't run the command and stop tool execution in progress."
        )

        messages: list[BaseMessage] = [
            ToolMessage(
                content=tool_message,
                tool_call_id=tool_call.get("id"),
            )
            for tool_call in getattr(last_message, "tool_calls", [])
        ]

        history.extend(messages)
        return bool(messages)

    async def _get_agent_response(
        self,
        state: ChatWorkflowState,
        operation_type: Optional[LLMOperationType] = None,
    ) -> BaseMessage:
        return await self.prompt_adapter.get_response(
            state,
            system_template_override=self.system_template_override,
            memory_block=self.memory_block,
            web_search=self.web_search,
            operation_type=operation_type,
        )

    def _operation_type(self, state: ChatWorkflowState) -> Optional[LLMOperationType]:
        # Native search needs no call after the search, so the one AgentCore adds is not billed.
        history = state.get("conversation_history", {}).get(self.name, [])
        if not history or not isinstance(history[-1], ToolMessage):
            return None

        ai_index = next(
            (
                i
                for i in reversed(range(len(history)))
                if isinstance(history[i], AIMessage)
            ),
            None,
        )
        if ai_index is None:
            return None

        last_ai = history[ai_index]
        if not is_agentcore_search_only(last_ai, self.toolset):
            return None

        # The call after the first fully skipped response stays unbilled; the call after
        # each one that follows it in a row is billed, so a model that keeps searching pays.
        previous = next(
            (
                i
                for i in reversed(range(ai_index))
                if not isinstance(history[i], ToolMessage)
            ),
            -1,
        )
        if all_searches_skipped(
            history[: ai_index + 1], self.toolset
        ) and all_searches_skipped(history[: previous + 1], self.toolset):
            return None

        return LLMOperationType.WEB_SEARCH_AGENTCORE

    async def _build_response(
        self,
        agent_response: BaseMessage,
        history_message: BaseMessage,
        state: ChatWorkflowState,
    ) -> Dict[str, Any]:
        result = {
            "conversation_history": {self.name: [history_message]},
            "status": WorkflowStatusEnum.INPUT_REQUIRED,
        }

        self._build_ui_chat_log(agent_response, state, result)
        capture_native_web_calls(
            agent_response.content,
            agent_response.response_metadata.get("model_name"),
        )

        if isinstance(agent_response, AIMessage) and agent_response.tool_calls:
            await self._build_tool_response(agent_response, state, result)

        return result

    def _build_text_response(
        self,
        agent_response: BaseMessage,
        state: ChatWorkflowState,
        result: Dict[str, Any],
    ):
        content = agent_response.text()
        ui_chat_log = []

        if content:
            tier_payload = self._extract_tier_access_denied(state)
            ui_chat_log.append(
                self._make_agent_entry(content, agent_response.id, tier_payload)
            )
        result["ui_chat_log"] = ui_chat_log

    def _build_ui_chat_log(
        self,
        agent_response: BaseMessage,
        state: ChatWorkflowState,
        result: Dict[str, Any],
    ) -> None:
        """Build ``ui_chat_log``, segmenting text around server-tool blocks."""
        content = agent_response.content
        if not isinstance(content, list):
            self._build_text_response(agent_response, state, result)
            return

        tier_payload = self._extract_tier_access_denied(state)
        # Final message: complete enough for unmatched results to mean a shape change.
        warn_unmatched_server_tool_results(content)
        results = ServerToolResults(content)

        entries: list[UiChatLog] = []
        for segment in results.segments(agent_response.id):
            if isinstance(segment, AgentTextSegment):
                # Tier-access-denied styling belongs on the leading text only.
                seg_tier = tier_payload if segment.index == 0 else None
                entries.append(
                    self._make_agent_entry(segment.text, segment.key, seg_tier)
                )
            else:
                entries.append(results.build_ui_chat_log(segment.block, settled=True))

        result["ui_chat_log"] = entries

    def _truncation_notice(self, agent_response: BaseMessage) -> Optional[UiChatLog]:
        """Say that the output token limit cut the turn's last response short.

        A response that ends on the limit while the model is still thinking holds no text, so nothing else in
        ``ui_chat_log`` tells the user why the turn ended. A response with a tool call, also one cut off inside its
        arguments (``invalid_tool_calls``), gets no notice: the workflow routes it to the tools and the turn goes on.
        """
        finish_reason = extract_finish_reason(agent_response.response_metadata)
        if finish_reason not in LLMFinishReason.truncation_values():
            return None
        if isinstance(agent_response, AIMessage) and (
            agent_response.tool_calls or agent_response.invalid_tool_calls
        ):
            return None

        if agent_response.text():
            content = (
                "This response was cut off because it reached the model's output limit."
            )
        else:
            content = (
                "GitLab Duo stopped without an answer: the model used its whole output limit on reasoning. "
                "Sending the same message again is likely to end the same way and uses the same tokens. "
                "Pick a lower effort level or another model first."
            )

        return UiChatLog(
            message_type=MessageTypeEnum.AGENT,
            message_sub_type=None,
            content=content,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.FAILURE,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            message_id=f"error-{uuid4()!s}",
        )

    def _make_agent_entry(
        self,
        text: str,
        message_id: Optional[str],
        tier_payload: Optional[Dict[str, Any]] = None,
    ) -> UiChatLog:
        """Create an AGENT ``UiChatLog`` entry."""
        chat_log = UiChatLog(
            message_type=MessageTypeEnum.AGENT,
            message_sub_type=TIER_ACCESS_DENIED_SUB_TYPE if tier_payload else None,
            content=text,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            message_id=message_id,
        )
        if tier_payload and tier_payload.get("required_plan") is not None:
            chat_log["required_plan"] = tier_payload["required_plan"]
        return chat_log

    def _extract_tier_access_denied(
        self, state: ChatWorkflowState
    ) -> Optional[Dict[str, Any]]:
        """Return tier_access_denied payload from the current turn's ToolMessages, else None.

        Relies on the new agent_response NOT yet being in state["conversation_history"]
        """
        history = state.get("conversation_history", {}).get(self.name, [])
        for msg in reversed(history):
            if isinstance(msg, AIMessage):
                return None
            if not isinstance(msg, ToolMessage):
                continue
            content = msg.content
            if (
                not isinstance(content, str)
                or TIER_ACCESS_DENIED_SUB_TYPE
                not in content  # fast path: skip json.loads when payload can't match
            ):
                continue
            try:
                payload = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                continue
            if (
                isinstance(payload, dict)
                and payload.get("error") == TIER_ACCESS_DENIED_SUB_TYPE
            ):
                return payload
        return None

    async def _build_tool_response(
        self,
        agent_response: AIMessage,
        state: ChatWorkflowState,
        result: Dict[str, Any],
    ):
        result["status"] = WorkflowStatusEnum.EXECUTION
        max_tool_calls = (
            tool_calls_to_run(state.get("tool_call_budget"))
            if is_feature_enabled(FeatureFlag.DUO_CHAT_TOOL_CALL_LIMITS)
            and supports_chat_tool_call_limits()
            else None
        )
        result["max_tool_calls"] = max_tool_calls

        preapproved_tools = state.get("preapproved_tools") or []
        (
            tools_need_approval,
            approval_messages,
            requested_ids,
            skip_sources,
            policy_denials,
        ) = await self._get_approvals(
            agent_response, preapproved_tools, state, max_tool_calls
        )

        if len(agent_response.tool_calls) > 0 and tools_need_approval:
            # A session that cannot prompt has no one to answer, so halt with an
            # explicit error instead of parking in TOOL_CALL_APPROVAL_REQUIRED forever.
            if not self._allow_agent_to_request_user:
                # approval_messages holds an entry for every call that needs
                # approval, id-less calls included, which requested_ids would
                # miss; the ToolsApprovalComponent halt reads names the same way.
                tool_names = []
                for message in approval_messages:
                    info = message.get("tool_info")
                    if info:
                        tool_names.append(info["name"])
                if self._tracker:
                    for tool_name in tool_names:
                        self._tracker.track_tool_governance_event(
                            EventEnum.WORKFLOW_TOOL_APPROVAL_UNAVAILABLE,
                            tool_name=tool_name,
                        )
                raise ToolApprovalUnavailableError(tool_names)

            result["status"] = WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED
            result["ui_chat_log"].extend(approval_messages)
            # Persist which calls required a fresh decision so the approval-resume
            # path (ChatWorkflow._record_approved_tool_sources) attributes the
            # client's source to exactly those, not pre-approved/session-reused
            # calls in the same batch.
            result["tool_call_approval_requested"] = requested_ids
            result["tool_call_skip_sources"] = skip_sources
            result["tool_call_policy_denials"] = policy_denials

    def _create_error_response(self, error: Exception) -> Dict[str, Any]:
        log.info("We are hitting an error while making an llm call.")

        if isinstance(error, APIStatusError) and 500 <= error.status_code < 600:
            ui_content = (
                "There was an error connecting to the chosen LLM provider, please contact support "
                "if the issue persists."
            )
        else:
            ui_content = (
                "There was an error processing your request in the Duo Agent Platform, please contact support "
                "if the issue persists."
            )

        raise NotifiableException(ui_content) from error

    @staticmethod
    def _append_optimizer_ui_logs(
        base: List[UiChatLog],
        optimizer_logs: List[UiChatLog],
    ) -> List[UiChatLog]:
        """Append optimizer-produced UI entries after the base entries.

        The optimizer runs before the assistant LLM call, so chronologically the optimizer events happen first. Front
        end sorts UI entries by timestamp, so the displayed order remains optimizer → assistant regardless of array
        position. Appending (rather than prepending) is what the front end currently requires to render the compaction
        tool card; prepending causes it to be silently dropped.
        """
        if not optimizer_logs:
            return base
        return [*base, *optimizer_logs]

    def _replace_history_update(
        self, state: ChatWorkflowState, messages: List[BaseMessage]
    ) -> Overwrite:
        """Whole-channel update replacing this agent's history.

        A rewrite must be returned as a channel update, never applied by mutating the
        input state: the input aliases the live channel value and the checkpointer's
        delta baseline, so an in-place edit is invisible to persistence and the
        rewrite is lost on the next turn
        (https://gitlab.com/gitlab-org/gitlab/-/issues/623342). ``Overwrite`` bypasses
        the append-only reducer; spreading the current value keeps other agents' keys.
        """
        return Overwrite({**state["conversation_history"], self.name: messages})

    def _detect_compact_command(
        self, state: ChatWorkflowState
    ) -> tuple[bool, str | None]:
        """Detect a trailing ``/compact`` slash command in conversation history.

        Returns:
            A ``(detected, user_instruction)`` tuple. ``detected`` is True when
            the last ``HumanMessage`` is ``/compact`` (with any trailing text).
            ``user_instruction`` is the text after ``/compact`` (or ``None`` if
            absent or not detected), forwarded to the manual compaction prompt.
        """
        history = state.get("conversation_history", {}).get(self.name, [])
        if not history or not isinstance(history[-1], HumanMessage):
            return False, None
        last_content = history[-1].content
        if not isinstance(last_content, str) or not is_slash_command(last_content):
            return False, None
        command_name, remaining_text = slash_command_parse(last_content)
        if command_name != "compact":
            return False, None
        return True, remaining_text

    async def _handle_manual_compaction(
        self,
        state: ChatWorkflowState,
        user_instruction: str | None,
    ) -> Dict[str, Any]:
        """Handle a user-initiated ``/compact`` slash command.

        Runs compaction in manual mode and returns the compacted history as a channel update plus a tool-card UI entry.
        On failure or no-op, returns a status entry and leaves history unchanged.
        """
        if self._manual_compactor is None:
            return {
                "status": WorkflowStatusEnum.INPUT_REQUIRED,
                "ui_chat_log": [
                    build_compaction_tool_card(
                        trigger="manual",
                        result=None,
                        content="Compaction failed",
                        status=ToolStatus.FAILURE,
                    ),
                    build_compaction_agent_message("Compaction is not available."),
                ],
            }

        # `/compact` returns before the optimizer pipeline, so it needs the pipeline's native web backstop itself.
        history = drop_unsecured_native_blocks(
            state["conversation_history"].get(self.name, [])
        )
        history_to_compact = history[:-1]

        if not history_to_compact:
            return {
                "status": WorkflowStatusEnum.INPUT_REQUIRED,
                "ui_chat_log": [
                    build_compaction_tool_card(
                        trigger="manual",
                        result=None,
                        content="Nothing to compact",
                        status=ToolStatus.SUCCESS,
                    ),
                    build_compaction_agent_message(
                        "There is no conversation history to compact yet."
                    ),
                ],
            }

        result = await self._manual_compactor.optimize_manual(
            history_to_compact,
            user_instruction=user_instruction,
        )

        if not result.succeeded:
            log.warning(
                "Manual compaction did not produce a summary",
                agent_name=self.name,
                error_type=(
                    type(result.error).__name__ if result.error is not None else None
                ),
                was_compacted=result.was_compacted,
            )
            return {
                "status": WorkflowStatusEnum.INPUT_REQUIRED,
                "ui_chat_log": list(result.ui_chat_logs),
            }

        return {
            "status": WorkflowStatusEnum.INPUT_REQUIRED,
            "conversation_history": self._replace_history_update(
                state, result.messages
            ),
            "ui_chat_log": compaction_ui_chat_log_update(list(result.ui_chat_logs)),
        }

    def awaits_user_input(self, state: ChatWorkflowState) -> bool:
        """Whether the turn already ended in a reply, so ``run`` returns without calling the model."""
        history = state.get("conversation_history", {}).get(self.name, [])
        return (
            not state.get("approval")
            and bool(history)
            and isinstance(history[-1], AIMessage)
            and not history[-1].tool_calls
        )

    async def _retry_malformed_tool_calls(
        self,
        agent_response: AIMessage,
        validation_errors: list[ToolMessage],
        state: ChatWorkflowState,
        discarded_cards: List[UiChatLog],
    ) -> BaseMessage:
        """Retry a malformed response, adding the cards of the search results each retried response holds.

        A retried response stays in the history, so no later response brings its cards, and the copy the history
        stores no longer holds its search results: the cards are built from the response as the model sent it.
        """
        retried_response: BaseMessage = agent_response

        async def get_retry_response(retry_state: ChatWorkflowState) -> BaseMessage:
            nonlocal retried_response
            discarded_cards.extend(discarded_server_tool_cards(retried_response))
            retried_response = await self._get_agent_response(retry_state)
            return retried_response

        kept_response = await retry_malformed_tool_calls(
            toolset=self.toolset,
            agent_response=agent_response,
            validation_errors=validation_errors,
            state=state,
            agent_name=self.name,
            get_agent_response=get_retry_response,
        )
        if kept_response is not retried_response:
            # Every retry failed: the last response is replaced by an error message, so it is thrown away too.
            discarded_cards.extend(discarded_server_tool_cards(retried_response))
        return kept_response

    async def run(self, state: ChatWorkflowState) -> Dict[str, Any]:
        approval_state = state.get("approval", None)
        operation_type = self._operation_type(state)

        # Work on a copy: the input state aliases the live channel value and the
        # checkpointer's delta baseline (see _replace_history_update), so every
        # history change below must flow back as a channel update, never as a
        # mutation of the input.
        history: List[BaseMessage] = list(
            state.get("conversation_history", {}).get(self.name, [])
        )
        history_modified = False

        # When the conversation ends with an AIMessage (no new user input), we have two scenarios:
        # 1. AIMessage has pending tool_calls: This occurs when the workflow was interrupted
        #    mid-execution (e.g., during RETRY after connection loss). We insert synthetic
        #    ToolMessages to satisfy LLM's expectation of tool results, allowing it to
        #    respond gracefully about the interruption.
        # 2. AIMessage has no tool_calls: The AI already responded, and there's no new user
        #    input to process. Return INPUT_REQUIRED to wait for actual user input.
        if self.awaits_user_input(state):
            log.info(
                "No new user input detected, skipping LLM call",
                last_message_type=type(history[-1]).__name__,
            )
            return {
                "status": WorkflowStatusEnum.INPUT_REQUIRED,
                "ui_chat_log": [],
            }

        if not approval_state:
            if history and isinstance(history[-1], AIMessage):
                last_ai = history[-1]

                if getattr(last_ai, "tool_calls", None):
                    log.warning(
                        "Agent called with pending tool_calls - inserting cancellation messages",
                        tool_call_count=len(last_ai.tool_calls),
                    )
                    synthetic_tool_messages = [
                        ToolMessage(
                            content=(
                                "Tool execution was interrupted. Retry this tool call,"
                                " or stop and report to the user if you detect you"
                                " are in a retry loop."
                            ),
                            tool_call_id=tc.get("id"),
                        )
                        for tc in last_ai.tool_calls
                    ]
                    history.extend(synthetic_tool_messages)
                    history_modified = True

        is_compact, compact_user_instruction = self._detect_compact_command(state)
        if is_compact:
            return await self._handle_manual_compaction(state, compact_user_instruction)

        history_modified |= self._handle_wrong_messages_order_for_tool_execution(
            history
        )

        # Handle approval rejection
        if isinstance(approval_state, ApprovalStateRejection):
            history_modified |= self._handle_approval_rejection(history, approval_state)

        (
            optimized_history,
            optimization_results,
        ) = await self._optimizer_pipeline.optimize(history)
        history_optimized = any(result.was_modified for result in optimization_results)
        history_modified |= history_optimized
        history = optimized_history
        # The LLM call reads the state, so rebind the working history on a copy.
        state = cast(
            ChatWorkflowState,
            {
                **state,
                "conversation_history": {
                    **state["conversation_history"],
                    self.name: history,
                },
            },
        )
        optimizer_ui_logs: List[UiChatLog] = [
            entry for result in optimization_results for entry in result.ui_chat_logs
        ]
        # retry_malformed_tool_calls appends its correction trace to the working
        # history; growth past this point must persist so the stored history
        # matches what the model saw.
        pre_llm_message_count = len(history)
        # The cards of the search results in a malformed response that was retried.
        discarded_cards: List[UiChatLog] = []

        try:
            with GitLabServiceContext(
                GitLabInstanceInfoService(),
                project=state.get("project"),
                namespace=state.get("namespace"),
            ):
                agent_response = await self._get_agent_response(state, operation_type)

                # Check for abnormal finish reasons
                finish_reason = extract_finish_reason(agent_response.response_metadata)
                if finish_reason in LLMFinishReason.abnormal_values():
                    log.warning(f"LLM stopped abnormally with reason: {finish_reason}")

                # Validate tool calls before building the response. If malformed, retry the call.
                if isinstance(agent_response, AIMessage) and agent_response.tool_calls:
                    validation_errors = validate_tool_calls(
                        self.toolset, agent_response
                    )
                    if validation_errors:
                        # Denied tools are stripped from the toolset, so attempts
                        # to call them surface here as validation errors.
                        if self._tracker:
                            for call in agent_response.tool_calls:
                                if call["name"] in self.toolset.denied_tools:
                                    self._tracker.track_tool_governance_event(
                                        EventEnum.WORKFLOW_TOOL_BLOCKED,
                                        tool_name=call["name"],
                                    )
                        agent_response = await self._retry_malformed_tool_calls(
                            agent_response, validation_errors, state, discarded_cards
                        )

            history_message = to_history(agent_response)
            response = await self._build_response(
                agent_response, history_message, state
            )
            response["ui_chat_log"] = [*discarded_cards, *response["ui_chat_log"]]
            truncation_notice = self._truncation_notice(agent_response)
            if truncation_notice:
                response["ui_chat_log"].append(truncation_notice)
            if history_modified or len(history) > pre_llm_message_count:
                response["conversation_history"] = self._replace_history_update(
                    state, [*history, history_message]
                )
            ui_chat_logs = self._append_optimizer_ui_logs(
                response["ui_chat_log"], optimizer_ui_logs
            )
            response["ui_chat_log"] = (
                compaction_ui_chat_log_update(ui_chat_logs)
                if history_optimized
                else ui_chat_logs
            )
            return response

        except SlashCommandValidationError as error:
            log_exception(
                error, extra={"context": "User provided an invalid slash command"}
            )
            # Handle invalid slash commands with a user-friendly message
            error_message = AIMessage(content=str(error))
            ui_chat_log = UiChatLog(
                message_type=MessageTypeEnum.AGENT,
                message_sub_type=None,
                content=str(error),
                timestamp=datetime.now(timezone.utc).isoformat(),
                status=ToolStatus.FAILURE,
                correlation_id=None,
                tool_info=None,
                additional_context=None,
                message_id=f"error-{uuid4()!s}",
            )
            ui_chat_logs = self._append_optimizer_ui_logs(
                [ui_chat_log], optimizer_ui_logs
            )
            history_update: Dict[str, Any] | Overwrite = {self.name: [error_message]}
            if history_modified or len(history) > pre_llm_message_count:
                history_update = self._replace_history_update(
                    state, [*history, error_message]
                )
            return {
                "conversation_history": history_update,
                "status": WorkflowStatusEnum.INPUT_REQUIRED,
                "ui_chat_log": (
                    compaction_ui_chat_log_update(ui_chat_logs)
                    if history_optimized
                    else ui_chat_logs
                ),
            }
        except NotifiableAgentException:
            # The unanswerable-approval halt carries its own safe UI message; let it
            # propagate instead of masking it with the generic error response.
            raise
        except Exception as error:
            log_exception(error, extra={"context": "Error processing chat agent"})
            return self._create_error_response(error)
