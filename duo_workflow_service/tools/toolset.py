import collections.abc
import enum
import re
import types
from typing import (
    Any,
    Collection,
    Mapping,
    Optional,
    Protocol,
    Type,
    Union,
    cast,
    get_args,
    get_origin,
)

import structlog
from langchain.tools import BaseTool
from langchain_core.messages import ToolCall
from langchain_core.tools import ToolException
from pydantic import BaseModel, ValidationError

from duo_workflow_service.entities.state import ApprovalSource
from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.policies.tool_call_policy import ALLOW, ToolCallVerdict
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from lib.context import record_approval_source

log = structlog.stdlib.get_logger(__name__)

# Tool option value that resolves to the workflow's project id, so a flow can
# pin a tool to the project it was started on.
WORKFLOW_PROJECT_ID_OPTION = "context:project_id"

_SEQUENCE_TYPES = (list, tuple, set, frozenset, collections.abc.Sequence)


def _field_expects_sequence(annotation: Any) -> bool:
    """Whether a Pydantic field annotation accepts a list/tuple/set (recursing through Optional/Union).

    A str/bytes is itself a Sequence but is iterated character by character, which is the footgun we want to flag, so
    only the collection types above count. Handles both ``typing.Union`` and the ``X | None`` form
    (``types.UnionType``), and a bare builtin collection (``list``), which ``get_origin`` returns as ``None``.
    """
    if annotation in _SEQUENCE_TYPES:
        return True
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return any(_field_expects_sequence(arg) for arg in get_args(annotation))
    return origin in _SEQUENCE_TYPES


# The sources a call can skip approval with; anything else persisted is dropped.
_SKIP_SOURCES = frozenset(
    {
        ApprovalSource.AUTO_MODE.value,
        ApprovalSource.PREAPPROVED_CONFIG.value,
        ApprovalSource.SESSION_APPROVAL.value,
    }
)
# A value shaped like a context reference. Only the known one is accepted, so a
# typo fails at load; any other text, such as "context: notes", stays literal.
_CONTEXT_REFERENCE = re.compile(r"\s*context:[\w.\-]+\s*")

ToolType = Union[BaseTool, Type[BaseModel]]


class ApprovalPolicy(Protocol):
    """Policy that decides whether a specific tool call requires human approval."""

    async def approval_required(
        self, tool_name: str, tool_args: Optional[dict[Any, Any]] = None
    ) -> bool: ...


class OnApprovalNeeded(enum.StrEnum):
    """What happens to a call that needs approval: ask the user, or, when nobody can answer, halt or deny it."""

    ASK = "ask"
    HALT = "halt"
    DENY = "deny"


class UnknownToolError(Exception):
    """Exception raised when trying to access an unknown tool."""


class MalformedToolCallError(Exception):
    tool_call: ToolCall

    def __init__(self, msg: str, tool_call: ToolCall):
        super().__init__(msg)
        self.tool_call = tool_call


class Toolset(collections.abc.Mapping):
    _all_tools: dict[str, ToolType]
    _pre_approved: set[str]
    _promoted: set[str]
    _promotable: set[str]
    _executable_tools: dict[str, BaseTool]
    _tool_options: dict[str, dict[str, Any]]
    _approval_policy: Optional[ApprovalPolicy]
    _denied_tools: set[str]
    _project: Optional[Project]

    def __init__(
        self,
        pre_approved: set[str],
        all_tools: dict[str, ToolType],
        tool_options: Optional[dict[str, dict[str, Any]]] = None,
        approval_policy: Optional[ApprovalPolicy] = None,
        denied_tools: Optional[set[str]] = None,
        promoted: Optional[set[str]] = None,
        promotable: Optional[set[str]] = None,
        project: Optional[Project] = None,
        on_approval_needed: OnApprovalNeeded = OnApprovalNeeded.HALT,
    ):
        """Initialize a Toolset with pre-approved tools and all available tools.

        Args:
            pre_approved: A list of tool names that are pre-approved for use.
            all_tools: A lists of all enabled tools.
            tool_options: Optional dict mapping tool names to their option overrides.
            approval_policy: Optional policy consulted for per-call approval
                decisions (e.g. session approvals persisted on the GitLab instance).
            denied_tools: Optional set of tool names stripped from this toolset by
                governance deny rules. Agent platform v1 tool nodes halt the flow with
                ToolBlockedByAdministratorError when the LLM calls one. Legacy executors
                only track the call.
            promoted: Optional subset of ``pre_approved`` that only auto mode promotion
                pre-approved this turn.
            promotable: Optional names in the session's signed promote list, whether or
                not this turn is in auto mode.
            project: The workflow's project, which ``context:project_id`` options resolve to.
            on_approval_needed: What a call that needs approval gets in this session: ask the
                user, or halt or deny it when nobody can answer. Defaults to ``HALT``.
        """
        self._all_tools = all_tools
        self._pre_approved = pre_approved
        self._promoted = set(promoted or set())
        self._promotable = set(promotable or set())
        self._tool_options = tool_options or {}
        self._approval_policy = approval_policy
        self._denied_tools = set(denied_tools or set())
        self._project = project
        self._on_approval_needed = on_approval_needed

        for tool_name, options in self._tool_options.items():
            tool = self._all_tools.get(tool_name)
            if isinstance(tool, BaseTool):
                self._validate_tool_options(tool_name, tool, options)

        self._executable_tools: dict[str, BaseTool] = {
            tool.name: tool
            for tool in self._all_tools.values()
            if isinstance(tool, BaseTool)
        }

    @property
    def bindable(self) -> list[ToolType]:
        return list(self._all_tools.values())

    @property
    def promotable(self) -> set[str]:
        """Names in the session's signed promote list, whether or not this turn is in auto mode."""
        return self._promotable

    def replay_skip_source(
        self,
        tool_call: Mapping[str, Any],
        skip_sources: Any,
        also_pre_approved: Collection[str] = (),
    ) -> Optional[str]:
        """Record the approval source persisted for a call that skipped approval before an approval interrupt.

        The approval_sources registry is per invocation and an approval always arrives as a new one, so the source
        decided before the interrupt is replayed, not re-derived from this request, whose mode can differ. Returns the
        recorded source, or None when nothing usable was persisted (an older checkpoint). The session owner can write
        checkpoints, so a source this request does not back is dropped and logged.
        """
        tool_call_id = tool_call.get("id")
        if not tool_call_id or not isinstance(skip_sources, dict):
            return None
        source = skip_sources.get(tool_call_id)
        if source is None:
            return None
        tool_name = tool_call.get("name", "")
        if (
            not isinstance(source, str)
            or source not in _SKIP_SOURCES
            or not self._backs_skip_source(tool_name, source, also_pre_approved)
        ):
            log.info(
                "Dropped a replayed approval source this request does not confirm",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                claimed_approval_source=(
                    source
                    if isinstance(source, str) and source in _SKIP_SOURCES
                    else "invalid"
                ),
                pre_approved=tool_name in self._pre_approved,
                promoted=tool_name in self._promoted,
                promotable=tool_name in self._promotable,
            )
            return None
        record_approval_source(tool_call_id, source)
        return source

    def _backs_skip_source(
        self, tool_name: str, source: str, also_pre_approved: Collection[str]
    ) -> bool:
        """Whether this request backs a replayed source.

        `auto_mode` only for a tool the signed promote list makes promotable, `preapproved_config` only for a tool
        pre-approved by configuration (the registry, the chat state's or the component's list), `session_approval`
        only for a tool not pre-approved by configuration. A session approval is taken as stored: re-checking it would
        cost a call to the GitLab instance.
        """
        config_pre_approved = (
            tool_name in self._pre_approved - self._promoted
            or tool_name in also_pre_approved
        )
        if source == ApprovalSource.AUTO_MODE:
            return tool_name in self._promotable and not config_pre_approved
        if source == ApprovalSource.PREAPPROVED_CONFIG:
            return config_pre_approved
        # After "approve and enter auto mode" a session-approved tool is promoted, so in `_pre_approved` too.
        return not config_pre_approved

    @property
    def on_approval_needed(self) -> OnApprovalNeeded:
        """What a call that needs approval gets in this session."""
        return self._on_approval_needed

    @property
    def denied_tools(self) -> set[str]:
        """Tool names stripped from this toolset by governance deny rules."""
        return self._denied_tools

    def __getitem__(self, tool_name: str) -> BaseTool:
        """Get an executable tool by name.

        Args:
            tool_name: The name of the tool to get.

        Returns:
            The requested tool.

        Raises:
            KeyError: If the tool is not found.
        """
        if tool_name not in self._executable_tools:
            raise KeyError(f"Tool '{tool_name}' does not exist in executable tools")

        return self._executable_tools[tool_name]

    def __iter__(self):
        """Return an iterator over executable tool names and classes."""
        return iter(self._executable_tools)

    def __len__(self) -> int:
        """Return the number of executable tools."""
        return len(self._executable_tools)

    def resolve_tool_args(
        self, tool_name: str, args: dict[str, Any], *, log_event: bool = True
    ) -> dict[str, Any]:
        """Return ``args`` with the flow's tool options for ``tool_name`` applied.

        Executors call this before running a tool, so options override model-supplied
        values. ``args`` is not mutated.

        Args:
            tool_name: The name of the tool.
            args: The arguments the model supplied.
            log_event: Whether to log a refused or overridden project ID. The policy verdict passes
                ``False``, so the run that follows logs each of them once.

        Raises:
            ToolException: If an option pins the workflow's project and there is none.
        """
        resolved = dict(args)
        for key, value in self._tool_options.get(tool_name, {}).items():
            if value == WORKFLOW_PROJECT_ID_OPTION:
                value = self._workflow_project_id(
                    tool_name, key, args.get(key), log_event
                )
            resolved[key] = value
        return resolved

    def _workflow_project_id(
        self, tool_name: str, key: str, model_value: Any, log_event: bool
    ) -> str:
        project_id = self._project.get("id") if self._project else None
        if project_id is None:
            if log_event:
                log.warning(
                    "Tool call refused: tool is pinned to the workflow project",
                    tool_name=tool_name,
                    control_name=WORKFLOW_PROJECT_ID_OPTION,
                    reason="no_workflow_project",
                )
            raise ToolException(
                f"{tool_name} is limited to the workflow's project, "
                "and this workflow has no project."
            )
        if (
            log_event
            and model_value is not None
            and str(model_value) != str(project_id)
        ):
            log.info(
                "Tool argument overridden by flow tool option",
                tool_name=tool_name,
                control_name=WORKFLOW_PROJECT_ID_OPTION,
                reason="model_value_overridden",
                option=key,
                model_value=str(model_value),
                pinned_value=str(project_id),
            )
        return str(project_id)

    def approved(self, tool_name: str) -> bool:
        """Check if a tool is pre-approved for use.

        This only checks static privilege-level pre-approval by name. Use
        `resolve_approval_source` for the full per-call decision, which also
        consults session approvals via the approval policy.

        Deprecated: new callers should use `resolve_approval_source`. This method
        is slated for removal together with `ToolsApprovalComponent`, its
        last production caller.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is pre-approved, False otherwise.

        Raises:
            UnknownToolError: If the tool is not found in all_tools.
        """
        if tool_name not in self._all_tools:
            raise UnknownToolError(f"Tool '{tool_name}' does not exist")

        return tool_name in self._pre_approved

    async def resolve_approval_source(
        self, tool_name: str, tool_args: Optional[dict[Any, Any]] = None
    ) -> Optional[ApprovalSource]:
        """Resolve the source that lets a specific tool call skip human approval.

        Pre-approved tools skip approval on registry grounds: a privilege group,
        an admin `allow` rule, or auto mode promotion. Other tools are checked
        against the approval policy, which may consult session approvals
        persisted on the GitLab instance. See `approved` for the name-only
        pre-approval check.

        Args:
            tool_name: The name of the tool to check.
            tool_args: The arguments passed to the tool.

        Returns:
            None if the tool call requires human approval; otherwise the source
            of the skip: `ApprovalSource.AUTO_MODE` for a tool only auto mode
            promotion pre-approved, `ApprovalSource.PREAPPROVED_CONFIG` for any
            other registry pre-approval (privilege group or admin `allow` rule), or
            `ApprovalSource.SESSION_APPROVAL` when the approval policy (a
            session approval persisted on the GitLab instance) grants it.

        Raises:
            UnknownToolError: If the tool is not found in all_tools.
        """
        if tool_name not in self._all_tools:
            raise UnknownToolError(f"Tool '{tool_name}' does not exist")

        # Pre-approval is decided here so it holds even without a policy;
        # the policy (ToolsRegistry) re-checking it is redundant, not a
        # separate approval layer.
        if tool_name in self._promoted:
            log.debug(
                "Tool call approval skipped: auto mode promotion",
                tool_name=tool_name,
            )
            return ApprovalSource.AUTO_MODE

        if tool_name in self._pre_approved:
            log.debug(
                "Tool call approval skipped: registry pre-approval",
                tool_name=tool_name,
            )
            return ApprovalSource.PREAPPROVED_CONFIG

        if self._approval_policy is None:
            return None

        if await self._approval_policy.approval_required(tool_name, tool_args):
            return None

        # The privilege pre-approved set is already excluded above, so a
        # policy "approved" answer can only come from a session approval.
        return ApprovalSource.SESSION_APPROVAL

    async def tool_call_policy_verdict(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_call_id: str | None = None,
    ) -> ToolCallVerdict:
        tool = self._executable_tools.get(tool_name)

        if not isinstance(tool, DuoBaseTool):
            return ALLOW

        # The run resolves the args again and logs a refused or overridden project ID, so resolve them here without
        # logging. A pin with no workflow project raises: the check before the tool runs refuses the call, so the
        # verdict allows it.
        try:
            resolved = self.resolve_tool_args(tool_name, tool_args, log_event=False)
        except ToolException:
            return ALLOW

        return await tool.tool_call_policy_verdict(resolved, tool_call_id)

    @staticmethod
    def _validate_tool_options(
        tool_name: str, tool: BaseTool, options: dict[str, Any]
    ) -> None:
        """Validate that each option key is a valid parameter on the tool's input schema, that its value matches the
        field's declared type, and that option values do not contain deeply nested structures.

        Args:
            tool_name: The name of the tool.
            tool: The BaseTool instance.
            options: The option overrides to validate.

        Raises:
            ValueError: If an option key is not a valid parameter for the tool, its value does not match the field's
                declared type, or an option value contains nested structures.
                The ``context:project_id`` reference is exempt from the type check.
        """
        schema_cls = cast(Type[BaseModel], tool.get_input_schema())
        model_fields = schema_cls.model_fields
        for key in options:
            if key not in model_fields:
                raise ValueError(
                    f"Invalid tool option '{key}' for tool '{tool_name}'. "
                    f"Valid parameters are: {sorted(model_fields.keys())}"
                )
        Toolset._validate_tool_option_values(tool_name, options)
        for key, value in options.items():
            annotation = model_fields[key].annotation
            # Every option is checked once at load, rather than failing on every tool call. It is validated alone
            # through the tool's own input schema (field validators, Field limits and before-validators included)
            # in lax mode, matching the validation the tool gets when it runs, so values it would coerce, such as
            # "123" for an int or "[1, 2]" for a list of ids, still pass. A flow sets only some of the fields, so
            # only the errors on this option count: errors on the fields it leaves out (required ones, for
            # instance) and cross-field validator errors (empty `loc`) are not this option's. The project id
            # reference is skipped: it only becomes the project id at run time.
            is_project_id_reference = value == WORKFLOW_PROJECT_ID_OPTION
            validation_error: Optional[ValidationError] = None
            option_errors: list[str] = []
            if not is_project_id_reference:
                try:
                    schema_cls.model_validate({key: value})
                except ValidationError as error:
                    option_errors = [
                        f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}"
                        for e in error.errors()
                        if e["loc"][:1] == (key,)
                    ]
                    if option_errors:
                        validation_error = error
            # Options go through the tool's input validation before it runs, so a string given for a sequence field
            # is rejected either way. This check (a str/bytes where the field expects a list/tuple/set) only gives
            # that one footgun a clearer, more helpful message. It applies only where the schema check fails (or is
            # skipped), so a string the schema parses, such as "[1, 2]", is not refused.
            if (validation_error is not None or is_project_id_reference) and (
                isinstance(value, (str, bytes)) and _field_expects_sequence(annotation)
            ):
                raise ValueError(
                    f"Tool option '{key}' for tool '{tool_name}' expects a list, but got a "
                    f"string: {value!r}. A string would be iterated character by character; "
                    "wrap it in a list."
                ) from validation_error
            if validation_error is not None:
                raise ValueError(
                    f"Tool option '{key}' for tool '{tool_name}' expects {annotation}, "
                    f"but got {value!r}: {'; '.join(option_errors)}"
                ) from validation_error

    @staticmethod
    def _validate_tool_option_values(tool_name: str, options: dict[str, Any]) -> None:
        """Validate that tool option values are not arbitrarily nested.

        Values can be primitives or flat lists/dicts (1 level deep), but not
        nested structures like {"a": {"b": {"c": ...}}}.

        Args:
            tool_name: The name of the tool (for error messages).
            options: The option overrides to validate.

        Raises:
            ValueError: If an option value contains nested structures.
        """
        for key, value in options.items():
            if (
                isinstance(value, str)
                and _CONTEXT_REFERENCE.fullmatch(value)
                and value != WORKFLOW_PROJECT_ID_OPTION
            ):
                raise ValueError(
                    f"Tool option '{key}' for tool '{tool_name}' has unknown value "
                    f"'{value}'. The only supported context value is "
                    f"'{WORKFLOW_PROJECT_ID_OPTION}'."
                )
            if isinstance(value, dict):
                if any(isinstance(v, (dict, list)) for v in value.values()):
                    raise ValueError(
                        f"Tool option '{key}' for tool '{tool_name}' contains "
                        "nested structures. Only flat key-value mappings are supported."
                    )
            elif isinstance(value, list):
                if any(isinstance(v, (dict, list)) for v in value):
                    raise ValueError(
                        f"Tool option '{key}' for tool '{tool_name}' contains "
                        "nested structures. Only flat lists are supported."
                    )

    def validate_tool_call(self, call: ToolCall) -> ToolCall:
        tool_name = call.get("name")

        if tool_name not in self._all_tools:
            raise MalformedToolCallError(
                f"Tool: '{call['name']}' not found. Please provide a valid tool name",
                tool_call=call,
            )

        try:
            tool = self._all_tools[tool_name]

            if isinstance(tool, BaseTool):
                tool_input_schema_cls = cast(Type[BaseModel], tool.get_input_schema())
            else:
                tool_input_schema_cls = tool

            tool_input_schema_cls.model_validate(call["args"])

            return call
        except ValidationError:
            raise MalformedToolCallError(
                (
                    f"Invalid arguments {call['args']} were passed to the tool: '{tool_name}'."
                    f"Please adhere to the tool schema {tool_input_schema_cls.model_json_schema()}.'"
                ),
                tool_call=call,
            )
