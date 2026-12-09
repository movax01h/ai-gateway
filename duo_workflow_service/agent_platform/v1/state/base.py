from enum import StrEnum
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Final,
    Literal,
    NotRequired,
    Optional,
    Self,
    Sequence,
    TypedDict,
    get_args,
    get_origin,
)

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from duo_workflow_service.agent_platform.core.inbox.message import Answer
from duo_workflow_service.agent_platform.utils.exceptions import (
    MissingAdditionalContextError,
)

# TODO: Remove dependency on legacy duo workflow packages
from duo_workflow_service.entities.state import (
    UiChatLog,
    WorkflowStatusEnum,
    _ui_chat_log_reducer,
)

__all__ = [
    "BaseIOKey",
    "FlowEvent",
    "FlowEventType",
    "FlowState",
    "FlowStateKeys",
    "IOKey",
    "IOKeyFactory",
    "IOKeyTemplate",
    "NoneIOKey",
    "RuntimeIOKey",
    "agent_context_limits_reducer",
    "conversation_history_replace_reducer",
    "create_nested_dict",
    "flow_event_of",
    "get_vars_from_state",
    "merge_nested_dict",
    "merge_nested_dict_reducer",
]


class FlowEventType(StrEnum):
    RESPONSE = "response"  # Agent sends response via NewCheckpoint protobuf message
    APPROVE = "approve"  # User approval via Approval.Approved protobuf message
    REJECT = "reject"  # User rejection via Approval.Rejected without message field
    MODIFY = "modify"  # User rejection via Approval.Rejected with message field


class FlowEvent(TypedDict):
    event_type: FlowEventType
    message: NotRequired[str]
    # On APPROVE, the resolved ApprovalSource string and any client-supplied policy
    # provenance, threaded to ToolApprovalFetchNode so the executed calls'
    # ToolInvokedEvent audit events carry the authorizing source. Absent on
    # non-APPROVE events.
    approval_source: NotRequired[str]
    policy_ref: NotRequired[dict[str, str]]


def flow_event_of(answer: Answer) -> FlowEvent:
    """The event a gate handles for an answer it claimed from the run's inbox."""
    if answer.decision is None:
        return FlowEvent(event_type=FlowEventType.RESPONSE, message=answer.text)
    if not answer.decision.approves:
        if answer.text:
            return FlowEvent(event_type=FlowEventType.MODIFY, message=answer.text)
        return FlowEvent(event_type=FlowEventType.REJECT)
    event = FlowEvent(event_type=FlowEventType.APPROVE)
    if answer.decision.approval_source is not None:
        event["approval_source"] = answer.decision.approval_source
    if answer.decision.policy_ref is not None:
        event["policy_ref"] = dict(answer.decision.policy_ref)
    return event


def merge_nested_dict(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(existing, dict):
        existing = {}
    if not isinstance(new, dict):
        return new

    result = existing.copy()

    for key, value in new.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # Recursively merge nested dictionaries
            result[key] = merge_nested_dict(result[key], value)
        else:
            # Overwrite or add new key-value pair
            result[key] = value

    return result


def create_nested_dict(keys: list[str], value: Any) -> dict[str, Any]:
    if not keys:
        return {}

    result: dict[str, Any] = {}
    current = result

    # Navigate through all keys except the last one
    for key in keys[:-1]:
        current[key] = {}
        current = current[key]

    # Set the value at the last key
    current[keys[-1]] = value

    return result


def merge_nested_dict_reducer(
    left: dict[str, Any], right: dict[str, Any]
) -> dict[str, Any]:
    """Reducer specifically for nested dictionary fields."""
    return merge_nested_dict(left or {}, right or {})


def conversation_history_replace_reducer(
    current: dict[str, list[BaseMessage]], new: Optional[dict[str, list[BaseMessage]]]
) -> dict[str, list[BaseMessage]]:
    """Replace-based conversation history reducer.

    Unlike append-based reducers, this replaces the entire conversation history
    for a given agent/component. Consumers must provide the full history
    (existing + new messages) on each update.

    Processing: Only applies cheap preprocessing (deduplication). Token-based
    trimming is deferred to agent run stage via the history-optimizer pipeline.
    """
    reduced = {**current}

    if new is None:
        return reduced

    for agent_name, new_messages in new.items():
        if new_messages is None:
            continue

        reduced[agent_name] = new_messages

    return reduced


def agent_context_limits_reducer(
    current: dict[str, int], new: Optional[dict[str, int]]
) -> dict[str, int]:
    """Per-agent merge reducer for ``agent_context_limits``; later updates win."""
    if not new:
        return {**(current or {})}

    return {**(current or {}), **new}


class FlowStateKeys:
    STATUS: Literal["status"] = "status"
    CONVERSATION_HISTORY: Literal["conversation_history"] = "conversation_history"
    UI_CHAT_LOG: Final[str] = "ui_chat_log"
    CONTEXT: Final[str] = "context"
    AGENT_CONTEXT_LIMITS: Final[str] = "agent_context_limits"
    AI_CATALOG: Literal["ai_catalog"] = "ai_catalog"


class AiCatalogState(TypedDict, total=False):
    """The AI Catalog items a session keeps, so its later turns bind the same ones."""

    workspace_agents: list[dict[str, Any]]


class FlowState(TypedDict):
    status: WorkflowStatusEnum
    conversation_history: Annotated[
        dict[str, list[BaseMessage]], conversation_history_replace_reducer
    ]
    ui_chat_log: Annotated[list[UiChatLog], _ui_chat_log_reducer]
    context: Annotated[dict[str, Any], merge_nested_dict_reducer]
    agent_context_limits: Annotated[dict[str, int], agent_context_limits_reducer]
    ai_catalog: NotRequired[AiCatalogState]


# Kept by the flow itself: a component cannot read or write these through an IOKey.
_INTERNAL_STATE_KEYS: Final[frozenset[str]] = frozenset({FlowStateKeys.AI_CATALOG})


class BaseIOKey(BaseModel):
    """Shared base for all IOKey variants.

    Holds the fields and class-level configuration that are common to both
    ``IOKey`` (build-time, fully resolved) and ``RuntimeIOKey`` (resolved at
    graph-execution time).  Concrete subclasses add the fields and validators
    that are specific to their resolution tier.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    subkeys: Optional[list[str]] = None
    alias: Optional[str] = None
    literal: Optional[bool] = False
    optional: Optional[bool] = False

    _target_separator: ClassVar[str] = ":"
    _key_separator: ClassVar[str] = "."

    class _AliasedIOKeyConfig(BaseModel):
        from_: str = Field(alias="from")
        as_: Optional[str] = Field(default=None, alias="as")
        literal_: Optional[bool] = Field(default=False, alias="literal")
        optional_: Optional[bool] = Field(default=False, alias="optional")

    @property
    def template_variable_name(self) -> str:
        """Return the Jinja2 template variable name this input will be exposed as.

        Subclasses must override this property to provide their own resolution
        logic.  ``BaseIOKey`` itself carries no ``target`` field and therefore
        cannot provide a meaningful default implementation.

        Returns:
            The variable name a Jinja2 template would see for this input.

        Raises:
            NotImplementedError: Always — concrete subclasses must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override template_variable_name."
        )

    def value_from_state(self, state: "FlowState") -> Any:
        """Read this key's value from the given flow state.

        Subclasses must override this method to provide their own resolution
        logic.

        Args:
            state: Current flow state.

        Returns:
            The value stored at this key's location in state.

        Raises:
            NotImplementedError: Always — concrete subclasses must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override value_from_state."
        )


class IOKey(BaseIOKey):
    """A fully-resolved IOKey with a build-time ``target`` field."""

    target: str

    @model_validator(mode="after")
    def parse_valid_target(self) -> Self:
        if self.literal:
            if not self.alias or self.alias.strip() == "":
                raise ValueError("Field 'as' is required when using 'literal: true'")
        else:
            allowed_targets = [
                key
                for key in FlowState.__annotations__
                if key not in _INTERNAL_STATE_KEYS
            ]
            if self.target not in allowed_targets:
                raise ValueError(
                    f"Invalid target: {self.target} allowed targets are {allowed_targets}"
                )

            targets_with_subkeys: set[str] = set()

            for attribute, annotation in FlowState.__annotations__.items():
                annotation_type = get_origin(annotation)

                if annotation_type is None:
                    continue

                if annotation_type is dict:
                    targets_with_subkeys.add(attribute)
                elif (
                    annotation_type is Annotated
                    and get_origin(get_args(annotation)[0]) is dict
                ):
                    targets_with_subkeys.add(attribute)

            if self.target not in targets_with_subkeys and self.subkeys:
                raise ValueError(f"{self.target} does not support subkeys")

        return self

    @classmethod
    def parse_keys(cls, keys: list[str | dict]) -> list[Self]:
        return [cls.parse_key(key) for key in keys]

    @classmethod
    def parse_key(cls, key: str | dict) -> Self:
        alias: Optional[str] = None
        literal: Optional[bool] = False
        optional: Optional[bool] = False

        if isinstance(key, dict):
            key_config = cls._AliasedIOKeyConfig(**key)
            key = key_config.from_
            alias = key_config.as_
            literal = key_config.literal_
            optional = key_config.optional_

        subkeys = None
        if literal:
            target = key
        else:
            target, _, remaining = key.partition(cls._target_separator)

            if remaining:
                subkeys = remaining.split(cls._key_separator)

        return cls(
            target=target,
            subkeys=subkeys,
            alias=alias,
            literal=literal,
            optional=optional,
        )

    @property
    def template_variable_name(self) -> str:
        """Return the Jinja2 template variable name this input will be exposed as.

        This is the single source of truth for key selection: ``alias`` wins if
        set (covers both literal and aliased inputs), then the last subkey, then
        the bare target.  ``template_variable_from_state`` delegates to this
        property so the rule is never duplicated.

        Returns:
            The variable name a Jinja2 template would see for this input.
        """
        if self.literal or self.alias:
            return self.alias  # type: ignore[return-value]
        if self.subkeys:
            return self.subkeys[-1]
        return self.target

    def __contains__(self, other: object) -> bool:
        """Return ``True`` if ``other`` addresses a path nested inside this key.

        ``other in key`` means ``other`` has the same target and its subkey
        path starts with ``key``'s subkey path, so every leaf under ``key``
        is considered to be contained by it.  A bare key (no subkeys) contains
        every key with the same target.
        """
        if not isinstance(other, IOKey):
            return False
        if other.target != self.target:
            return False
        prefix = self.subkeys or []
        path = other.subkeys or []
        return path[: len(prefix)] == prefix

    def template_variable_from_state(self, state: FlowState) -> dict[str, Any]:
        return {self.template_variable_name: self.value_from_state(state)}

    def value_from_state(self, state: FlowState) -> Any:
        # A literal key's value is its text; it has no state location to read.
        # This mirrors the treatment template_variable_from_state has always
        # applied and defines the previously-unspecified direct-read contract.
        if self.literal:
            return self.target

        # self.target presence in state is validated in parse_valid_target
        # thereby state[self.target] will always succeed
        current = state[self.target]  # type: ignore[literal-required]
        if self.subkeys:
            for depth, key in enumerate(self.subkeys):
                if self.optional:
                    if current is None:
                        return None
                    current = current.get(key)
                else:
                    # A missing key here usually means a required additional_context
                    # category was never supplied by the caller, not a code bug - say so
                    # instead of surfacing a bare `KeyError: 'foo'` deep in prompt building.
                    try:
                        current = current[key]
                    except KeyError as e:
                        message = (
                            f"Missing required input '{self.target}:"
                            f"{'.'.join(self.subkeys)}': '{key}' not found in state. "
                            "If this is populated from a flow's additional_context, confirm "
                            "the caller supplied that category, or mark this input "
                            "'optional: true' if it may legitimately be absent."
                        )
                        if self._is_additional_context_category(depth):
                            raise MissingAdditionalContextError(
                                message, category=key
                            ) from e
                        raise KeyError(message) from e
        return current

    def _is_additional_context_category(self, depth: int) -> bool:
        # Additional context lives under `context:inputs.<category>`, so the subkey
        # right after `inputs` is the category the caller supplies.
        return (
            self.target == FlowStateKeys.CONTEXT
            and depth == 1
            and self.subkeys is not None
            and self.subkeys[0] == "inputs"
        )

    def to_nested_dict(self, value: Any) -> dict[str, Any]:
        """Generate nested dictionary matching target and subkeys list, with value supplied as argument.

        Args:
            value: The value to be placed at the nested location

        Returns:
            A nested dictionary with the structure matching target and subkeys

        Raises:
            ValueError: When the key is literal — literal keys carry static
                text instead of a state location, so there is nothing to
                write to (the result would fabricate a top-level state
                channel named after the literal text).

        Examples:
            IOKey(target="context", subkeys=["project", "name"]).to_nested_dict("test")
            # Returns: {"context": {"project": {"name": "test"}}}

            IOKey(target="status").to_nested_dict("active")
            # Returns: {"status": "active"}
        """
        if self.literal:
            raise ValueError(
                "Literal IOKeys have no state location to write to; "
                "to_nested_dict is not supported for literal keys."
            )

        if self.subkeys:
            # Create nested structure: target -> subkeys -> value
            keys = [self.target] + self.subkeys
        else:
            # Simple structure: target -> value
            keys = [self.target]

        return create_nested_dict(keys, value)


class IOKeyTemplate(IOKey):
    COMPONENT_NAME_TEMPLATE: ClassVar[str] = "<name>"
    SENDS_RESPONSE_TO_COMPONENT_NAME_TEMPLATE: ClassVar[str] = (
        "<sends_response_to_component>"
    )
    SUPERVISOR_NAME_TEMPLATE: ClassVar[str] = "<supervisor_name>"
    SUBAGENT_NAME_TEMPLATE: ClassVar[str] = "<subagent_name>"
    SUBSESSION_ID_TEMPLATE: ClassVar[str] = "<subsession_id>"

    def to_iokey(self, replacements: dict[str, str]) -> IOKey:
        return IOKey(
            target=self.target,
            subkeys=self._resolved_subkeys(replacements),
            optional=self.optional,
        )

    def _resolved_subkeys(self, replacements: dict[str, str]) -> list[str] | None:
        if not self.subkeys:
            return None

        return [
            replacements.get(subkey, subkey)
            for subkey in self.subkeys  # pylint: disable=not-an-iterable
        ]


IOKeyFactory = Callable[[FlowState], IOKey]


class RuntimeIOKey(BaseIOKey):
    """An ``IOKey`` whose concrete identity is resolved at graph-execution time.

    ``IOKey`` and ``IOKeyTemplate`` are both resolved at graph-build time (the
    latter via ``to_iokey(replacements)``).  ``RuntimeIOKey`` adds a third tier
    for keys whose concrete path depends on runtime state — for example, a
    subsession-scoped output key whose subsession ID is only known once the
    graph is running.

    Unlike ``IOKey``, ``RuntimeIOKey`` does not carry a ``target`` field.  The
    concrete ``IOKey`` (including its ``target``) is produced at runtime by the
    ``factory`` callable.  The ``alias`` field (inherited from ``BaseIOKey``,
    required here via model validator) serves as the statically-declared Jinja2
    template variable name, enabling prompt-input validation without graph
    execution.

    Construction::

        RuntimeIOKey(
            alias="final_answer",
            factory=lambda state: some_key_template.to_iokey({...state...}),
        )

    Args:
        alias: Required. The static template variable name (e.g. ``"goal"``).
        factory: Callable ``(state) -> IOKey`` that resolves the concrete key
            at runtime.
    """

    factory: IOKeyFactory

    @model_validator(mode="after")
    def validate_alias(self) -> Self:
        """Ensure ``alias`` is provided.

        ``alias`` is the only build-time requirement for ``RuntimeIOKey`` — it
        is used by prompt-input validators to reference the template variable
        name without executing the graph.
        """
        if not self.alias or self.alias.strip() == "":
            raise ValueError("Field 'alias' is required for RuntimeIOKey")
        return self

    @property
    def template_variable_name(self) -> str:
        """Return the statically-declared template variable name.

        This allows prompt-input validators to check that every template variable has a corresponding input key without
        executing the graph.
        """
        return self.alias  # type: ignore[return-value]

    def to_iokey(self, state: FlowState) -> IOKey:
        """Resolve the concrete ``IOKey`` for the given runtime state.

        Args:
            state: Current flow state used to determine the concrete key.

        Returns:
            The resolved ``IOKey`` instance.
        """
        return self.factory(state)

    def to_nested_dict(self, value: Any, state: FlowState) -> dict[str, Any]:
        """Resolve the concrete ``IOKey`` at runtime and delegate ``to_nested_dict``.

        Requires ``state`` so that the concrete key (including its ``target``
        and ``subkeys``) can be resolved before building the nested dictionary.

        Args:
            value: The value to be placed at the nested location.
            state: Current flow state used to resolve the concrete ``IOKey``.

        Returns:
            A nested dictionary with the structure matching the resolved key's
            ``target`` and ``subkeys``.

        Examples:
            key = RuntimeIOKey(
                alias="status",
                factory=lambda _: IOKey(target="status"),
            )
            key.to_nested_dict("active", state)
            # Returns: {"status": "active"}
        """
        return self.to_iokey(state).to_nested_dict(value)

    def value_from_state(self, state: FlowState) -> Any:
        """Resolve the concrete IOKey at runtime and read its value from state."""
        return self.factory(state).value_from_state(state)

    def template_variable_from_state(self, state: FlowState) -> dict[str, Any]:
        """Resolve the concrete IOKey at runtime and return its template variable."""
        return self.factory(state).template_variable_from_state(state)


class NoneIOKey(BaseIOKey):
    """A sentinel ``IOKey`` that always resolves to ``None``.

    Used as a safe default value for optional ``IOKey`` parameters (e.g.
    ``session_id_key`` in ``ToolNode`` and ``FinalResponseNode``) instead of
    ``Optional[IOKey] = None``.  This avoids ``None``-checks at call sites and
    keeps the parameter type non-optional.

    Like ``RuntimeIOKey``, ``NoneIOKey`` does not carry a ``target`` field —
    it has no backing state location.  The ``alias`` field (inherited from
    ``BaseIOKey``, required here via model validator) is used as the static
    template variable name, enabling prompt-input validation without graph
    execution.

    ``value_from_state`` always returns ``None``, regardless of state contents.

    Construction::

        NoneIOKey(alias="session_id")
    """

    @model_validator(mode="after")
    def validate_alias(self) -> Self:
        """Ensure ``alias`` is provided.

        ``alias`` is the only build-time requirement for ``NoneIOKey`` — it
        is used by prompt-input validators to reference the template variable
        name without executing the graph.
        """
        if not self.alias or self.alias.strip() == "":
            raise ValueError("Field 'alias' is required for NoneIOKey")
        return self

    @property
    def template_variable_name(self) -> str:
        """Return the statically-declared template variable name."""
        return self.alias  # type: ignore[return-value]

    def value_from_state(self, state: FlowState) -> None:
        """Always return ``None``, regardless of state contents."""
        return None


def get_vars_from_state(
    inputs: Sequence[IOKey | RuntimeIOKey], state: FlowState
) -> dict[str, Any]:
    variables: dict[str, Any] = {}

    for inp in inputs:
        variables = merge_nested_dict(
            variables, inp.template_variable_from_state(state)
        )

    return variables
