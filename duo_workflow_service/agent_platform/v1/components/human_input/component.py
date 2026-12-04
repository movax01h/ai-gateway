from typing import Annotated, Any, ClassVar, Literal, Self, override

from langgraph.graph import StateGraph
from pydantic import Field, model_validator

from duo_workflow_service.agent_platform.constants import NODE_ROLE_SEPARATOR
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.v1.components.human_input.nodes import (
    FetchNode,
    RequestNode,
)
from duo_workflow_service.agent_platform.v1.components.human_input.ui_log import (
    UILogEventsHumanInput,
    agent_log_writer_class,
    user_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.components.registry import (
    register_component_factory,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    IOKeyTemplate,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory

__all__ = [
    "ChatHumanInputComponent",
    "HumanInputComponent",
]


class HumanInputComponent(BaseComponent):
    """Base component for requesting and fetching user input during workflow execution.

    This component enables human-in-the-loop interactions by:
    - Requesting user input with a prompt message
    - Interrupting workflow execution to wait for user response
    - Processing user responses (text input, approval/rejection decisions)
    - Routing responses to specified target components

    The component consists of two nodes:
    - RequestNode: Transitions workflow to INPUT_REQUIRED status and displays a prompt
    - FetchNode: Waits for user input via interrupt() and processes the response

    Supports different event types:
    - RESPONSE: Regular text input from user
    - APPROVE/REJECT: User approval decisions that are stored in context

    UI Log Events (both enabled by default):
    - on_user_input_prompt: Agent's prompt/question to user, includes information about request type in message_sub_type
    - on_user_response: User's response/input

    ``interaction_type`` is a UI rendering hint only: it is carried to the
    client as ``message_sub_type`` so it can pick a reply control (or none),
    but it does not change how this component waits for or processes a
    resume - an ``"external"`` pause is still unblocked by the same
    RESPONSE/MODIFY events as ``"input"``, typically answered through a
    different UI (e.g. a linked resource) than the flow session page.

    Implicit default inputs:
    - cancelled_turn: Reads the cancelled-turn context envelope written by the
    engine during stop-recovery (``context:inputs.cancelled_turn``). Optional —
    the value is absent unless a stop-recovery rollback discarded a turn. Flow
    authors can override it by declaring an input whose template variable name
    is ``cancelled_turn`` (the latest declaration wins).
    """

    # Implicit default input for the engine-level ``cancelled_turn`` context
    # envelope (see ``CANCELLED_TURN_CATEGORY`` in
    # ``duo_workflow_service.agent_platform.v1.flows.inputs``; the subkey is
    # spelled literally here to avoid a components -> flows circular import).
    _cancelled_turn_default_input: ClassVar[IOKey] = IOKey(
        target="context",
        subkeys=["inputs", "cancelled_turn"],
        optional=True,
    )

    _sends_response_to_component: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="conversation_history",
        subkeys=[IOKeyTemplate.SENDS_RESPONSE_TO_COMPONENT_NAME_TEMPLATE],
    )

    _user_approval: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "approval"],
    )

    _status: ClassVar[IOKeyTemplate] = IOKeyTemplate(target="status")

    # Declares the consume-once cleanup write of the cancelled-turn context
    # (FetchNode clears the location after injecting it into the user message).
    _cancelled_turn_cleanup: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=["inputs", "cancelled_turn"],
    )

    _outputs: ClassVar[tuple[IOKeyTemplate, ...]] = (
        _sends_response_to_component,
        _user_approval,
        _status,
        _cancelled_turn_cleanup,
    )

    required_ui_log_events: ClassVar[set[UILogEventsHumanInput]] = {
        UILogEventsHumanInput.ON_USER_INPUT_PROMPT,
        UILogEventsHumanInput.ON_USER_RESPONSE,
    }

    supported_environments: ClassVar[tuple[str, ...]] = (
        "ambient",
        "chat",
        "chat-partial",
    )

    interaction_type: Literal["approval", "input", "external"] = "approval"

    sends_response_to: str
    message_template: str

    ui_log_events: list[UILogEventsHumanInput] = Field(
        default=[
            UILogEventsHumanInput.ON_USER_INPUT_PROMPT,
            UILogEventsHumanInput.ON_USER_RESPONSE,
        ]
    )

    _allowed_input_targets = tuple(FlowState.__annotations__.keys())

    @model_validator(mode="after")
    def validate_required_ui_log_events(self) -> Self:
        """Validate that required UI log events are present.

        Both ON_USER_INPUT_PROMPT and ON_USER_RESPONSE are required:
        - ON_USER_INPUT_PROMPT: Needed to transport interaction type (approval / input / external) to UI
        - ON_USER_RESPONSE: Needed to display user's messages in the UI

        Raises:
            ValueError: If any required events are missing from ui_log_events.
        """

        missing = self.required_ui_log_events - set(self.ui_log_events)
        if missing:
            raise ValueError(
                f"ui_log_events must include: {', '.join(e.value for e in missing)}"
            )
        return self

    @override
    def max_iterations(self) -> int:
        """Run the request and fetch nodes once.

        A resumed run starts with a new step count.
        """
        return 1

    @override
    def __entry_hook__(self) -> Annotated[str, "Components entry node name"]:
        return f"{self.name}{NODE_ROLE_SEPARATOR}request"

    @property
    @override
    def outputs(self) -> tuple[IOKey, ...]:
        replacements = {
            IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name,
            IOKeyTemplate.SENDS_RESPONSE_TO_COMPONENT_NAME_TEMPLATE: self.sends_response_to,
        }
        return tuple(output.to_iokey(replacements) for output in self._outputs)

    @property
    def _approval_output(self) -> IOKey:
        return self._user_approval.to_iokey(
            {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        )

    @property
    def _status_output(self) -> IOKey:
        return self._status.to_iokey({})

    @property
    def _question_id_key(self) -> IOKey:
        """Where the component keeps the ID of the question it last asked, which both of its nodes read."""
        return IOKey(
            target="context", subkeys=[self.name, "question_id"], optional=True
        )

    @property
    def _conversation_history_input(self) -> IOKey:
        return self._sends_response_to_component.to_iokey(
            {
                IOKeyTemplate.SENDS_RESPONSE_TO_COMPONENT_NAME_TEMPLATE: self.sends_response_to
            }
        )

    @property
    def _cancelled_turn_input(self) -> IOKey | RuntimeIOKey:
        """Resolve the effective ``cancelled_turn`` input.

        Flow-author inputs override the implicit default when their template
        variable name matches ``cancelled_turn``; the latest declaration wins.
        Falls back to the default (``context:inputs.cancelled_turn``) when no
        override is present.
        """
        default = self._cancelled_turn_default_input
        overrides = [
            inp
            for inp in self.inputs
            if inp.template_variable_name == default.template_variable_name
        ]
        return overrides[-1] if overrides else default

    @override
    def attach(self, graph: StateGraph, router: RouterProtocol) -> None:
        ui_history = UIHistory(
            events=self.ui_log_events,
            writer_class=agent_log_writer_class(component_name=self.name),
        )

        # Create UI history for user responses using UserLogWriter
        user_response_ui_history = UIHistory(
            events=self.ui_log_events,
            writer_class=user_log_writer_class(component_name=self.name),
        )

        # Create request node
        request_node = RequestNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}request",
            component_name=self.name,
            message_template=self.message_template,
            inputs=self.inputs,
            request_type=self.interaction_type,
            ui_history=ui_history,
            status_key=self._status_output,
            question_id_key=self._question_id_key,
        )

        # Create fetch node with approval output
        fetch_node = FetchNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}fetch",
            component_name=self.name,
            output=self._approval_output,
            conversation_history_key=self._conversation_history_input,
            ui_history=user_response_ui_history,
            status_key=self._status_output,
            question_id_key=self._question_id_key,
            cancelled_turn_key=self._cancelled_turn_input,
        )

        # Add nodes to graph
        graph.add_node(request_node.name, request_node.run)
        graph.add_node(fetch_node.name, fetch_node.run)

        # Add edges
        graph.add_edge(request_node.name, fetch_node.name)
        graph.add_conditional_edges(fetch_node.name, router.route)


class ChatHumanInputComponent(HumanInputComponent):
    """HumanInputComponent variant for ``chat`` environment.

    Only enforces that ``on_user_response`` is present in ``ui_log_events``.
    Opting out of ``on_user_input_prompt`` is allowed because chat flows send
    that event via ``RequestNode`` at a different point, so including it here
    would produce duplicate messages in the Agentic Chat UI.
    """

    required_ui_log_events: ClassVar[set[UILogEventsHumanInput]] = {
        UILogEventsHumanInput.ON_USER_RESPONSE,
    }


@register_component_factory("HumanInputComponent")
def human_input_component_factory(**kwargs: Any) -> HumanInputComponent:
    """Dispatch to HumanInputComponent or ChatHumanInputComponent.

    Args:
        **kwargs: Component constructor arguments from the flow YAML, plus
            ``environment`` injected by the flow builder.

    Returns:
        An :class:`HumanInputComponent` or :class:`ChatHumanInputComponent`
        instance depending on the flow environment.
    """
    environment: str | None = kwargs.get("environment")

    if environment == "chat":
        return ChatHumanInputComponent(**kwargs)

    return HumanInputComponent(**kwargs)
