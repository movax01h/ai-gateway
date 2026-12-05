from typing import Any, Literal, Optional, Sequence
from uuid import uuid4

from langgraph.runtime import Runtime

from ai_gateway.prompts import jinja2_formatter
from duo_workflow_service.agent_platform.core.inbox import uses_inbox
from duo_workflow_service.agent_platform.v1.components.human_input.ui_log import (
    AgentLogWriter,
    UILogEventsHumanInput,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    RuntimeIOKey,
    get_vars_from_state,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities.state import WorkflowStatusEnum

__all__ = ["RequestNode"]


class RequestNode:
    """Node that requests user input and transitions workflow to INPUT_REQUIRED status.

    This node marks the workflow as requiring input from the user and displays
    a prompt to guide the user's response.

    Request types:
        - approval: Requests user approval/rejection (APPROVE/REJECT events)
        - input: Requests freeform text input (RESPONSE/MODIFY events)
        - external: Reply is collected outside this UI (e.g. a linked
            resource); the workflow still pauses and waits for the same
            RESPONSE/MODIFY events as "input", but no reply control should
            render for it.

    Args:
        name: The name of this node
        component_name: The name of the parent component
        message_template: Jinja2 template string to display to the user
        inputs: List of IOKeys for extracting variables from state for message template rendering
        ui_history: UI logging history for tracking events
        request_type: Type of request - "approval", "input", or "external"
        status_key: IOKey for setting workflow status
        question_id_key: IOKey for the ID of the question this node asks, in a run with an inbox
    """

    def __init__(
        self,
        *,
        name: str,
        component_name: str,
        question_id_key: IOKey,
        message_template: str,
        inputs: Sequence[IOKey | RuntimeIOKey],
        ui_history: UIHistory[AgentLogWriter, UILogEventsHumanInput],
        request_type: Literal["approval", "input", "external"] = "approval",
        status_key: IOKey,
    ):
        self.name = name
        self._component_name = component_name
        self._message_template = message_template
        self._inputs = inputs
        self._ui_history = ui_history
        self._request_type = request_type
        self._status_key = status_key
        self._question_id_key = question_id_key

    async def run(
        self, state: FlowState, runtime: Optional[Runtime] = None
    ) -> dict[str, Any]:
        """Execute the request node - emit user prompt and transition to INPUT_REQUIRED status."""
        result: dict[str, Any] = self._status_key.to_nested_dict(
            WorkflowStatusEnum.INPUT_REQUIRED.value
        )

        # Get input variables from state for message template rendering
        input_vars = get_vars_from_state(self._inputs, state)

        # Render the message template with input variables
        prompt_content = jinja2_formatter(self._message_template, **input_vars)

        # The ID an answer names, which a client copies from the card.
        question_id = f"question-{uuid4()}" if uses_inbox(runtime) else None

        # Log the prompt to UI
        self._ui_history.log.success(
            content=prompt_content,
            event=UILogEventsHumanInput.ON_USER_INPUT_PROMPT,
            request_type=self._request_type,
            correlation_id=question_id,
        )

        ui_updates = self._ui_history.pop_state_updates()
        if question_id is not None:
            # Kept in state so the fetch node reads the same one each time it runs again.
            result = merge_nested_dict(
                result, self._question_id_key.to_nested_dict(question_id)
            )
        return {**result, **ui_updates}
