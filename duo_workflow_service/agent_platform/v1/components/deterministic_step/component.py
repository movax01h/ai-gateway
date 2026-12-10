from typing import Any, ClassVar, Literal, override

from dependency_injector.wiring import Provide, inject
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph
from pydantic import Field, model_validator

from ai_gateway.container import ContainerApplication
from duo_workflow_service.agent_platform.constants import NODE_ROLE_SEPARATOR
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.nodes import (
    DeterministicStepNode,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.ui_log import (
    UILogEventsDeterministicStep,
    deterministic_step_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.validation import (
    extract_configured_params,
    privilege_hint,
    select_validated_tool,
)
from duo_workflow_service.agent_platform.v1.components.registry import (
    register_component,
)
from duo_workflow_service.agent_platform.v1.state import IOKey, IOKeyTemplate
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.tools.toolset import Toolset

__all__ = ["DeterministicStepComponent"]

from lib.internal_events import InternalEventsClient


@register_component(decorators=[inject])
class DeterministicStepComponent(BaseComponent):
    _tool_responses_key: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "tool_responses"],
    )
    _tool_error_key: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "error"],
    )
    _execution_result_key: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "execution_result"],
    )
    _outputs: ClassVar[tuple[IOKeyTemplate, ...]] = (
        IOKeyTemplate(target="ui_chat_log"),
        _tool_responses_key,
        _tool_error_key,
        _execution_result_key,
    )

    internal_event_client: InternalEventsClient = Provide[
        ContainerApplication.internal_event.client
    ]

    tool_name: str
    toolset: Toolset

    _allowed_input_targets: ClassVar[tuple[str, ...]] = (
        "context",
        "conversation_history",
    )

    ui_log_events: list[UILogEventsDeterministicStep] = Field(default_factory=list)
    ui_role_as: Literal["tool"] = "tool"

    validated_tool: BaseTool = Field(init=False)

    @model_validator(mode="before")
    @classmethod
    def validate_tool_configuration(cls, data: Any) -> dict[str, Any]:
        if not isinstance(data, dict):
            return data

        tool_name = data.get("tool_name")
        toolset = data.get("toolset")

        raw_inputs = data.get("inputs", [])
        inputs = IOKey.parse_keys(raw_inputs)

        if not tool_name:
            raise ValueError("tool_name is required")

        if not toolset:
            raise ValueError(
                f"toolset is required: tool '{tool_name}' for component "
                f"'{data.get('name')}' is not enabled.{privilege_hint(tool_name)}"
            )

        if tool_name not in toolset:
            available_tools = list(toolset.keys())
            raise KeyError(
                f"Tool '{tool_name}' not found in toolset. "
                f"Available tools: {available_tools}.{privilege_hint(tool_name)}"
            )

        tool = toolset[tool_name]
        configured_params = extract_configured_params(inputs)
        validated_tool = select_validated_tool(tool, tool_name, configured_params)

        data["validated_tool"] = validated_tool
        return data

    @override
    def max_iterations(self) -> int:
        return 1

    @override
    def __entry_hook__(self) -> str:
        return f"{self.name}{NODE_ROLE_SEPARATOR}deterministic_step"

    @override
    def attach(self, graph: StateGraph, router: RouterProtocol) -> None:
        tracker = ToolEventTracker(
            flow_id=self.flow_id,
            flow_type=self.flow_type,
            internal_event_client=self.internal_event_client,
        )
        node = DeterministicStepNode(
            name=self.__entry_hook__(),
            tool_name=self.tool_name,
            inputs=self.inputs,
            ui_history=UIHistory(
                events=self.ui_log_events,
                writer_class=deterministic_step_ui_log_writer_class(
                    component_name=self.name,
                ),
            ),
            tool_responses_key=self._tool_responses_key.to_iokey(
                {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
            ),
            tool_error_key=self._tool_error_key.to_iokey(
                {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
            ),
            execution_result_key=self._execution_result_key.to_iokey(
                {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
            ),
            validated_tool=self.validated_tool,
            tracker=tracker,
            toolset=self.toolset,
        )

        graph.add_node(self.__entry_hook__(), node.run)
        graph.add_conditional_edges(self.__entry_hook__(), router.route)
