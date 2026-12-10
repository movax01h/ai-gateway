# Re-export parse_component_tools from v1 to prevent code duplication.
# The experimental implementation has been promoted to v1.
from duo_workflow_service.agent_platform.v1.flows.tools_config import (
    parse_component_tools,
)

__all__ = ["parse_component_tools"]
