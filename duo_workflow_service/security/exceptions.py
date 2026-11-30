"""Security exceptions module."""

from typing import Optional


class SecurityException(Exception):
    """Custom exception raised when security validation fails."""

    def format_user_message(self, tool_name: str) -> str:
        """Format a user-friendly error message.

        Args:
            tool_name: Name of the tool that triggered the security exception.

        Returns:
            Formatted error message suitable for display to users.
        """
        return (
            f"Security scan detected potentially malicious content. "
            f"Tool '{tool_name}' response was blocked."
        )


class NativeWebResultBlocked(SecurityException):
    """A provider-run (native) web search or fetch result failed a security scan.

    Raised only by ``duo_workflow_service.entities.native_web_history.to_history``, before the
    completion reaches conversation history or any tool call in the same message runs.

    Args:
        tool_name: The native tool whose content triggered the scan (``web_search`` or ``web_fetch``).
        cause: The underlying scan failure.
        message_id: The blocked completion's id, which the text streamed for it carries in the UI.
    """

    def __init__(
        self, tool_name: str, cause: SecurityException, message_id: Optional[str]
    ) -> None:
        self.tool_name = tool_name
        self.message_id = message_id
        super().__init__(str(cause))
