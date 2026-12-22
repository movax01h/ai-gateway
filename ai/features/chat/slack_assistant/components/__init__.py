"""Feature-owned tools for the slack_assistant flow."""

from langchain.tools import BaseTool

from .current_channel import SlackCurrentChannelHistory, SlackCurrentChannelReplies

__all__ = ["FEATURE_TOOLS", "SlackCurrentChannelHistory", "SlackCurrentChannelReplies"]

# Tools this feature owns, grouped by the agent privilege that gates them.
# The tools registry merges these into its privilege map at discovery time.
FEATURE_TOOLS: dict[str, list[type[BaseTool]]] = {
    "read_only_gitlab": [SlackCurrentChannelHistory, SlackCurrentChannelReplies],
}
