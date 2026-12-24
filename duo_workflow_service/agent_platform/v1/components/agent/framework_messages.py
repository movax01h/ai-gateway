"""The ``HumanMessage``s the framework adds to an agent's history, which the user never wrote.

The agent nodes build their nudges from these templates, and the auto mode classifier uses ``is_framework_message``
so that a nudge never reads as the user's reply to the agent. A new nudge in an agent's history belongs here.

A message the framework writes in the user's turn without a fixed text, such as a rejection or a supervisor's
delegation, carries ``FRAMEWORK_WRITTEN_KWARG`` instead.
"""

import re
from functools import cache

from duo_workflow_service.conversation.history_optimizer.optimizers.compaction import (
    COMPACTION_CONTINUE_MESSAGE,
)
from duo_workflow_service.entities.image_blocks import (
    IMAGE_LIMIT_LATEST_MESSAGE,
    IMAGE_LIMIT_SEEN_MESSAGE,
    IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE,
    IMAGE_REJECTED_LATEST_MESSAGE,
    IMAGE_REJECTED_SEEN_CUSTOM_MESSAGE,
    IMAGE_REJECTED_SEEN_MESSAGE,
    IMAGE_TOO_LARGE_MESSAGE,
)

__all__ = [
    "CONTINUE_MESSAGE",
    "FRAMEWORK_WRITTEN_KWARG",
    "ITERATION_WARNING_MESSAGE",
    "MAX_CYCLES_REACHED_MESSAGE",
    "NO_TOOL_CALLS_MESSAGE",
    "TRUNCATION_RECOVERY_MESSAGE",
    "is_framework_message",
]

# Set in ``additional_kwargs`` of a ``HumanMessage`` the framework writes in the user's turn, such as a rejection or a
# supervisor's delegation. Unlike a nudge, it ends what the user last replied to: the classifier shows no agent message
# after it.
FRAMEWORK_WRITTEN_KWARG = "framework_written"

TRUNCATION_RECOVERY_MESSAGE = (
    "Your response was too long and got cut off. "
    "Be more concise and use smaller, incremental steps."
)

MAX_CYCLES_REACHED_MESSAGE = (
    "You have reached the maximum number of iterations for this task. "
    "You must now {instruction}."
)

ITERATION_WARNING_MESSAGE = (
    "You are approaching the maximum number of iterations for this task "
    "({cycles_remaining} remaining). Once you reach that limit, you will "
    "{restriction}. Plan the rest of your work around the iterations you "
    "have left."
)

CONTINUE_MESSAGE = (
    "Continue. When you are done, call the `{title}` tool with your final answer."
)

NO_TOOL_CALLS_MESSAGE = (
    "No tool calls found. Please generate tool calls for the current task."
)

# Templates take any text for their fields, including none: the image size note's limit is often empty.
_TEMPLATES = (
    TRUNCATION_RECOVERY_MESSAGE,
    MAX_CYCLES_REACHED_MESSAGE,
    ITERATION_WARNING_MESSAGE,
    CONTINUE_MESSAGE,
    NO_TOOL_CALLS_MESSAGE,
    COMPACTION_CONTINUE_MESSAGE,
    IMAGE_REJECTED_SEEN_MESSAGE,
    IMAGE_REJECTED_LATEST_MESSAGE,
    IMAGE_REJECTED_SEEN_CUSTOM_MESSAGE,
    IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE,
    IMAGE_LIMIT_SEEN_MESSAGE,
    IMAGE_LIMIT_LATEST_MESSAGE,
    IMAGE_TOO_LARGE_MESSAGE,
)


@cache
def _patterns() -> tuple[re.Pattern[str], ...]:
    return tuple(
        re.compile(re.sub(r"\\\{\w+\\\}", ".*?", re.escape(template)), re.DOTALL)
        for template in _TEMPLATES
    )


def is_framework_message(text: str) -> bool:
    """Whether ``text`` is one of the framework's own messages, with any template fields filled in."""
    text = text.strip()
    return any(pattern.fullmatch(text) for pattern in _patterns())
