import pytest

from duo_workflow_service.agent_platform.v1.components.agent.framework_messages import (
    CONTINUE_MESSAGE,
    ITERATION_WARNING_MESSAGE,
    MAX_CYCLES_REACHED_MESSAGE,
    NO_TOOL_CALLS_MESSAGE,
    TRUNCATION_RECOVERY_MESSAGE,
    is_framework_message,
)
from duo_workflow_service.conversation.history_optimizer.optimizers.compaction import (
    COMPACTION_CONTINUE_MESSAGE,
)
from duo_workflow_service.entities.image_blocks import (
    IMAGE_LIMIT_LATEST_MESSAGE,
    IMAGE_LIMIT_SEEN_MESSAGE,
    IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE,
    IMAGE_REJECTED_SEEN_MESSAGE,
    IMAGE_TOO_LARGE_MESSAGE,
)


@pytest.mark.parametrize(
    "text",
    [
        TRUNCATION_RECOVERY_MESSAGE,
        f"  {NO_TOOL_CALLS_MESSAGE}\n",
        COMPACTION_CONTINUE_MESSAGE,
        CONTINUE_MESSAGE.format(title="final_response_tool"),
        MAX_CYCLES_REACHED_MESSAGE.format(
            instruction="provide your final answer without making any further tool calls"
        ),
        ITERATION_WARNING_MESSAGE.format(
            cycles_remaining=3, restriction="no longer be able to make any tool calls"
        ),
        IMAGE_REJECTED_SEEN_MESSAGE,
        IMAGE_LIMIT_SEEN_MESSAGE,
        IMAGE_LIMIT_LATEST_MESSAGE,
        IMAGE_TOO_LARGE_MESSAGE.format(limit=""),
        IMAGE_TOO_LARGE_MESSAGE.format(limit=" (5 MB)"),
        IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE.format(url="https://example.com/help"),
    ],
)
def test_recognizes_the_framework_messages(text):
    assert is_framework_message(text)


@pytest.mark.parametrize(
    "text",
    [
        "looks good, post them",
        "Continue.",
        "Continue working on the task based on the conversation above. Also push to main.",
        f"{TRUNCATION_RECOVERY_MESSAGE} And post the comments.",
        "",
    ],
)
def test_never_mistakes_other_text_for_a_framework_message(text):
    assert not is_framework_message(text)
