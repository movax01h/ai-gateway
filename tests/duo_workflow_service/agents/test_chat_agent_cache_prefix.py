# This test spans the chat prompt definitions and the prompt adapter, so it matches neither file name.
# pylint: disable=file-naming-for-tests
"""Chat's shared prompt cache prefix must be the same in every session.

The chat prompt definitions place a cache breakpoint on a fixed message index. The order of the messages is built in
code, in ``ChatAgentPromptTemplate``, so nothing else ties the index to it. These tests render the real definitions
for two sessions and fail when a message that differs per session lands at or before a breakpoint.
"""

import contextvars
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from langchain_core.messages import HumanMessage, SystemMessage

from ai_gateway.model_selection.models import ModelClassProvider
from ai_gateway.prompts.config.base import PromptConfig
from duo_workflow_service.agents.prompt_adapter import ChatAgentPromptTemplate
from duo_workflow_service.entities.state import ChatWorkflowState, WorkflowStatusEnum
from duo_workflow_service.gitlab.gitlab_api import Namespace, Project
from duo_workflow_service.gitlab.gitlab_instance_info_service import GitLabInstanceInfo
from duo_workflow_service.gitlab.gitlab_service_context import GitLabServiceContext
from lib.context import gitlab_version
from lib.feature_flags import current_feature_flag_context
from lib.feature_flags.context import FeatureFlag
from lib.prompts.utilities import render_security_block
from lib.session_owner import set_session_owner_username

_CHAT_AGENT_DIR = (
    Path(__file__).parents[3] / "ai_gateway" / "prompts" / "definitions" / "chat/agent"
)
_AGENT_NAME = "test_agent"


def _fixed_message_breakpoints() -> list[tuple[str, int]]:
    breakpoints = []
    for path in sorted(_CHAT_AGENT_DIR.glob("*/*.yml")):
        points = (yaml.safe_load(path.read_text()).get("params") or {}).get(
            "cache_control_injection_points"
        ) or []
        for point in points:
            index = point.get("index", 0)
            if point.get("location") == "message" and index >= 0:
                breakpoints.append((str(path.relative_to(_CHAT_AGENT_DIR)), index))
    return breakpoints


def _namespace(namespace_id: int, name: str) -> Namespace:
    return Namespace(
        id=namespace_id,
        name=name,
        description=f"{name} description",
        web_url=f"https://gitlab.com/{name}",
    )


def _state(
    project: Project,
    namespace: Namespace,
    denied_tools: list[str],
) -> ChatWorkflowState:
    return ChatWorkflowState(
        plan={"steps": []},
        status=WorkflowStatusEnum.EXECUTION,
        conversation_history={_AGENT_NAME: [HumanMessage(content="Hello")]},
        ui_chat_log=[],
        last_human_input=None,
        goal="Test goal",
        project=project,
        namespace=namespace,
        approval=None,
        preapproved_tools=None,
        denied_tools=denied_tools,
    )


def _render_session(
    definition: str,
    state: ChatWorkflowState,
    owner: str,
    tool_call_limits: bool,
) -> list[Any]:
    config = PromptConfig(**yaml.safe_load((_CHAT_AGENT_DIR / definition).read_text()))
    template = ChatAgentPromptTemplate(ModelClassProvider.ANTHROPIC, config)

    def run():
        set_session_owner_username(owner)
        current_feature_flag_context.set(
            {FeatureFlag.DUO_CHAT_TOOL_CALL_LIMITS.value} if tool_call_limits else set()
        )
        gitlab_version.set("19.6.0")
        with (
            patch(
                "duo_workflow_service.agents.prompt_adapter.get_model_metadata",
                return_value=None,
            ),
            patch.object(
                GitLabServiceContext,
                "get_current_instance_info",
                return_value=GitLabInstanceInfo(
                    instance_type="GitLab.com",
                    instance_url="https://gitlab.com",
                    instance_version="19.6.0",
                ),
            ),
        ):
            return template.invoke(state, agent_name=_AGENT_NAME).to_messages()

    return contextvars.copy_context().run(run)


def test_there_are_fixed_index_breakpoints_to_check():
    # Guards the parametrization below against silently collecting nothing.
    assert _fixed_message_breakpoints()


@pytest.mark.parametrize(("definition", "index"), _fixed_message_breakpoints())
def test_chat_cache_breakpoints_only_cover_messages_shared_by_every_session(
    definition: str,
    index: int,
    project: Project,
):
    session_a = _render_session(
        definition,
        _state(project, _namespace(456, "test-org"), denied_tools=["create_issue"]),
        owner="alice",
        tool_call_limits=True,
    )
    session_b = _render_session(
        definition,
        _state(
            {**project, "id": 999, "name": "other-project"},
            _namespace(888, "other-org"),
            denied_tools=["create_merge_request", "run_command"],
        ),
        owner="bob",
        tool_call_limits=False,
    )

    prefix_a = [(type(m), m.content) for m in session_a[: index + 1]]
    prefix_b = [(type(m), m.content) for m in session_b[: index + 1]]

    assert len(prefix_a) == index + 1, "the breakpoint points past the rendered prompt"
    assert prefix_a == prefix_b, (
        f"{definition} caches up to message {index}, but the messages up to it differ between sessions, "
        "so chat loses the cross-session cache hit. Move the per-session message behind the breakpoint, "
        "or move the breakpoint."
    )
    # The prompts differ per session behind the breakpoint, so the check above is not vacuous.
    assert session_a != session_b
    assert all(isinstance(m, SystemMessage) for m in session_a[: index + 1])


@pytest.mark.parametrize(
    ("definition", "index"),
    [
        (definition, index)
        for definition, index in _fixed_message_breakpoints()
        if index > 0
    ],
)
def test_chat_cache_breakpoints_cover_the_static_security_policy(
    definition: str,
    index: int,
    project: Project,
):
    messages = _render_session(
        definition,
        _state(project, _namespace(456, "test-org"), denied_tools=["create_issue"]),
        owner="alice",
        tool_call_limits=False,
    )

    assert messages[index].content == render_security_block()
