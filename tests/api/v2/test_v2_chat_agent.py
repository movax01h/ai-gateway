# pylint: disable=file-naming-for-tests,line-too-long,too-many-lines
import json
from datetime import datetime
from typing import AsyncIterator, Type
from unittest.mock import Mock, PropertyMock, call, patch

import httpx
import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages.ai import UsageMetadata
from pydantic import AnyUrl
from starlette.testclient import TestClient

from ai_gateway.api.v2 import api_router
from ai_gateway.api.v2.chat.agent import _should_strip_reasoning, create_event_stream
from ai_gateway.api.v2.chat.typing import (
    AgentRequest,
    AgentRequestOptions,
    ReActAgentScratchpad,
)
from ai_gateway.chat.agents import (
    AdditionalContext,
    AgentBaseEvent,
    AgentStep,
    AgentToolAction,
    CurrentFile,
    Message,
    ReActAgentInputs,
)
from ai_gateway.chat.agents.typing import AgentFinalAnswer, TypeAgentEvent
from ai_gateway.chat.context.current_page import (
    MAX_TITLE_LENGTH,
    Context,
    MergeRequestContext,
)
from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    ModelMetadata,
    TypeModelMetadata,
)
from ai_gateway.model_selection.model_selection_config import (
    ChatAmazonQDefinition,
    ChatAnthropicDefinition,
    ChatLiteLLMDefinition,
)
from ai_gateway.models.base_chat import Role
from ai_gateway.prompts.typing import Model
from lib.context import token_usage
from lib.internal_events import InternalEventsClient


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


@pytest.fixture(name="auth_user")
def auth_user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(scopes=["duo_classic_chat", "amazon_q_integration"]),
    )


@pytest.fixture(name="mock_create_event_stream")
def mock_create_event_stream_fixture():
    async def _dummy_create_event_stream(*_args, **kwargs):
        react_inputs = ReActAgentInputs(
            messages=(
                kwargs.get("agent_request").messages
                if kwargs.get("agent_request")
                else []
            ),
            agent_scratchpad=kwargs.get("agent_scratchpad", []),
            unavailable_resources=(
                kwargs.get("agent_request").unavailable_resources
                if kwargs.get("agent_request")
                else []
            ),
            current_date=kwargs.get(
                "current_date", datetime.now().strftime("%A, %B %d, %Y")
            ),
        )

        async def _dummy_stream_events():
            if hasattr(mock_create_event_stream_mock, "stream_return_values"):
                for event in mock_create_event_stream_mock.stream_return_values:
                    yield event
            else:
                yield AgentFinalAnswer(text="mocked_answer")

        return react_inputs, _dummy_stream_events()

    with patch(
        "ai_gateway.api.v2.chat.agent.create_event_stream",
        side_effect=_dummy_create_event_stream,
    ) as mock:
        mock_create_event_stream_mock = mock

        yield mock


@pytest.fixture(name="mock_model")
def mock_model_fixture(model: Model):
    with patch("ai_gateway.prompts.Prompt._build_model", return_value=model) as mock:
        yield mock


@pytest.fixture(name="internal_events_enabled")
def internal_events_enabled_fixture():
    """Make InternalEventsClient.enabled true; the test config leaves internal events off."""
    with patch.object(
        InternalEventsClient,
        "enabled",
        new_callable=PropertyMock,
        return_value=True,
        create=True,
    ):
        yield


@pytest.fixture(name="mocked_tools")
def mocked_tools_fixture():
    with patch(
        "ai_gateway.chat.executor.GLAgentRemoteExecutor.tools",
        new_callable=PropertyMock,
        return_value=[],
    ) as mock:
        yield mock


@pytest.fixture(name="config_values")
def config_values_fixture():
    return {
        "custom_models": {"enabled": True},
    }


def chunk_to_model(chunk: str, klass: Type[AgentBaseEvent]) -> AgentBaseEvent:
    res = json.loads(chunk)
    data = res.pop("data")
    return klass.model_validate({**res, **data})


class TestShouldStripReasoning:
    @staticmethod
    def _model_metadata(strip_reasoning):
        model_metadata = Mock()
        model_metadata.llm_definition.strip_reasoning = strip_reasoning
        return model_metadata

    @pytest.mark.parametrize(
        ("strip_reasoning", "expected"),
        [
            (True, True),
            (False, False),
        ],
    )
    def test_strip_reasoning_flag(self, strip_reasoning, expected):
        assert (
            _should_strip_reasoning(self._model_metadata(strip_reasoning)) is expected
        )

    def test_no_model_metadata(self):
        assert _should_strip_reasoning(None) is False


@pytest.mark.usefixtures("custom_models_gateway")
class TestReActAgentStream:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("agent_request", "model_metadata", "model_response", "expected_events"),
        [
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="How can I write hello world in python?",
                        ),
                    ]
                ),
                None,
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="How can I write hello world in python?",
                        ),
                    ],
                ),
                ModelMetadata(
                    name="claude_haiku_4_5_20251001",
                    provider="anthropic",
                    endpoint=AnyUrl("http://localhost:4000"),
                    llm_definition=ChatAnthropicDefinition(
                        gitlab_identifier="claude",
                        name="claude",
                        max_context_tokens=200000,
                    ),
                ),
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="How can I write hello world in python?",
                        ),
                    ],
                ),
                AmazonQModelMetadata(
                    name="amazon_q",
                    provider="amazon_q",
                    role_arn="role-arn",
                    llm_definition=ChatAmazonQDefinition(
                        gitlab_identifier="amazon_q",
                        name="Amazon Q",
                        max_context_tokens=100000,
                    ),
                ),
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="chat history",
                        ),
                        Message(role=Role.ASSISTANT, content="chat history"),
                        Message(
                            role=Role.USER,
                            content="What's the title of this issue?",
                            context=Context(type="issue", content="issue content"),
                            current_file=CurrentFile(
                                file_path="main.py",
                                data="def main()",
                                selected_code=True,
                            ),
                        ),
                    ],
                    options=AgentRequestOptions(
                        agent_scratchpad=ReActAgentScratchpad(
                            agent_type="react",
                            steps=[
                                ReActAgentScratchpad.AgentStep(
                                    thought="thought",
                                    tool="tool",
                                    tool_input="tool_input",
                                    observation="observation",
                                )
                            ],
                        ),
                    ),
                    unavailable_resources=["Mystery Resource 1", "Mystery Resource 2"],
                ),
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                    ),
                ),
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="chat history",
                        ),
                        Message(role=Role.ASSISTANT, content="chat history"),
                        Message(
                            role=Role.USER,
                            content="What's the title of this issue?",
                            context=Context(type="issue", content="issue content"),
                            current_file=CurrentFile(
                                file_path="main.py",
                                data="def main()",
                                selected_code=True,
                            ),
                        ),
                        Message(
                            role=Role.ASSISTANT,
                            content=None,
                            agent_scratchpad=[
                                AgentStep(
                                    action=AgentToolAction(
                                        thought="thought",
                                        tool="tool",
                                        tool_input="tool_input",
                                    ),
                                    observation="observation",
                                )
                            ],
                        ),
                    ],
                    unavailable_resources=["Mystery Resource 1", "Mystery Resource 2"],
                ),
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                    ),
                ),
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
            (
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What this MR changing?",
                            context=MergeRequestContext(
                                type="merge_request", title="Fixing database"
                            ),
                        ),
                        Message(
                            role=Role.ASSISTANT,
                            content=None,
                            agent_scratchpad=[],
                        ),
                    ],
                ),
                None,
                "thought\nFinal Answer: answer\n",
                [AgentFinalAnswer(text=c) for c in "answer"],
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_model", "mocked_tools")
    async def test_success(
        self,
        mock_client: TestClient,
        mock_create_event_stream: Mock,
        agent_request: AgentRequest,
        model_metadata: TypeModelMetadata,
        expected_events: list[TypeAgentEvent],
    ):

        async def _stream_gen():
            for event in expected_events:
                yield event

        side_effect = mock_create_event_stream.side_effect

        async def dynamic_side_effect(*args, **kwargs):
            inputs_part, _ = await side_effect(*args, **kwargs)

            return inputs_part, _stream_gen()

        mock_create_event_stream.side_effect = dynamic_side_effect

        json_params = agent_request.model_dump(mode="json")
        if model_metadata:
            json_params["model_metadata"] = model_metadata.model_dump(
                exclude={"llm_definition", "friendly_name"},
                mode="json",
            )

        response = mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json=json_params,
        )

        actual_events = [
            chunk_to_model(chunk, AgentFinalAnswer)
            for chunk in response.text.strip().split("\n")
        ]

        assert response.status_code == 200
        assert actual_events == expected_events
        mock_create_event_stream.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "messages",
            "actions",
            "model_metadata",
            "expected_actions",
            "unavailable_resources",
        ),
        [
            (
                [
                    Message(
                        role=Role.USER,
                        content="chat history",
                    ),
                    Message(role=Role.ASSISTANT, content="chat history"),
                    Message(
                        role=Role.USER,
                        content="What's the title of this issue?",
                        context=Context(type="issue", content="issue content"),
                        current_file=CurrentFile(
                            file_path="main.py",
                            data="def main()",
                            selected_code=True,
                        ),
                    ),
                    Message(
                        role=Role.ASSISTANT,
                        content=None,
                        agent_scratchpad=[
                            AgentStep(
                                action=AgentToolAction(
                                    thought="thought",
                                    tool="tool",
                                    tool_input="tool_input",
                                ),
                                observation="observation",
                            )
                        ],
                    ),
                ],
                [
                    AgentToolAction(
                        thought="thought",
                        tool="tool",
                        tool_input="tool_input",
                    )
                ],
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                    ),
                ),
                [
                    AgentToolAction(
                        thought="thought",
                        tool="tool",
                        tool_input="tool_input",
                    )
                ],
                ["Mystery Resource 1", "Mystery Resource 2"],
            ),
        ],
    )
    async def test_legacy_success(
        self,
        mock_client: TestClient,
        mock_create_event_stream: Mock,
        mock_track_internal_event,
        messages: list[Message],
        actions: list[TypeAgentEvent],
        expected_actions: list[TypeAgentEvent],
        model_metadata: ModelMetadata,
        unavailable_resources: list[str],
    ):
        async def _agent_stream(*_args, **_kwargs) -> AsyncIterator[TypeAgentEvent]:
            for action in actions:
                yield action

        side_effect = mock_create_event_stream.side_effect

        async def dynamic_side_effect(*args, **kwargs):
            inputs_part, _ = await side_effect(*args, **kwargs)

            return inputs_part, _agent_stream()

        mock_create_event_stream.side_effect = dynamic_side_effect

        mock_now = datetime(2024, 12, 25)
        expected_date_string = "Wednesday, December 25, 2024"

        with patch("ai_gateway.api.v2.chat.agent.datetime") as mock_datetime:
            mock_datetime.now.return_value = mock_now

            response = mock_client.post(
                "/chat/agent",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                },
                json={
                    "messages": [m.model_dump(mode="json") for m in messages],
                    "model_metadata": model_metadata.model_dump(
                        exclude={"llm_definition", "friendly_name"},
                        mode="json",
                    ),
                    "unavailable_resources": unavailable_resources,
                },
            )

        actual_actions = [
            chunk_to_model(chunk, AgentToolAction)
            for chunk in response.text.strip().split("\n")
        ]

        ReActAgentInputs(
            messages=messages,
            agent_scratchpad=[
                AgentStep(
                    action=AgentToolAction(
                        thought="thought",
                        tool="tool",
                        tool_input="tool_input",
                    ),
                    observation="observation",
                )
            ],
            unavailable_resources=unavailable_resources,
            current_date=expected_date_string,
        )

        assert response.status_code == 200
        assert actual_actions == expected_actions

        mock_create_event_stream.assert_called_once()

        mock_track_internal_event.assert_called_once_with(
            "request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "auth_user,agent_request,expected_status_code,expected_error,expected_internal_events,model_metadata",
        [
            (
                CloudConnectorUser(
                    authenticated=True, claims=UserClaims(scopes=["duo_classic_chat"])
                ),
                AgentRequest(messages=[Message(role=Role.USER, content="Hi")]),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True, claims=UserClaims(scopes="wrong_scope")
                ),
                AgentRequest(messages=[Message(role=Role.USER, content="Hi")]),
                403,
                '{"detail":"Unauthorized to access duo chat"}',
                [],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["duo_classic_chat", "include_file_context"]
                    ),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=[AdditionalContext(category="file")],
                        )
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_include_file_context",
                        category="ai_gateway.api.v2.chat.agent",
                    ),
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["duo_classic_chat", "include_terminal_context"]
                    ),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Explain this terminal content",
                            additional_context=[
                                AdditionalContext(
                                    category="terminal",
                                    content="zsh: command not found: fakecommand",
                                )
                            ],
                        ),
                        Message(role=Role.ASSISTANT, content=None, agent_scratchpad=[]),
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["duo_classic_chat", "include_repository_context"]
                    ),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Some prompt",
                            additional_context=[
                                AdditionalContext(
                                    category="repository",
                                    content="some repository context",
                                )
                            ],
                        ),
                        Message(role=Role.ASSISTANT, content=None, agent_scratchpad=[]),
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["duo_classic_chat", "include_directory_context"]
                    ),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Some prompt",
                            additional_context=[
                                AdditionalContext(
                                    category="directory",
                                    content="some directory context",
                                )
                            ],
                        ),
                        Message(role=Role.ASSISTANT, content=None, agent_scratchpad=[]),
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True, claims=UserClaims(scopes=["duo_classic_chat"])
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=[],
                        )
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True, claims=UserClaims(scopes=["duo_classic_chat"])
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=None,
                        )
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["amazon_q_integration"]),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=None,
                        )
                    ]
                ),
                403,
                '{"detail":"Unauthorized to access duo chat"}',
                [],
                None,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["amazon_q_integration"]),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=None,
                        )
                    ],
                ),
                200,
                "",
                [
                    call(
                        "request_amazon_q_integration",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                AmazonQModelMetadata(
                    name="amazon_q",
                    provider="amazon_q",
                    role_arn="role-arn",
                    llm_definition=ChatAmazonQDefinition(
                        gitlab_identifier="amazon_q",
                        name="Amazon Q",
                        max_context_tokens=100000,
                    ),
                ),
            ),
            (
                CloudConnectorUser(
                    authenticated=True, claims=UserClaims(scopes=["duo_classic_chat"])
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi",
                            additional_context=[AdditionalContext(category="file")],
                        )
                    ]
                ),
                403,
                '{"detail":"Unauthorized to access include_file_context"}',
                [],
                None,
            ),
        ],
    )
    @pytest.mark.usefixtures("auth_user", "mock_model")
    async def test_authorization(
        self,
        agent_request: AgentRequest,
        mock_client: TestClient,
        expected_status_code: int,
        expected_error: str,
        expected_internal_events,
        mock_track_internal_event: Mock,
        model_metadata,
    ):
        json_params = agent_request.model_dump(mode="json")

        if model_metadata:
            json_params["model_metadata"] = model_metadata.model_dump(
                exclude={"llm_definition", "friendly_name"},
                mode="json",
            )

        response = mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json=json_params,
        )

        assert response.status_code == expected_status_code

        if expected_error:
            assert response.text == expected_error
        else:
            mock_track_internal_event.assert_has_calls(expected_internal_events)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "auth_user,agent_request,expected_status_code,expected_error,expected_internal_events,model_metadata,config_values,feature_enablement_type",
        [
            # Non-cutoff user (holds duo_classic_chat): standalone classic chat passes.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_classic_chat"]),
                ),
                AgentRequest(messages=[Message(role=Role.USER, content="Hi")]),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
                {"custom_models": {"enabled": True}},
                "duo_pro",
            ),
            # Non-cutoff user: @GitLabDuo mention still authorizes against duo_classic_chat
            # (primary path passes; the carve-out is only a fallback). Header is irrelevant.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_classic_chat"]),
                ),
                AgentRequest(
                    messages=[
                        Message(role=Role.USER, content="@GitLabDuo explain this diff")
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_classic_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
                {"custom_models": {"enabled": True}},
                "duo_core",
            ),
            # Cutoff cohort (holds duo_chat, lacks duo_classic_chat): standalone classic chat
            # is blocked. Blank enablement-type header proves the block is header-independent.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_chat"]),
                ),
                AgentRequest(messages=[Message(role=Role.USER, content="Hi")]),
                403,
                '{"detail":"Duo Core no longer authorized to access Duo Classic Chat"}',
                [],
                None,
                {"custom_models": {"enabled": True}},
                "",
            ),
            # Cutoff cohort: @GitLabDuo MR mention is re-authorized against duo_chat. Blank
            # header proves this covers the blank-enablement cohort too.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_chat"]),
                ),
                AgentRequest(
                    messages=[
                        Message(role=Role.USER, content="@GitLabDuo explain this diff")
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
                {"custom_models": {"enabled": True}},
                "",
            ),
            # Cutoff cohort: preamble user message (injected MR context) precedes the
            # @GitLabDuo trigger; the last user message carries the ping. Must be allowed.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_chat"]),
                ),
                AgentRequest(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Here is the MR diff: +added line\n-removed line",
                        ),
                        Message(
                            role=Role.USER,
                            content="@GitLabDuo explain this diff",
                        ),
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
                {"custom_models": {"enabled": True}},
                "duo_core",
            ),
            # Cutoff cohort, second ReAct step: the @GitLabDuo user message is NOT last; the
            # last message is the assistant scratchpad (content=None). Must still be allowed.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["duo_chat"]),
                ),
                AgentRequest(
                    messages=[
                        Message(role=Role.USER, content="@GitLabDuo explain this diff"),
                        Message(
                            role=Role.ASSISTANT,
                            content=None,
                            agent_scratchpad=[
                                AgentStep(
                                    action=AgentToolAction(
                                        thought="thought",
                                        tool="merge_request_reader",
                                        tool_input="{}",
                                    ),
                                    observation="MR data",
                                )
                            ],
                        ),
                    ]
                ),
                200,
                "",
                [
                    call(
                        "request_duo_chat",
                        category="ai_gateway.api.v2.chat.agent",
                    )
                ],
                None,
                {"custom_models": {"enabled": True}},
                "duo_core",
            ),
            # User entitled to neither duo_classic_chat nor duo_chat: even an @GitLabDuo
            # mention cannot grant access — the fallback re-auth against duo_chat also fails.
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(scopes=["amazon_q_integration"]),
                ),
                AgentRequest(
                    messages=[
                        Message(role=Role.USER, content="@GitLabDuo explain this diff")
                    ]
                ),
                403,
                '{"detail":"Unauthorized to access duo chat"}',
                [],
                None,
                {"custom_models": {"enabled": True}},
                "",
            ),
        ],
    )
    @pytest.mark.usefixtures(
        "auth_user", "mock_model", "config_values", "internal_events_enabled"
    )
    async def test_authorization_with_duo_core_cutoff(
        self,
        agent_request: AgentRequest,
        mock_client: TestClient,
        expected_status_code: int,
        expected_error: str,
        expected_internal_events,
        mock_track_internal_event: Mock,
        mock_track_unified_event: Mock,
        model_metadata,
        feature_enablement_type: str,
    ):
        json_params = agent_request.model_dump(mode="json")

        if model_metadata:
            json_params["model_metadata"] = model_metadata.model_dump(
                exclude={"llm_definition", "friendly_name"},
                mode="json",
            )

        headers = {
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Feature-Enablement-Type": feature_enablement_type,
        }

        response = mock_client.post(
            "/chat/agent",
            headers=headers,
            json=json_params,
        )

        assert response.status_code == expected_status_code

        if expected_error:
            assert response.text == expected_error
            mock_track_unified_event.assert_not_called()
        else:
            mock_track_internal_event.assert_has_calls(expected_internal_events)
            mock_track_unified_event.assert_has_calls(
                [
                    call(f"sidecar_test_{c.args[0]}", **c.kwargs)
                    for c in expected_internal_events
                ]
            )


class TestChatAgent:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "messages",
            "model_response",
            "expected_actions",
        ),
        [
            (
                [
                    Message(role=Role.USER, content="Basic request"),
                    Message(
                        role=Role.ASSISTANT,
                        content=None,
                        agent_scratchpad=[],
                    ),
                ],
                "thought\nFinal Answer: answer\n",
                [
                    AgentFinalAnswer(
                        text=c,
                    )
                    for c in "answer"
                ],
            ),
            (
                [
                    Message(
                        role=Role.USER,
                        content="Request with '{}' in the input",
                        current_file=CurrentFile(
                            file_path="main.c",
                            data="int main() {}",
                            selected_code=True,
                        ),
                    ),
                    Message(
                        role=Role.ASSISTANT,
                        content=None,
                        agent_scratchpad=[],
                    ),
                ],
                "thought\nFinal Answer: answer\n",
                [
                    AgentFinalAnswer(
                        text=c,
                    )
                    for c in "answer"
                ],
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_model", "mocked_tools", "internal_events_enabled")
    async def test_request(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
        messages: list[Message],
        expected_actions: list[TypeAgentEvent],
    ):
        response = mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "messages": [m.model_dump(mode="json") for m in messages],
            },
        )

        actual_actions = [
            chunk_to_model(chunk, AgentFinalAnswer)
            for chunk in response.text.strip().split("\n")
        ]

        assert response.status_code == 200
        assert actual_actions == expected_actions

        mock_track_internal_event.assert_called_once_with(
            "request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )
        mock_track_unified_event.assert_called_once_with(
            "sidecar_test_request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )


def _post_with_routed_events(mock_client, routed_events, json):
    with patch.object(
        InternalEventsClient,
        "routes_to_proxy",
        side_effect=lambda name: name in routed_events,
    ):
        return mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json=json,
        )


_CLASSIC_CHAT_REQUEST = {
    "messages": [
        Message(role=Role.USER, content="Basic request").model_dump(mode="json"),
        Message(role=Role.ASSISTANT, content=None, agent_scratchpad=[]).model_dump(
            mode="json"
        ),
    ],
}


@pytest.mark.usefixtures("mock_model", "mocked_tools", "internal_events_enabled")
class TestChatAgentProxyRoutedShadow:
    @pytest.mark.parametrize("routed_events", [[], ["request_some_other_event"]])
    def test_shadow_event_sent_when_request_event_is_not_routed(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
        routed_events,
    ):
        response = _post_with_routed_events(
            mock_client, routed_events, _CLASSIC_CHAT_REQUEST
        )

        assert response.status_code == 200
        mock_track_internal_event.assert_called_once_with(
            "request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )
        mock_track_unified_event.assert_called_once_with(
            "sidecar_test_request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )

    def test_shadow_event_skipped_when_request_event_is_routed(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
    ):
        response = _post_with_routed_events(
            mock_client, ["request_duo_classic_chat"], _CLASSIC_CHAT_REQUEST
        )

        assert response.status_code == 200
        mock_track_internal_event.assert_called_once_with(
            "request_duo_classic_chat",
            category="ai_gateway.api.v2.chat.agent",
        )
        mock_track_unified_event.assert_not_called()


@pytest.mark.usefixtures("mock_model", "mocked_tools")
class TestChatAgentShadowWithInternalEventsDisabled:
    def test_shadow_event_skipped_when_internal_events_are_disabled(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
    ):
        response = _post_with_routed_events(mock_client, [], _CLASSIC_CHAT_REQUEST)

        assert response.status_code == 200
        mock_track_unified_event.assert_not_called()


@pytest.mark.parametrize(
    "auth_user",
    [CloudConnectorUser(authenticated=True, claims=UserClaims(scopes=["duo_chat"]))],
)
@pytest.mark.parametrize("config_values", [{"custom_models": {"enabled": True}}])
@pytest.mark.usefixtures(
    "auth_user", "mock_model", "config_values", "internal_events_enabled"
)
class TestChatAgentProxyRoutedShadowDuoChat:
    @staticmethod
    def _request():
        return AgentRequest(
            messages=[Message(role=Role.USER, content="@GitLabDuo explain this diff")]
        ).model_dump(mode="json")

    @pytest.mark.parametrize("routed_events", [[], ["request_duo_classic_chat"]])
    def test_duo_chat_shadow_sent_when_not_routed(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
        routed_events,
    ):
        response = _post_with_routed_events(mock_client, routed_events, self._request())

        assert response.status_code == 200
        mock_track_internal_event.assert_called_once_with(
            "request_duo_chat", category="ai_gateway.api.v2.chat.agent"
        )
        mock_track_unified_event.assert_called_once_with(
            "sidecar_test_request_duo_chat",
            category="ai_gateway.api.v2.chat.agent",
        )

    def test_duo_chat_shadow_skipped_when_routed(
        self,
        mock_client: TestClient,
        mock_track_internal_event,
        mock_track_unified_event,
    ):
        response = _post_with_routed_events(
            mock_client, ["request_duo_chat"], self._request()
        )

        assert response.status_code == 200
        mock_track_internal_event.assert_called_once_with(
            "request_duo_chat", category="ai_gateway.api.v2.chat.agent"
        )
        mock_track_unified_event.assert_not_called()


@pytest.mark.usefixtures("mock_model", "mocked_tools", "mock_track_internal_event")
class TestChatAgentPageContextTitle:
    @pytest.fixture(name="model_response")
    def model_response_fixture(self):
        return "thought\nFinal Answer: answer\n"

    @pytest.fixture(name="spy_create_event_stream")
    def spy_create_event_stream_fixture(self):
        # Wrap rather than replace, so the real agent still renders the title into its prompt
        with patch(
            "ai_gateway.api.v2.chat.agent.create_event_stream",
            wraps=create_event_stream,
        ) as spy:
            yield spy

    def _post_title(self, mock_client: TestClient, context_type: str, title: str):
        return mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Summarize this",
                        "context": {"type": context_type, "title": title},
                    },
                ],
            },
        )

    def _assert_streamed_answer(self, response):
        assert response.status_code == 200
        # The status is sent before the agent runs, so check the streamed events too
        assert [
            chunk_to_model(chunk, AgentFinalAnswer)
            for chunk in response.text.strip().split("\n")
        ] == [AgentFinalAnswer(text=c) for c in "answer"]

    def _received_title(self, spy_create_event_stream: Mock) -> str:
        agent_request = spy_create_event_stream.call_args.kwargs["agent_request"]
        return agent_request.messages[0].context.title

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "context_type", ["commit", "epic", "issue", "merge_request", "work_item"]
    )
    async def test_title_at_limit_is_kept(
        self,
        mock_client: TestClient,
        spy_create_event_stream: Mock,
        context_type: str,
    ):
        title = "a" * MAX_TITLE_LENGTH

        response = self._post_title(mock_client, context_type, title)

        self._assert_streamed_answer(response)
        assert self._received_title(spy_create_event_stream) == title

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "context_type", ["commit", "epic", "issue", "merge_request", "work_item"]
    )
    @pytest.mark.parametrize("title_length", [MAX_TITLE_LENGTH + 1, 100_000])
    async def test_title_over_limit_is_truncated(
        self,
        mock_client: TestClient,
        spy_create_event_stream: Mock,
        context_type: str,
        title_length: int,
    ):
        title = "a" * MAX_TITLE_LENGTH + "b" * (title_length - MAX_TITLE_LENGTH)

        response = self._post_title(mock_client, context_type, title)

        self._assert_streamed_answer(response)
        assert self._received_title(spy_create_event_stream) == "a" * MAX_TITLE_LENGTH


class TestChatUsage:
    """Token usage on the agent stream, exercised through the real ReAct agent.

    Coverage for
    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/2535:
    the model reports usage metadata at the end of its stream; the endpoint must emit it
    as a single terminal `usage` event so clients can attribute the request's token
    consumption.
    """

    @pytest.fixture(name="model_response")
    def model_response_fixture(self):
        return "thought\nFinal Answer: answer\n"

    @pytest.fixture(name="usage_metadata")
    def usage_metadata_fixture(self):
        return UsageMetadata(input_tokens=8, output_tokens=12, total_tokens=20)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_model", "mocked_tools", "mock_track_internal_event")
    async def test_usage_event_terminates_stream(self, mock_client: TestClient):
        response = mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "messages": [
                    Message(role=Role.USER, content="Basic request").model_dump(
                        mode="json"
                    ),
                    Message(
                        role=Role.ASSISTANT, content=None, agent_scratchpad=[]
                    ).model_dump(mode="json"),
                ],
            },
        )

        assert response.status_code == 200

        events = [json.loads(chunk) for chunk in response.text.strip().split("\n")]

        assert events[-1] == {
            "type": "usage",
            "data": {"usage": {"fake-model": {"input_tokens": 8, "output_tokens": 12}}},
        }
        # All preceding events are unchanged final-answer deltas
        assert {event["type"] for event in events[:-1]} == {"final_answer_delta"}
        assert "".join(event["data"]["text"] for event in events[:-1]) == "answer"


class TestChatNoUsage:
    """No `usage` event when the model reports no usage metadata."""

    @pytest.fixture(name="model_response")
    def model_response_fixture(self):
        return "thought\nFinal Answer: answer\n"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_model", "mocked_tools", "mock_track_internal_event")
    async def test_no_usage_event(self, mock_client: TestClient):
        response = mock_client.post(
            "/chat/agent",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "messages": [
                    Message(role=Role.USER, content="Basic request").model_dump(
                        mode="json"
                    ),
                    Message(
                        role=Role.ASSISTANT, content=None, agent_scratchpad=[]
                    ).model_dump(mode="json"),
                ],
            },
        )

        assert response.status_code == 200

        events = [json.loads(chunk) for chunk in response.text.strip().split("\n")]
        assert {event["type"] for event in events} == {"final_answer_delta"}


class TestChatUsageOnError:
    """No `usage` event when the stream fails, even with usage already recorded."""

    @pytest.fixture(name="model_response")
    def model_response_fixture(self):
        return "thought\nFinal Answer: answer\n"

    @pytest.fixture(name="model_error")
    def model_error_fixture(self):
        return ValueError("overloaded")

    @pytest.fixture(name="seeded_token_usage")
    def seeded_token_usage_fixture(self):
        # A model error fires on_llm_error, so nothing ever reaches the usage
        # callback in this scenario. Seed the accumulator at request entry to
        # simulate usage registered before the failure: the only thing keeping
        # these counts off the wire is that the emit is skipped when the stream
        # loop raises.
        def seed():
            token_usage.set({"claude": {"input_tokens": 5, "output_tokens": 7}})

        with patch(
            "ai_gateway.api.v2.chat.agent.init_token_usage", side_effect=seed
        ) as mock:
            yield mock

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_model", "mocked_tools", "mock_track_internal_event", "seeded_token_usage"
    )
    async def test_no_usage_event_after_error(self, mock_client: TestClient):
        # TestClient discards the body of a stream that raises mid-response, so read
        # the truncated stream through the raw ASGI transport instead
        transport = httpx.ASGITransport(app=mock_client.app, raise_app_exceptions=False)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/chat/agent",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                },
                json={
                    "messages": [
                        Message(role=Role.USER, content="Basic request").model_dump(
                            mode="json"
                        ),
                        Message(
                            role=Role.ASSISTANT, content=None, agent_scratchpad=[]
                        ).model_dump(mode="json"),
                    ],
                },
            )

        assert response.status_code == 200

        events = [
            json.loads(line) for line in response.text.strip().split("\n") if line
        ]

        # The agent surfaces the error event and re-raises; the usage emit after the
        # stream loop is skipped, so the recorded usage never reaches the wire
        assert events
        assert events[-1]["type"] == "error"
        assert all(event["type"] != "usage" for event in events)
