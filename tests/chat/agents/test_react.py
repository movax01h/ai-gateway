import itertools
from typing import Optional
from unittest.mock import patch

import fastapi
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.outputs import Generation
from langchain_core.runnables import RunnableBinding
from starlette_context import context, request_cycle_context
from structlog.testing import capture_logs

from ai_gateway.chat.agents.react import (
    AgentError,
    AgentFinalAnswer,
    AgentToolAction,
    AgentUnknownAction,
    ReActAgent,
    ReActAgentInputs,
    ReActPlainTextParser,
    ReActPromptTemplate,
)
from ai_gateway.chat.agents.typing import (
    AdditionalContext,
    AgentStep,
    CurrentFile,
    Message,
    ReActParserConfig,
)
from ai_gateway.chat.context.current_page import Context, IssueContext
from ai_gateway.chat.tools.gitlab import IssueReader, MergeRequestReader
from ai_gateway.model_selection.models import ModelClassProvider
from ai_gateway.models.base_chat import Role
from ai_gateway.prompts import Prompt
from lib.feature_flags.context import FeatureFlag
from lib.guardrails import GUARDRAIL_INTERVENED_WARNING


@pytest.fixture(name="inputs")
def inputs_fixture():
    return ReActAgentInputs(
        messages=[
            Message(role=Role.USER, content="Hi, how are you?"),
            Message(role=Role.ASSISTANT, content="I'm good!"),
        ]
    )


@pytest.fixture(name="prompt_template")
def prompt_template_fixture():
    return {
        "system": "{% include 'chat/react/system/1.0.0.jinja' %}",
        "user": "{% include 'chat/react/user/1.0.0.jinja' %}",
        "assistant": "{% include 'chat/react/assistant/1.0.0.jinja' %}",
    }


@pytest.fixture(name="prompt_template_factory")
def prompt_template_factory_fixture():
    return ReActPromptTemplate


@pytest.fixture(name="agent")
def agent_fixture(prompt: Prompt):
    return ReActAgent(prompt=prompt)


@pytest.fixture(autouse=True)
def stub_feature_flags(enable_feature_flags):
    with enable_feature_flags(FeatureFlag.EXPANDED_AI_LOGGING):
        yield


class TestReActPlainTextParser:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "thought1\nAction: tool1\nAction Input: tool_input1\n",
                AgentToolAction(
                    thought="thought1",
                    tool="tool1",
                    tool_input="tool_input1",
                ),
            ),
            (
                "thought1\nAction: gitlab_documentation\n-Action Input: tool_input1\n",
                AgentToolAction(
                    thought="thought1",
                    tool="gitlab_documentation",
                    tool_input="tool_input1",
                ),
            ),
            (
                "thought1\nAction: gitlab_documentation\n- Action Input: tool_input1\n",
                AgentToolAction(
                    thought="thought1",
                    tool="gitlab_documentation",
                    tool_input="tool_input1",
                ),
            ),
            (
                "thought1\nFinal Answer: final answer\n",
                AgentFinalAnswer(
                    text="final answer",
                ),
            ),
            (
                "Hi, I'm GitLab Duo Chat.",
                AgentUnknownAction(
                    text="Hi, I'm GitLab Duo Chat.",
                ),
            ),
        ],
    )
    def test_agent_message(self, text: str, expected: AgentToolAction):
        parser = ReActPlainTextParser()
        actual = parser.parse(text)

        assert actual == expected

    @pytest.mark.parametrize(
        ("meta_data", "expected_reason"),
        [
            # Vertex finish_reason
            ({"finish_reason": "stop"}, "stop"),
            # Anthropic stop_reason
            ({"stop_reason": "end_turn"}, "end_turn"),
            # Both present (should not happen) (Anthropic takes precedence)
            (
                {"finish_reason": "stop", "stop_reason": "end_turn"},
                "end_turn",
            ),
            # Empty metadata
            ({}, None),
            # None values
            ({"finish_reason": None}, None),
            ({"stop_reason": None}, None),
        ],
    )
    def test_parse_finish_reason(self, meta_data: dict, expected_reason: str):
        parser = ReActPlainTextParser()
        actual_reason = parser.parse_finish_reason(meta_data)

        assert actual_reason == expected_reason

    def test_guardrail_intervened_returns_unknown_action(self):
        parser = ReActPlainTextParser()
        response = [
            Generation(
                text="blocked",
                message=AIMessage(
                    content="blocked",
                    response_metadata={"finish_reason": "guardrail_intervened"},
                ),
            )
        ]

        event = parser.parse_result(response)

        assert isinstance(event, AgentUnknownAction)
        assert event.text == "blocked"

    @pytest.mark.parametrize(
        ("message", "finish_reason", "expected"),
        [
            (
                "<message>Thought: test\nFinal Answer: This is the answer</message>",
                "stop",
                AgentFinalAnswer(text="This is the answer", finish_reason="stop"),
            ),
            (
                "<message>Thought: test\nFinal Answer: No finish reason</message>",
                None,
                AgentFinalAnswer(text="No finish reason", finish_reason=None),
            ),
            (
                "<message>Thought: test\nNo Final Answer here</message>",
                "stop",
                None,
            ),
        ],
    )
    def test_parse_final_answer(
        self,
        message: str,
        finish_reason: Optional[str],
        expected: Optional[AgentFinalAnswer],
    ):
        parser = ReActPlainTextParser()
        actual = parser._parse_final_answer(message, finish_reason)

        assert actual == expected

    @pytest.mark.parametrize(
        ("text", "finish_reason", "expected"),
        [
            (
                "thought1\nFinal Answer: final answer",
                "stop",
                AgentFinalAnswer(text="final answer", finish_reason="stop"),
            ),
            (
                "thought1\nFinal Answer: final answer",
                None,
                AgentFinalAnswer(text="final answer", finish_reason=None),
            ),
            (
                "thought1\nAction: tool1\nAction Input: tool_input1",
                "stop",
                AgentToolAction(
                    thought="thought1",
                    tool="tool1",
                    tool_input="tool_input1",
                ),
            ),
        ],
    )
    def test_parse(self, text: str, finish_reason: Optional[str], expected):
        parser = ReActPlainTextParser()
        actual = parser._parse(text, finish_reason)

        assert actual == expected

    @pytest.mark.parametrize(
        ("strip_reasoning", "text", "expected_text"),
        [
            # Leaked orphan close tag (Qwen): the opening tag and the reasoning body
            # were routed elsewhere, only the </think> boundary spilled into content.
            (True, "t.\n</think>\n\nHello there", "Hello there"),
            # A complete reasoning block is removed.
            (True, "<think>reasoning here</think>Hello there", "Hello there"),
            # No reasoning tags: text is left untouched.
            (True, "Hello there", "Hello there"),
            # Mid-stream: reasoning opened but not yet closed, suppress it entirely.
            (True, "<think>still reasoning", ""),
            # A genuine answer that merely mentions an opening tag (not at the start)
            # is left untouched, since reasoning always leads the content.
            (
                True,
                "Use the <think> tag to open reasoning",
                "Use the <think> tag to open reasoning",
            ),
            # Disabled: the leak is preserved (e.g. for non-reasoning models).
            (
                False,
                "t.\n</think>\n\nHello there",
                "t.\n</think>\n\nHello there",
            ),
        ],
    )
    def test_strip_reasoning_unknown_action(
        self, strip_reasoning: bool, text: str, expected_text: str
    ):
        parser = ReActPlainTextParser(
            config=ReActParserConfig(strip_reasoning=strip_reasoning)
        )
        actual = parser.parse(text)

        assert isinstance(actual, AgentUnknownAction)
        assert actual.text == expected_text

    def test_strip_reasoning_ignores_late_close(self):
        # A </think> appearing well past the leak prefix belongs to a genuine answer
        # (e.g. one explaining the tag), so it must be left intact rather than truncated.
        parser = ReActPlainTextParser(config=ReActParserConfig(strip_reasoning=True))
        prefix = "a" * (parser.config.orphan_close_max_prefix + 1)
        text = f"{prefix}</think> trailing"

        actual = parser.parse(text)

        assert isinstance(actual, AgentUnknownAction)
        assert actual.text == text

    def test_strip_reasoning_removes_block_preserving_remainder(self):
        parser = ReActPlainTextParser(config=ReActParserConfig(strip_reasoning=True))

        assert (
            parser._strip_reasoning("<think>reasoning</think>\nremaining content")
            == "\nremaining content"
        )

    @pytest.mark.parametrize(
        ("buffer", "expected_type", "expected_text"),
        [
            # The parser is cumulative: langchain re-parses the full accumulated buffer
            # on every chunk. These cases walk a leaked reasoning stream tick by tick and
            # assert that a stray fragment never surfaces as an AgentFinalAnswer (the only
            # event ReActAgent.astream streams incrementally). AgentUnknownAction is buffered
            # to stream end, so the transient fragment it carries is never sent to the user.
            #
            # Orphan-close stream: fragment -> partial close -> full close -> answer body.
            ("t.", AgentUnknownAction, "t."),
            ("t.\n</thi", AgentUnknownAction, "t.\n</thi"),  # codespell:ignore
            ("t.\n</think>", AgentUnknownAction, ""),
            ("t.\n</think>\n\nFinal Answer: Hello", AgentFinalAnswer, "Hello"),
            # Partial-opener stream: a half-arrived <think> is held until it completes.
            ("<thi", AgentUnknownAction, "<thi"),  # codespell:ignore
            ("<think>rea", AgentUnknownAction, ""),
            ("<think>reasoning</think>", AgentUnknownAction, ""),
            (
                "<think>reasoning</think>\n\nFinal Answer: Hello",
                AgentFinalAnswer,
                "Hello",
            ),
            # Orphan fragment and the Final Answer marker land on the same tick: the
            # close is already present, so stripping runs before parsing -> no leak.
            ("t.\n</think>\n\nFinal Answer: Hello", AgentFinalAnswer, "Hello"),
            # Pathological ordering: a Final Answer marker precedes a complete close.
            # Stripping wipes everything up to </think>, so it suppresses rather than leaks.
            ("t.\nFinal Answer: Hi\n</think>", AgentUnknownAction, ""),
        ],
    )
    def test_strip_reasoning_partial_stream_never_leaks_fragment(
        self, buffer: str, expected_type: type, expected_text: str
    ):
        parser = ReActPlainTextParser(config=ReActParserConfig(strip_reasoning=True))

        event = parser.parse_result([Generation(text=buffer)], partial=True)

        assert isinstance(event, expected_type)
        assert isinstance(event, (AgentFinalAnswer, AgentUnknownAction))
        assert event.text == expected_text


class TestReActAgent:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "inputs",
            "model_response",
            "expected_actions",
        ),
        [
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this issue?",
                        ),
                    ],
                    agent_scratchpad=[],
                    tools=[IssueReader()],
                ),
                "Thought: I'm thinking...\nAction: issue_reader\nAction Input: random input",
                [
                    AgentToolAction(
                        thought="I'm thinking...",
                        tool="issue_reader",
                        tool_input="random input",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Summarize this Merge request",
                        ),
                    ],
                    agent_scratchpad=[],
                    tools=[MergeRequestReader()],
                ),
                "Thought: I'm thinking...\nAction: MergeRequestReader\nAction Input: random input",
                [
                    AgentToolAction(
                        thought="I'm thinking...",
                        tool="merge_request_reader",
                        tool_input="random input",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(role=Role.USER, content="How can I log output?"),
                        Message(
                            role=Role.ASSISTANT,
                            content="Use print function",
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
                        Message(
                            role=Role.USER,
                            content="Can you explain the print function?",
                        ),
                    ],
                    agent_scratchpad=[],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(text="A"),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="what's the description of this issue",
                        ),
                        Message(
                            role=Role.ASSISTANT,
                            content="PoC ReAct",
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
                        Message(role=Role.USER, content="What's your name?"),
                    ],
                    agent_scratchpad=[
                        AgentStep(
                            action=AgentToolAction(
                                thought="thought",
                                tool="ci_issue_reader",
                                tool_input="random input",
                            ),
                            observation="observation",
                        )
                    ],
                ),
                "Thought: I'm thinking...\nFinal Answer: Bar",
                [
                    AgentFinalAnswer(
                        text="B",
                    ),
                    AgentFinalAnswer(text="a"),
                    AgentFinalAnswer(text="r"),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Explain this issue",
                            context=Context(
                                type="issue", content="this issue is about Duo Chat"
                            ),
                        ),
                    ],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(
                        text="A",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Explain this issue",
                            context=IssueContext(type="issue", title="Duo Chat issue"),
                        ),
                    ],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(
                        text="A",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Explain this code",
                            current_file=CurrentFile(
                                file_path="main.py",
                                data="print",
                                selected_code=True,
                            ),
                        ),
                    ],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(
                        text="A",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Explain this code",
                            additional_context=[
                                AdditionalContext(
                                    id="id",
                                    category="file",
                                    content="print",
                                    metadata={"a": "b"},
                                )
                            ],
                        ),
                    ],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(
                        text="A",
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="Hi, how are you? Do not include Final Answer:, Thought: and Action: in response.",
                        ),
                    ],
                    agent_scratchpad=[],
                ),
                "I'm good. How about you?",
                [
                    AgentUnknownAction(
                        text="I'm good. How about you?",
                    ),
                ],
            ),
        ],
    )
    async def test_stream(
        self,
        inputs: ReActAgentInputs,
        expected_actions: list[AgentToolAction | AgentFinalAnswer | AgentUnknownAction],
        agent: ReActAgent,
    ):
        with capture_logs() as cap_logs, request_cycle_context({}):
            actual_actions = [action async for action in agent.astream(inputs)]

            if isinstance(expected_actions[0], AgentToolAction):
                assert (
                    context.get("duo_chat.agent_tool_action")
                    == expected_actions[0].tool
                )

        assert actual_actions == expected_actions
        response_streaming_events = list(
            filter(lambda entry: entry["event"] == "Response streaming", cap_logs)
        )
        assert len(response_streaming_events) > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "inputs",
            "model_provider",
            "should_add_anthropic_cache",
        ),
        [
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this issue?",
                        ),
                    ],
                    agent_scratchpad=[],
                    tools=[IssueReader()],
                ),
                ModelClassProvider.ANTHROPIC,
                True,
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this issue?",
                        ),
                    ],
                    agent_scratchpad=[],
                    tools=[IssueReader()],
                ),
                ModelClassProvider.LITE_LLM,
                False,
            ),
        ],
    )
    async def test_message_cache_control(
        self,
        prompt: Prompt,
        inputs: ReActAgentInputs,
        should_add_anthropic_cache: bool,
    ):
        prompt_value = prompt.prompt_tpl.invoke(inputs)

        for msg in prompt_value.to_messages():
            if isinstance(msg, SystemMessage):
                if should_add_anthropic_cache:
                    if isinstance(msg.content[0], dict):
                        content_dict = msg.content[0]
                        assert content_dict["type"] == "text"
                        assert content_dict["cache_control"] == {
                            "type": "ephemeral",
                            "ttl": "1h",
                        }
                    else:
                        raise TypeError(
                            f"Expected msg.content[0] to be a dict, but got {type(msg.content[0])}"
                        )
                else:
                    assert isinstance(msg.content, str)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "inputs",
            "model_error",
            "error_message",
            "expected_events",
        ),
        [
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this epic?",
                        ),
                    ],
                ),
                ValueError("overloaded_error"),
                "overloaded_error",
                [
                    AgentError(message="overloaded_error", retryable=True),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this epic?",
                        ),
                    ],
                ),
                ValueError(
                    "litellm.ServiceUnavailableError: litellm.MidStreamFallbackError: "
                    "litellm.InternalServerError: AnthropicError - Overloaded "
                    "Original exception: InternalServerError: "
                    "litellm.InternalServerError: AnthropicError - Overloaded"
                ),
                (
                    "litellm.ServiceUnavailableError: litellm.MidStreamFallbackError: "
                    "litellm.InternalServerError: AnthropicError - Overloaded "
                    "Original exception: InternalServerError: "
                    "litellm.InternalServerError: AnthropicError - Overloaded"
                ),
                [
                    AgentError(
                        message=(
                            "litellm.ServiceUnavailableError: litellm.MidStreamFallbackError: "
                            "litellm.InternalServerError: AnthropicError - Overloaded "
                            "Original exception: InternalServerError: "
                            "litellm.InternalServerError: AnthropicError - Overloaded"
                        ),
                        retryable=True,
                    ),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this epic?",
                        ),
                    ],
                ),
                ValueError("api_error"),
                "api_error",
                [
                    AgentError(message="api_error", retryable=False),
                ],
            ),
            (
                ReActAgentInputs(
                    messages=[
                        Message(
                            role=Role.USER,
                            content="What's the title of this epic?",
                        ),
                    ],
                ),
                ValueError(
                    "litellm.BadRequestError: BedrockException - "
                    "Your request was blocked by a guardrail policy. "
                    "Please revise your input and try again."
                ),
                (
                    "litellm.BadRequestError: BedrockException - "
                    "Your request was blocked by a guardrail policy. "
                    "Please revise your input and try again."
                ),
                [
                    AgentError(
                        message=(
                            "litellm.BadRequestError: BedrockException - "
                            "Your request was blocked by a guardrail policy. "
                            "Please revise your input and try again."
                        ),
                        retryable=False,
                    ),
                ],
            ),
        ],
    )
    async def test_stream_error(
        self,
        inputs: ReActAgentInputs,
        error_message: str,
        expected_events: list[AgentError],
        agent: ReActAgent,
    ):
        actual_events = []
        with pytest.raises(ValueError) as exc_info:
            async for event in agent.astream(inputs):
                actual_events.append(event)

        assert actual_events == expected_events
        assert str(exc_info.value) == error_message

    @pytest.mark.asyncio
    async def test_message_agent_scratchpad_validation(self):
        with pytest.raises(fastapi.HTTPException) as exc_info:
            Message(
                role=Role.USER,
                content="test",
                agent_scratchpad=[AgentStep(action=None, observation="test")],
            )

        assert exc_info.value.status_code == 400
        assert (
            exc_info.value.detail
            == "agent_scratchpad can only be present when role is ASSISTANT"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("inputs", "model_response", "expected_actions"),
        [
            (
                ReActAgentInputs(
                    messages=[
                        Message(role=Role.USER, content="What's the weather like?"),
                        Message(role=Role.ASSISTANT, content=None),
                    ],
                    agent_scratchpad=[],
                    tools=[],
                ),
                "Thought: I'm thinking...\nFinal Answer: A",
                [
                    AgentFinalAnswer(
                        text="A",
                    ),
                ],
            ),
        ],
    )
    async def test_stream_with_empty_assistant_content(
        self,
        inputs: ReActAgentInputs,
        expected_actions: list[AgentFinalAnswer],
        agent: ReActAgent,
        prompt: Prompt,
    ):
        with capture_logs() as cap_logs, request_cycle_context({}):
            actual_actions = [action async for action in agent.astream(inputs)]

        prompt_value = prompt.prompt_tpl.invoke(inputs)

        assert actual_actions == expected_actions
        response_streaming_events = list(
            filter(lambda entry: entry["event"] == "Response streaming", cap_logs)
        )
        assert len(response_streaming_events) > 0

        messages = prompt_value.to_messages()
        assert len(messages) == 3  # System, User and one added AI message


class TestAppendFinalMessageWarnings:
    """Test the _append_final_message_warnings method."""

    @pytest.mark.parametrize(
        ("event", "expected_text"),
        [
            (
                AgentFinalAnswer(
                    text="Response text", finish_reason="guardrail_intervened"
                ),
                ("Response text\n\n" + GUARDRAIL_INTERVENED_WARNING),
            ),
            (
                AgentFinalAnswer(text="Response text", finish_reason="stop"),
                "Response text",
            ),
            (
                AgentFinalAnswer(text="Response text", finish_reason=None),
                "Response text",
            ),
        ],
    )
    def test_append_final_message_warnings(self, event, expected_text, agent):
        result = agent._append_final_message_warnings(event)

        if expected_text is None:
            assert result == event
        else:
            assert isinstance(result, AgentFinalAnswer)
            assert result.text == expected_text


class TestReActPlainTextParserStreaming:
    """Cover the O(n) streaming path (_atransform).

    The parser streams the full accumulated buffer to `parse_result` while
    seeking a marker, then slices the Final Answer once confirmed. These tests
    feed a full response in fixed-size chunks (including sizes that split the
    `Final Answer:` marker across a chunk boundary) and assert the streamed
    result converges to the non-streaming `parse()` of the same text.
    """

    @staticmethod
    async def _chunks(text: str, size: int):
        for i in range(0, len(text), size):
            yield AIMessageChunk(content=text[i : i + size])

    async def _events(self, text: str, size: int, strip_reasoning: bool = False):
        parser = ReActPlainTextParser(
            config=ReActParserConfig(strip_reasoning=strip_reasoning)
        )
        return [e async for e in parser.atransform(self._chunks(text, size))]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 1000])
    @pytest.mark.parametrize(
        "text",
        [
            "Thought: t\nFinal Answer: Hello world",
            "Final Answer: A",
            "Final Answer:\n  indented answer  ",
            "Thought: reason\nFinal Answer: line1\n\nline2 with  spaces   ",
        ],
    )
    async def test_streamed_final_answer_matches_parse(self, text: str, size: int):
        parser = ReActPlainTextParser()
        reference = parser.parse(text)
        assert isinstance(reference, AgentFinalAnswer)

        events = await self._events(text, size)
        finals = [e for e in events if isinstance(e, AgentFinalAnswer)]

        # Streamed cumulative answer converges to the non-streaming parse.
        assert finals[-1].text == reference.text
        # Cumulative texts only ever extend (each is a prefix of the next), so the
        # deltas ReActAgent.astream emits never rewrite already-sent text.
        texts = [e.text for e in finals]
        for earlier, later in itertools.pairwise(texts):
            assert later.startswith(earlier)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 4, 1000])
    async def test_streamed_strip_reasoning_final_answer(self, size: int):
        text = "<think>long reasoning here</think>\n\nFinal Answer: Done"
        parser = ReActPlainTextParser(config=ReActParserConfig(strip_reasoning=True))
        reference = parser.parse(text)
        assert isinstance(reference, AgentFinalAnswer)
        assert reference.text == "Done"

        events = await self._events(text, size, strip_reasoning=True)
        finals = [e for e in events if isinstance(e, AgentFinalAnswer)]
        assert finals[-1].text == "Done"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 3, 1000])
    async def test_streamed_unknown_action(self, size: int):
        text = "I'm good. How about you?"
        events = await self._events(text, size)
        assert isinstance(events[-1], AgentUnknownAction)
        assert events[-1].text == text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 4, 1000])
    async def test_streamed_tool_action(self, size: int):
        text = "Thought: thinking\nAction: issue_reader\nAction Input: some input"
        reference = ReActPlainTextParser().parse(text)
        assert isinstance(reference, AgentToolAction)

        events = await self._events(text, size)
        tool_actions = [e for e in events if isinstance(e, AgentToolAction)]
        assert tool_actions, "expected a tool action"
        # Streamed tool action matches the non-streaming parse of the same text.
        assert tool_actions[-1] == reference

    @pytest.mark.asyncio
    async def test_streamed_finish_reason_propagates(self):
        parser = ReActPlainTextParser()

        async def chunks():
            yield AIMessageChunk(content="Final Answer: ")
            yield AIMessageChunk(content="Hi")
            yield AIMessageChunk(
                content="!", response_metadata={"stop_reason": "end_turn"}
            )

        events = [e async for e in parser.atransform(chunks())]
        finals = [e for e in events if isinstance(e, AgentFinalAnswer)]
        assert finals[-1].text == "Hi!"
        assert finals[-1].finish_reason == "end_turn"

    @pytest.mark.asyncio
    async def test_streamed_list_content_blocks(self):
        # Anthropic streams content as a list of typed blocks; _chunk_text_and_metadata
        # must concatenate the text blocks and ignore non-text ones.
        parser = ReActPlainTextParser()

        async def chunks():
            yield AIMessageChunk(content=[{"type": "text", "text": "Final Answer: "}])
            yield AIMessageChunk(
                content=[
                    {"type": "thinking", "thinking": "ignored"},
                    {"type": "text", "text": "Hello"},
                ]
            )
            yield AIMessageChunk(content=[{"type": "text", "text": " world"}])

        events = [e async for e in parser.atransform(chunks())]
        finals = [e for e in events if isinstance(e, AgentFinalAnswer)]
        assert finals[-1].text == "Hello world"

    @pytest.mark.asyncio
    async def test_streamed_finish_reason_on_textless_trailing_chunk(self):
        # finish_reason commonly arrives on a trailing metadata-only chunk with no
        # new text. The answer text is unchanged there, so it must still re-emit to
        # carry the reason (otherwise it is silently dropped).
        parser = ReActPlainTextParser()

        async def chunks():
            yield AIMessageChunk(content="Final Answer: Hi")
            yield AIMessageChunk(
                content="", response_metadata={"stop_reason": "end_turn"}
            )

        events = [e async for e in parser.atransform(chunks())]
        finals = [e for e in events if isinstance(e, AgentFinalAnswer)]
        assert finals[-1].text == "Hi"
        assert finals[-1].finish_reason == "end_turn"

    @pytest.mark.asyncio
    async def test_guardrail_warning_survives_textless_reason_chunk(
        self, agent, inputs
    ):
        # The parser re-emits on a reason-only trailing chunk (fixed above); this
        # confirms ReActAgent.astream then appends the guardrail warning derived
        # from that finish_reason instead of losing it.
        async def fake_stream(*_args, **_kwargs):
            yield AgentFinalAnswer(text="Blocked answer", finish_reason=None)
            yield AgentFinalAnswer(
                text="Blocked answer", finish_reason="guardrail_intervened"
            )

        with patch.object(
            RunnableBinding, "astream", lambda self, *a, **k: fake_stream()
        ):
            with request_cycle_context({}):
                events = [e async for e in agent.astream(inputs)]

        assert GUARDRAIL_INTERVENED_WARNING in events[-1].text

    def test_chunk_text_and_metadata_plain_string(self):
        assert ReActPlainTextParser._chunk_text_and_metadata("hi") == ("hi", None)

    def test_final_answer_content_start_requires_marker(self):
        with pytest.raises(ValueError):
            ReActPlainTextParser()._final_answer_content_start("no marker here")
