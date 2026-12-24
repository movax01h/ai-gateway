import asyncio
from dataclasses import replace
from typing import Optional, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tracers.base import AsyncBaseTracer
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from structlog.testing import capture_logs

from duo_workflow_service.agent_platform.constants import TOOL_APPROVAL_REVIEW_TAG
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    REVIEW_RUN_NAME,
    ToolApprovalAttempt,
    ToolApprovalBackendName,
    ToolApprovalClassifier,
    ToolApprovalOutcome,
    ToolApprovalRequest,
    ToolApprovalReview,
    ToolApprovalVerdict,
)

REQUEST = ToolApprovalRequest(
    tool_name="run_command",
    tool_args_json='{"command": "make test"}',
    calling_agent="developer",
)


class FakeBackend:
    def __init__(
        self,
        result=None,
        error: Optional[BaseException] = None,
        delay=0.0,
        name=ToolApprovalBackendName.OPENAI_DECISIONS,
    ):
        self.result = result
        self.error = error
        self.delay = delay
        self._name = name
        self.configs: list[RunnableConfig] = []

    @property
    def name(self) -> ToolApprovalBackendName:
        return self._name

    @property
    def model(self) -> Optional[str]:
        return f"{self._name}_model"

    async def review(self, request, config):
        self.configs.append(config)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result


class ConfigDroppingBackend:
    """Breaks the backend contract: its model call drops the ``config`` it's given."""

    name = ToolApprovalBackendName.LLM

    def __init__(self):
        self.model = FakeListChatModel(responses=["the reviewer's tokens"])

    async def review(self, request, config):
        await self.model.ainvoke("review this call")
        return ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW)


class LLMModelBackend:
    """Runs its model call inside one runnable invoked with the ``config`` it's given, as the reviewer graph is."""

    name = ToolApprovalBackendName.LLM

    def __init__(self):
        self.model = FakeListChatModel(responses=["allow"])

    async def review(self, request, config):
        async def run(_input, config: RunnableConfig):
            await self.model.ainvoke("review this call", config)
            return ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW)

        return await RunnableLambda(run).ainvoke(None, config)


class RunCollector(AsyncBaseTracer):
    """Keeps every traced run, as LangSmith would receive it."""

    def __init__(self):
        super().__init__()
        self.runs = []

    async def _persist_run(self, run):
        pass

    async def _start_trace(self, run):
        await super()._start_trace(run)
        self.runs.append(run)


class _GraphState(TypedDict):
    done: bool


class TestToolApprovalClassifier:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict", list(ToolApprovalVerdict))
    async def test_returns_the_backend_review(self, verdict):
        review = ToolApprovalReview(verdict=verdict, reason="why", confidence=0.9)
        classifier = ToolApprovalClassifier(FakeBackend(result=review))

        with capture_logs() as logs:
            assert await classifier.classify(REQUEST) == replace(
                review, backend=ToolApprovalBackendName.OPENAI_DECISIONS
            )

        assert {
            "event": "Tool approval classifier verdict",
            "verdict": verdict.value,
            "confidence": 0.9,
            "tool_name": "run_command",
            "calling_agent": "developer",
            "backend": "openai_decisions",
            "log_level": "info",
        } in logs

    def test_exposes_the_backend_name(self):
        classifier = ToolApprovalClassifier(FakeBackend())

        assert classifier.backend_name == ToolApprovalBackendName.OPENAI_DECISIONS

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("backend_kwargs", "timeout_seconds", "expected_log"),
        [
            pytest.param(
                {},
                1.0,
                {
                    "event": "Tool approval classifier reached no verdict; falling back to human approval",
                    "log_level": "info",
                },
                id="no_verdict",
            ),
            pytest.param(
                {
                    "result": ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW),
                    "delay": 1,
                },
                0.01,
                {
                    "event": "Tool approval classifier timed out; falling back to human approval",
                    "log_level": "warning",
                    "timeout_seconds": 0.01,
                },
                id="timeout",
            ),
            pytest.param(
                {"error": RuntimeError("boom")},
                1.0,
                {
                    "event": "Tool approval classifier failed; falling back to human approval",
                    "log_level": "error",
                    "exc_info": True,
                },
                id="error",
            ),
            pytest.param(
                {"error": GraphInterrupt()},
                1.0,
                {
                    "event": "Tool approval classifier paused or redirected inside its own run; falling back to human "
                    "approval",
                    "log_level": "warning",
                },
                id="interrupt",
            ),
            pytest.param(
                {"result": {"verdict": "allow"}},
                1.0,
                {
                    "event": "Tool approval classifier returned an invalid review; falling back to human approval",
                    "log_level": "warning",
                    "review_type": "dict",
                },
                id="dict_result",
            ),
            pytest.param(
                {"result": ToolApprovalVerdict.ALLOW},
                1.0,
                {
                    "event": "Tool approval classifier returned an invalid review; falling back to human approval",
                    "log_level": "warning",
                    "review_type": "ToolApprovalVerdict",
                },
                id="verdict_result",
            ),
            pytest.param(
                {"result": "allow"},
                1.0,
                {
                    "event": "Tool approval classifier returned an invalid review; falling back to human approval",
                    "log_level": "warning",
                    "review_type": "str",
                },
                id="string_result",
            ),
        ],
    )
    async def test_fails_closed(self, backend_kwargs, timeout_seconds, expected_log):
        classifier = ToolApprovalClassifier(
            FakeBackend(**backend_kwargs), timeout_seconds=timeout_seconds
        )

        with capture_logs() as logs:
            assert await classifier.classify(REQUEST) is None

        assert expected_log.items() <= logs[-1].items()

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self):
        classifier = ToolApprovalClassifier(FakeBackend(error=asyncio.CancelledError()))

        with pytest.raises(asyncio.CancelledError):
            await classifier.classify(REQUEST)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("config", "expected_tags", "expected_metadata"),
        [
            pytest.param(
                RunnableConfig(tags=["flow"], metadata={"workflow_id": "1"}),
                ["flow", TAG_NOSTREAM, TOOL_APPROVAL_REVIEW_TAG],
                {"workflow_id": "1"},
                id="adds_the_tags",
            ),
            pytest.param(
                RunnableConfig(tags=[TOOL_APPROVAL_REVIEW_TAG, TAG_NOSTREAM]),
                [TOOL_APPROVAL_REVIEW_TAG, TAG_NOSTREAM],
                {},
                id="does_not_repeat_the_tags",
            ),
            pytest.param(
                None, [TAG_NOSTREAM, TOOL_APPROVAL_REVIEW_TAG], {}, id="no_config"
            ),
        ],
    )
    async def test_forwards_the_config_as_a_named_review_run_without_streaming(
        self, config, expected_tags, expected_metadata
    ):
        backend = FakeBackend()
        original = dict(config) if config else None

        await ToolApprovalClassifier(backend).classify(REQUEST, config)

        assert backend.configs == [
            {
                "tags": expected_tags,
                "run_name": REVIEW_RUN_NAME,
                "metadata": {
                    **expected_metadata,
                    "tool_approval_tool_name": "run_command",
                    "tool_approval_calling_agent": "developer",
                    "tool_approval_backend": "openai_decisions",
                },
            }
        ]
        if config:
            assert config == original

    @pytest.mark.asyncio
    async def test_the_review_nests_under_the_calling_node_in_the_trace(self):
        backend = LLMModelBackend()
        classifier = ToolApprovalClassifier(backend)
        tracer = RunCollector()

        async def agent_node(state, config: RunnableConfig):
            await classifier.classify(REQUEST, config)
            return {"done": True}

        graph = StateGraph(_GraphState)
        graph.add_node("agent", agent_node)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)
        await graph.compile().ainvoke({"done": False}, {"callbacks": [tracer]})

        runs = {run.name: run for run in tracer.runs}
        review = runs[REVIEW_RUN_NAME]
        assert review.parent_run_id == runs["agent"].id
        assert review.extra["metadata"]["tool_approval_tool_name"] == "run_command"
        assert TOOL_APPROVAL_REVIEW_TAG in review.tags
        # The backend's own model call is a child of the review run, and inherits its tag.
        assert runs["FakeListChatModel"].parent_run_id == review.id
        assert TOOL_APPROVAL_REVIEW_TAG in runs["FakeListChatModel"].tags

    @pytest.mark.asyncio
    async def test_a_backend_model_call_without_config_does_not_stream(self):
        classifier = ToolApprovalClassifier(ConfigDroppingBackend())
        agent_model = FakeListChatModel(responses=["the agent's tokens"])

        async def agent_node(state, config: RunnableConfig):
            await agent_model.ainvoke("work", config)
            await classifier.classify(REQUEST, config)
            return {"done": True}

        graph = StateGraph(_GraphState)
        graph.add_node("agent", agent_node)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

        streamed = "".join(
            [
                message.content
                async for message, _ in graph.compile().astream(
                    {"done": False}, stream_mode="messages"
                )
            ]
        )

        assert streamed == "the agent's tokens"

    @pytest.mark.parametrize("timeout", [0, -1])
    def test_rejects_a_non_positive_timeout(self, timeout):
        with pytest.raises(ValueError, match="timeout_seconds"):
            ToolApprovalClassifier(FakeBackend(), timeout_seconds=timeout)


class TestFallback:
    ALLOW = ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW)
    ASK = ToolApprovalReview(verdict=ToolApprovalVerdict.ASK)

    def _llm(self, **kwargs):
        return FakeBackend(name=ToolApprovalBackendName.LLM, **kwargs)

    def test_exposes_the_fallback_name(self):
        classifier = ToolApprovalClassifier(FakeBackend(), fallback=self._llm())

        assert classifier.fallback_name == ToolApprovalBackendName.LLM
        assert ToolApprovalClassifier(FakeBackend()).fallback_name is None

    def test_rejects_a_fallback_that_repeats_the_backend(self):
        with pytest.raises(ValueError, match="repeats the backend"):
            ToolApprovalClassifier(FakeBackend(), fallback=FakeBackend())

    @pytest.mark.asyncio
    async def test_the_fallback_is_not_called_when_the_backend_allows(self):
        fallback = self._llm(result=self.ASK)
        classifier = ToolApprovalClassifier(
            FakeBackend(result=self.ALLOW), fallback=fallback
        )

        review = await classifier.classify(REQUEST)

        assert review == replace(
            self.ALLOW, backend=ToolApprovalBackendName.OPENAI_DECISIONS
        )
        assert fallback.configs == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [
            ToolApprovalVerdict.ALLOW,
            ToolApprovalVerdict.ASK,
            ToolApprovalVerdict.DENY,
        ],
    )
    async def test_the_fallback_decides_when_the_backend_asks(self, answer):
        attempts: list[ToolApprovalAttempt] = []
        fallback = self._llm(result=ToolApprovalReview(verdict=answer, reason="why"))
        classifier = ToolApprovalClassifier(
            FakeBackend(result=self.ASK), fallback=fallback, recorder=attempts.append
        )

        with capture_logs() as logs:
            review = await classifier.classify(REQUEST)

        assert review == ToolApprovalReview(
            verdict=answer, reason="why", backend=ToolApprovalBackendName.LLM
        )
        passed = [
            log
            for log in logs
            if log["event"]
            == "Tool approval classifier passed the call to the fallback"
        ]
        assert [(log["backend"], log["tool_name"]) for log in passed] == [
            ("openai_decisions", "run_command")
        ]
        assert [(a.backend, a.outcome, a.fallback) for a in attempts] == [
            (ToolApprovalBackendName.OPENAI_DECISIONS, ToolApprovalOutcome.ASK, False),
            (ToolApprovalBackendName.LLM, ToolApprovalOutcome(answer.value), True),
        ]

    @pytest.mark.asyncio
    async def test_a_deny_from_the_backend_stands(self):
        fallback = self._llm(result=self.ALLOW)
        classifier = ToolApprovalClassifier(
            FakeBackend(result=ToolApprovalReview(verdict=ToolApprovalVerdict.DENY)),
            fallback=fallback,
        )

        review = await classifier.classify(REQUEST)

        assert review == ToolApprovalReview(
            verdict=ToolApprovalVerdict.DENY,
            backend=ToolApprovalBackendName.OPENAI_DECISIONS,
        )
        assert fallback.configs == []

    @pytest.mark.asyncio
    async def test_no_verdict_from_the_fallback_after_an_ask_is_no_verdict(self):
        classifier = ToolApprovalClassifier(
            FakeBackend(result=self.ASK), fallback=self._llm()
        )

        assert await classifier.classify(REQUEST) is None

    @pytest.mark.asyncio
    async def test_without_a_fallback_the_backends_ask_stands(self):
        review = await ToolApprovalClassifier(FakeBackend(result=self.ASK)).classify(
            REQUEST
        )

        assert review == replace(
            self.ASK, backend=ToolApprovalBackendName.OPENAI_DECISIONS
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "primary",
        [
            pytest.param({}, id="no-verdict"),
            pytest.param({"error": RuntimeError("boom")}, id="error"),
            pytest.param({"error": GraphInterrupt()}, id="interrupt"),
        ],
    )
    async def test_the_fallback_reviews_when_the_backend_reaches_no_verdict(
        self, primary
    ):
        classifier = ToolApprovalClassifier(
            FakeBackend(**primary), fallback=self._llm(result=self.ALLOW)
        )

        review = await classifier.classify(REQUEST)

        assert review == replace(self.ALLOW, backend=ToolApprovalBackendName.LLM)

    @pytest.mark.asyncio
    async def test_the_fallback_gets_only_the_time_left(self):
        classifier = ToolApprovalClassifier(
            FakeBackend(delay=0.05, result=None),
            timeout_seconds=0.08,
            fallback=self._llm(delay=0.05, result=self.ALLOW),
        )

        with capture_logs() as logs:
            assert await classifier.classify(REQUEST) is None

        assert logs[-1]["event"] == (
            "Tool approval classifier timed out; falling back to human approval"
        )
        assert logs[-1]["backend"] == "llm"

    @pytest.mark.asyncio
    async def test_no_verdict_from_either_is_no_verdict(self):
        classifier = ToolApprovalClassifier(FakeBackend(), fallback=self._llm())

        assert await classifier.classify(REQUEST) is None

    @pytest.mark.asyncio
    async def test_a_timed_out_backend_leaves_no_time_for_the_fallback(self):
        fallback = self._llm(result=self.ALLOW)
        classifier = ToolApprovalClassifier(
            FakeBackend(delay=1), timeout_seconds=0.01, fallback=fallback
        )

        assert await classifier.classify(REQUEST) is None
        assert fallback.configs == []


class TestRecorder:
    """Every backend review is recorded, with how it ended, for telemetry."""

    def _classify(self, backend, fallback=None, **kwargs):
        attempts: list[ToolApprovalAttempt] = []
        classifier = ToolApprovalClassifier(
            backend, fallback=fallback, recorder=attempts.append, **kwargs
        )
        return classifier, attempts

    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict", list(ToolApprovalVerdict))
    async def test_records_the_verdict(self, verdict):
        classifier, attempts = self._classify(
            FakeBackend(result=ToolApprovalReview(verdict=verdict))
        )

        await classifier.classify(REQUEST)

        [attempt] = attempts
        assert attempt.tool_name == "run_command"
        assert attempt.backend == ToolApprovalBackendName.OPENAI_DECISIONS
        assert attempt.model == "openai_decisions_model"
        assert attempt.outcome == ToolApprovalOutcome(verdict.value)
        assert attempt.latency_ms >= 0
        assert attempt.fallback is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("backend", "outcome"),
        [
            (FakeBackend(), ToolApprovalOutcome.NO_VERDICT),
            (FakeBackend(error=RuntimeError("boom")), ToolApprovalOutcome.ERROR),
            (FakeBackend(error=GraphInterrupt()), ToolApprovalOutcome.INTERRUPTED),
        ],
    )
    async def test_records_why_there_was_no_verdict(self, backend, outcome):
        classifier, attempts = self._classify(backend)

        await classifier.classify(REQUEST)

        assert [attempt.outcome for attempt in attempts] == [outcome]

    @pytest.mark.asyncio
    async def test_records_a_timeout(self):
        classifier, attempts = self._classify(
            FakeBackend(delay=1), timeout_seconds=0.01
        )

        await classifier.classify(REQUEST)

        assert [attempt.outcome for attempt in attempts] == [
            ToolApprovalOutcome.TIMEOUT
        ]

    @pytest.mark.asyncio
    async def test_records_the_fallback_separately(self):
        classifier, attempts = self._classify(
            FakeBackend(),
            fallback=FakeBackend(
                name=ToolApprovalBackendName.LLM,
                result=ToolApprovalReview(verdict=ToolApprovalVerdict.ASK),
            ),
        )

        await classifier.classify(REQUEST)

        assert [(a.backend, a.outcome, a.fallback) for a in attempts] == [
            (
                ToolApprovalBackendName.OPENAI_DECISIONS,
                ToolApprovalOutcome.NO_VERDICT,
                False,
            ),
            (ToolApprovalBackendName.LLM, ToolApprovalOutcome.ASK, True),
        ]

    @pytest.mark.asyncio
    async def test_a_failing_recorder_never_changes_the_review(self):
        def _fail(_attempt):
            raise RuntimeError("boom")

        review = ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW)
        classifier = ToolApprovalClassifier(FakeBackend(result=review), recorder=_fail)

        assert (await classifier.classify(REQUEST)).verdict == ToolApprovalVerdict.ALLOW


class TestAlwaysAsk:
    FORCE_PUSH = ToolApprovalRequest(
        tool_name="run_command",
        tool_args_json='{"command": "git push --force-with-lease origin fix"}',
        calling_agent="developer",
    )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fallback", [False, True], ids=["backend", "fallback"])
    async def test_an_allow_on_an_always_ask_action_becomes_an_ask(self, fallback):
        allow = ToolApprovalReview(
            verdict=ToolApprovalVerdict.ALLOW, reason="fine", confidence=0.95
        )
        if fallback:
            classifier = ToolApprovalClassifier(
                FakeBackend(),
                fallback=FakeBackend(name=ToolApprovalBackendName.LLM, result=allow),
            )
            backend = ToolApprovalBackendName.LLM
        else:
            classifier = ToolApprovalClassifier(FakeBackend(result=allow))
            backend = ToolApprovalBackendName.OPENAI_DECISIONS

        with capture_logs() as logs:
            review = await classifier.classify(self.FORCE_PUSH)

        assert review == ToolApprovalReview(
            verdict=ToolApprovalVerdict.ASK,
            reason="Auto mode always asks before a force push.",
            confidence=0.95,
            backend=backend,
        )
        assert {
            "event": "Tool approval classifier allow turned into ask: auto mode always asks about this action",
            "tool_name": "run_command",
            "calling_agent": "developer",
            "backend": backend.value,
            "reason": "Auto mode always asks before a force push.",
            "log_level": "info",
        } in logs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "verdict", [ToolApprovalVerdict.ASK, ToolApprovalVerdict.DENY]
    )
    async def test_other_verdicts_on_an_always_ask_action_keep_the_backends_reason(
        self, verdict
    ):
        review = ToolApprovalReview(verdict=verdict, reason="the backend's reason")
        classifier = ToolApprovalClassifier(FakeBackend(result=review))

        result = await classifier.classify(self.FORCE_PUSH)

        assert result.verdict is not ToolApprovalVerdict.ALLOW
        assert result.reason == "the backend's reason"

    @pytest.mark.asyncio
    async def test_a_fallback_allow_after_the_backend_asked_still_asks(self):
        classifier = ToolApprovalClassifier(
            FakeBackend(result=ToolApprovalReview(verdict=ToolApprovalVerdict.ASK)),
            fallback=FakeBackend(
                name=ToolApprovalBackendName.LLM,
                result=ToolApprovalReview(verdict=ToolApprovalVerdict.ALLOW),
            ),
        )

        review = await classifier.classify(self.FORCE_PUSH)

        assert review == ToolApprovalReview(
            verdict=ToolApprovalVerdict.ASK,
            reason="Auto mode always asks before a force push.",
            backend=ToolApprovalBackendName.LLM,
        )

    @pytest.mark.asyncio
    async def test_no_verdict_on_an_always_ask_action_stays_no_verdict(self):
        assert (
            await ToolApprovalClassifier(FakeBackend()).classify(self.FORCE_PUSH)
            is None
        )
