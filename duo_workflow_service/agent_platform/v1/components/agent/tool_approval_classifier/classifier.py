"""Run a classifier backend on one pending tool call, failing closed."""

import asyncio
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Callable, Mapping, Optional, Protocol

import structlog.stdlib
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import set_config_context
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphBubbleUp

from duo_workflow_service.agent_platform.constants import TOOL_APPROVAL_REVIEW_TAG
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.always_ask import (
    always_ask_reason,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.types import (
    ToolApprovalBackendName,
    ToolApprovalRequest,
    ToolApprovalReview,
    ToolApprovalVerdict,
)

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "REVIEW_RUN_NAME",
    "ToolApprovalAttempt",
    "ToolApprovalBackend",
    "ToolApprovalClassifier",
    "ToolApprovalOutcome",
    "ToolApprovalRecorder",
]

log = structlog.stdlib.get_logger(__name__)

# Wall-clock bound on one review, including every model and tool call the backend makes. A placeholder, set to the
# 30s ceiling from #3673, until #3677 measures p50/p99 latency per backend, so #3674 can set one per backend.
DEFAULT_TIMEOUT_SECONDS = 30.0

# The review's run name in traces, so a review can be found under the calling node, with the call in its metadata.
REVIEW_RUN_NAME = "tool_approval_review"


class ToolApprovalOutcome(StrEnum):
    """How one backend's review of one call ended: a verdict, or why there was none."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"
    NO_VERDICT = "no_verdict"
    TIMEOUT = "timeout"
    ERROR = "error"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class ToolApprovalAttempt:
    """One backend's review of one call, for telemetry. Holds no arguments, messages, or reasons.

    Args:
        tool_name: The reviewed call's tool.
        backend: The backend that reviewed it.
        model: The backend's model, by GitLab identifier, when known.
        outcome: How the review ended.
        latency_ms: How long the review took.
        fallback: Whether the backend reviewed as the fallback.
    """

    tool_name: str
    backend: ToolApprovalBackendName
    model: Optional[str]
    outcome: ToolApprovalOutcome
    latency_ms: int
    fallback: bool


# Called after every backend review. It must not raise; ToolApprovalClassifier logs and drops an error anyway.
ToolApprovalRecorder = Callable[[ToolApprovalAttempt], None]


class ToolApprovalBackend(Protocol):
    """One way of reviewing a pending tool call, such as a decision model or an LLM reviewer.

    A backend must:

    - Pass the ``config`` it's given to every model and runnable call, so the review nests under the calling node's
        trace. ``ToolApprovalClassifier`` also runs it with that config as LangChain's context config, so a call that
        drops it still isn't streamed to the client.
    - Compile any graph it runs without a checkpointer, so it never writes into the flow's own thread.
    - Never call ``interrupt()``.
    - Let ``asyncio.CancelledError`` propagate.
    """

    @property
    def name(self) -> ToolApprovalBackendName: ...

    @property
    def model(self) -> Optional[str]:
        """The model the backend reviews with, by GitLab identifier, when known."""

    async def review(
        self, request: ToolApprovalRequest, config: RunnableConfig
    ) -> Optional[ToolApprovalReview]:
        """Review one pending call.

        Returns ``None`` when the backend reached no verdict, for example an unparsable answer or a refusal. It may
        raise; ``ToolApprovalClassifier`` turns any error into no verdict.
        """


class ToolApprovalClassifier:
    """Reviews pending tool calls with a backend, and a fallback backend, bounded by a timeout.

    It fails closed: a timeout, an error, an interrupt raised inside a backend's own run, or no verdict all mean no
    verdict, which means the human decides, as without the classifier. It never turns a failure into ``allow``. When the
    backend reaches no verdict, the fallback backend gets the time that's left. With a fallback, the backend's ``ask``
    also goes to the fallback, whose verdict stands; its ``allow`` and ``deny`` stand. An ``allow`` on an action auto
    mode always asks about, such as a force push (see ``always_ask``), becomes an ``ask``.

    Args:
        backend: The backend to review with.
        timeout_seconds: Wall-clock bound on one review, fallback included.
        fallback: The backend to review with when ``backend`` reaches no verdict or answers ``ask``.
        recorder: Called with each backend review, for telemetry.
    """

    def __init__(
        self,
        backend: ToolApprovalBackend,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        fallback: Optional[ToolApprovalBackend] = None,
        recorder: Optional[ToolApprovalRecorder] = None,
    ):
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        if fallback is not None and fallback.name == backend.name:
            raise ValueError(
                f"the fallback backend repeats the backend ({backend.name})"
            )
        self._backend = backend
        self._fallback = fallback
        self._timeout_seconds = timeout_seconds
        self._recorder = recorder

    @property
    def backend_name(self) -> ToolApprovalBackendName:
        return self._backend.name

    @property
    def fallback_name(self) -> Optional[ToolApprovalBackendName]:
        return self._fallback.name if self._fallback else None

    async def classify(
        self,
        request: ToolApprovalRequest,
        config: Optional[RunnableConfig] = None,
    ) -> Optional[ToolApprovalReview]:
        """Review one pending call.

        Args:
            request: What the backend sees of the call.
            config: The calling node's config, forwarded so the review nests under its trace, as a run named
                ``REVIEW_RUN_NAME`` with the call in its metadata. The review's own model output is never streamed to
                the client.

        Returns:
            The review, with the backend that reached it, or ``None`` when the human should decide.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_seconds
        backends = [self._backend] + ([self._fallback] if self._fallback else [])

        for backend in backends:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            started = time.monotonic()
            review, outcome = await self._review(backend, request, config, remaining)
            self._record(
                ToolApprovalAttempt(
                    tool_name=request.tool_name,
                    backend=backend.name,
                    model=backend.model,
                    outcome=outcome,
                    latency_ms=round((time.monotonic() - started) * 1000),
                    fallback=backend is not self._backend,
                )
            )
            if review is None:
                continue
            if (
                review.verdict is ToolApprovalVerdict.ASK
                and backend is not backends[-1]
            ):
                # An earlier backend gives no reason, so its ask would reach the user unexplained; the fallback reviews
                # the call instead and asks with its reason if it must. Its deny stands: the fallback never overrides
                # a deny with an allow.
                log.info(
                    "Tool approval classifier passed the call to the fallback",
                    tool_name=request.tool_name,
                    calling_agent=request.calling_agent,
                    backend=backend.name.value,
                    verdict=review.verdict.value,
                )
                continue
            return _apply_always_ask(review, request)

        return None

    async def _review(
        self,
        backend: ToolApprovalBackend,
        request: ToolApprovalRequest,
        config: Optional[RunnableConfig],
        timeout: float,
    ) -> tuple[Optional[ToolApprovalReview], ToolApprovalOutcome]:
        log_context = {
            "tool_name": request.tool_name,
            "calling_agent": request.calling_agent,
            "backend": backend.name.value,
        }

        backend_config = _backend_config(config, log_context)
        try:
            # Without this, a model call that drops ``config`` inherits the calling node's context config and streams.
            with set_config_context(backend_config) as context:
                review = await asyncio.wait_for(
                    asyncio.create_task(
                        backend.review(request, backend_config), context=context
                    ),
                    timeout=timeout,
                )
        except asyncio.TimeoutError:
            log.warning(
                "Tool approval classifier timed out; falling back to human approval",
                timeout_seconds=self._timeout_seconds,
                **log_context,
            )
            return None, ToolApprovalOutcome.TIMEOUT
        except GraphBubbleUp:
            # The backend's own run paused or redirected, for example on an approval for one of its own tools. It must
            # not be resumed: on resume, LangGraph reruns a node from the top, so if ``classify`` shared a node with the
            # human approval ``interrupt()``, the backend's own ``interrupt()`` would receive the human's answer.
            log.warning(
                "Tool approval classifier paused or redirected inside its own run; falling back to human approval",
                **log_context,
            )
            return None, ToolApprovalOutcome.INTERRUPTED
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception(
                "Tool approval classifier failed; falling back to human approval",
                **log_context,
            )
            return None, ToolApprovalOutcome.ERROR

        if review is None:
            log.info(
                "Tool approval classifier reached no verdict; falling back to human approval",
                **log_context,
            )
            return None, ToolApprovalOutcome.NO_VERDICT

        if not isinstance(review, ToolApprovalReview):
            log.warning(
                "Tool approval classifier returned an invalid review; falling back to human approval",
                review_type=type(review).__name__,
                **log_context,
            )
            return None, ToolApprovalOutcome.ERROR

        log.info(
            "Tool approval classifier verdict",
            verdict=review.verdict.value,
            confidence=review.confidence,
            **log_context,
        )
        return replace(review, backend=backend.name), _VERDICT_OUTCOMES[review.verdict]

    def _record(self, attempt: ToolApprovalAttempt) -> None:
        if self._recorder is None:
            return
        try:
            self._recorder(attempt)
        except Exception:  # pylint: disable=broad-exception-caught
            log.warning(
                "Failed to record a tool approval classifier review", exc_info=True
            )


def _apply_always_ask(
    review: ToolApprovalReview, request: ToolApprovalRequest
) -> ToolApprovalReview:
    """Turn an ``allow`` into an ``ask`` when the call is one auto mode always asks about.

    Other verdicts stay.
    """
    if review.verdict != ToolApprovalVerdict.ALLOW:
        return review
    reason = always_ask_reason(request)
    if reason is None:
        return review
    log.info(
        "Tool approval classifier allow turned into ask: auto mode always asks about this action",
        tool_name=request.tool_name,
        calling_agent=request.calling_agent,
        backend=review.backend.value if review.backend else None,
        reason=reason,
    )
    return replace(review, verdict=ToolApprovalVerdict.ASK, reason=reason)


_VERDICT_OUTCOMES = {
    ToolApprovalVerdict.ALLOW: ToolApprovalOutcome.ALLOW,
    ToolApprovalVerdict.ASK: ToolApprovalOutcome.ASK,
    ToolApprovalVerdict.DENY: ToolApprovalOutcome.DENY,
}


def _backend_config(
    config: Optional[RunnableConfig], log_context: Mapping[str, object]
) -> RunnableConfig:
    """Forward ``config`` for the backend's run.

    It's named ``REVIEW_RUN_NAME`` and carries the call in its metadata, so a wrong verdict can be found and debugged
    in the trace. Its tags, which every run inside it inherits:

    - ``TAG_NOSTREAM``, so the review's tokens aren't streamed as the calling agent's.
    - ``TOOL_APPROVAL_REVIEW_TAG``, so callback handlers can tell the review's runs from the calling agent's.
    """
    merged: RunnableConfig = {**(config or {})}
    tags = list(merged.get("tags") or [])
    for tag in (TAG_NOSTREAM, TOOL_APPROVAL_REVIEW_TAG):
        if tag not in tags:
            tags.append(tag)
    merged["tags"] = tags
    merged["run_name"] = REVIEW_RUN_NAME
    merged["metadata"] = {
        **(merged.get("metadata") or {}),
        **{f"tool_approval_{key}": value for key, value in log_context.items()},
    }
    return merged
