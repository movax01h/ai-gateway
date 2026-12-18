import asyncio
import gc
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage
from structlog.testing import capture_logs

from ai_gateway.model_metadata import (
    ModelMetadata,
    ModelMetadataByTag,
    build_model_metadata_by_tag,
)
from ai_gateway.model_selection import ModelSelectionConfig
from duo_workflow_service import model_routing
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.model_routing import (
    CLASSIFIER_CONTEXT_CHARS,
    CLASSIFIER_MAX_CHARS,
    RoutingDecision,
    RoutingOutcome,
    resource_task_text,
    route_default_model,
    strip_html_comments,
    track_routing_decision,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.billing_events.service import LLMOperationType
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
    model_boundary_ctx,
)
from lib.feature_flags import FeatureFlag
from lib.feature_flags.context import current_feature_flag_context
from lib.internal_events.ai_context import AIContext
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.context import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum
from lib.jwt.model_boundary import parse_model_boundary


def _metadata(identifier: str) -> ModelMetadata:
    definition = ModelSelectionConfig.instance().get_model(identifier)
    return ModelMetadata(llm_definition=definition, name=identifier, provider="gitlab")


@pytest.fixture(name="routable_context")
def routable_context_fixture():
    large = _metadata("claude_sonnet_4_6_vertex")
    by_tag = ModelMetadataByTag(
        default=large,
        by_tag={
            "small": _metadata("claude_haiku_4_5_20251001_vertex"),
            "medium": _metadata("claude_sonnet_5_5_vertex"),
            "large": large,
        },
        feature_setting="duo_developer",
    )
    current_model_metadata_with_size_context.set(by_tag)
    current_model_metadata_context.set(large)
    yield by_tag
    current_model_metadata_with_size_context.set(None)
    current_model_metadata_context.set(None)


@pytest.fixture(name="clean_cancelling_calls", autouse=True)
def clean_cancelling_calls_fixture():
    """Start each test without cancelled calls left over by an earlier test in the same process."""
    model_routing._cancelling_calls.clear()
    yield
    model_routing._cancelling_calls.clear()


@pytest.fixture(name="flag_on")
def flag_on_fixture():
    token = current_feature_flag_context.set({"duo_developer_model_routing"})
    yield
    current_feature_flag_context.reset(token)


@pytest.fixture(name="request_logging")
def request_logging_fixture(request):
    """Allow request data in logs for the test when parametrized with True, through the real feature flag."""
    token = current_feature_flag_context.set(
        current_feature_flag_context.get()
        | ({FeatureFlag.EXPANDED_AI_LOGGING.value} if request.param else set())
    )
    yield request.param
    current_feature_flag_context.reset(token)


def _registry(ainvoke):
    registry = Mock()
    registry.get_on_behalf.return_value.ainvoke = ainvoke
    return registry


async def _slow(*_args, **_kwargs):
    await asyncio.sleep(1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
@pytest.mark.parametrize(
    ("ainvoke", "expected_tag"),
    [
        (AsyncMock(return_value=AIMessage(content="small")), "small"),
        (AsyncMock(return_value=AIMessage(content="Large.\nWhy")), "large"),
        (AsyncMock(side_effect=_slow), None),
        (AsyncMock(side_effect=RuntimeError("boom")), None),
    ],
)
async def test_route_default_model(
    monkeypatch, routable_context, ainvoke, expected_tag
):
    monkeypatch.setattr(model_routing, "CLASSIFIER_TIMEOUT_S", 0.01)

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), _registry(ainvoke)
    )

    tag = decision.tag if decision else None
    assert tag == expected_tag
    expected = routable_context.by_tag[tag] if tag else routable_context.default
    assert current_model_metadata_context.get() is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
@pytest.mark.parametrize(
    ("request_logging", "expected_reasoning"),
    [(True, "Needs a plan."), (False, None)],
    indirect=["request_logging"],
)
@pytest.mark.parametrize(
    ("response_metadata", "expected_stop_reason"),
    [
        ({"stop_reason": "end_turn"}, "end_turn"),
        ({"finish_reason": "stop"}, "stop"),
        ({"stopReason": "end_turn"}, "end_turn"),
        ({"finish_reason": "unheard_of"}, None),
        ({}, None),
    ],
)
async def test_logs_the_stop_reason_and_the_reasoning_when_allowed(
    routable_context,
    request_logging,
    expected_reasoning,
    response_metadata,
    expected_stop_reason,
):
    message = AIMessage(
        content="large\nNeeds a plan.", response_metadata=response_metadata
    )
    registry = _registry(AsyncMock(return_value=message))

    with capture_logs() as cap_logs:
        await route_default_model(
            "Add pagination", Mock(), None, None, Mock(), registry
        )

    classified = next(e for e in cap_logs if e["event"] == "Classified goal tier")
    assert classified["stop_reason"] == expected_stop_reason
    assert classified.get("reasoning") == expected_reasoning


@pytest.mark.asyncio
async def test_invoke_within_returns_the_result():
    async def answer():
        return "small"

    assert await model_routing._invoke_within(answer(), 1) == "small"


@pytest.mark.asyncio
async def test_a_slow_cancel_does_not_hold_up_the_timeout():
    release = asyncio.Event()
    finished = asyncio.Event()

    async def slow_to_cancel():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await release.wait()
            finished.set()
            raise

    started = asyncio.get_running_loop().time()
    with pytest.raises(asyncio.TimeoutError):
        await model_routing._invoke_within(slow_to_cancel(), 0.01)

    assert asyncio.get_running_loop().time() - started < 1
    assert not finished.is_set()
    assert len(model_routing._cancelling_calls) == 1

    release.set()
    await asyncio.sleep(0.01)
    assert finished.is_set()
    assert not model_routing._cancelling_calls


@pytest.mark.asyncio
async def test_a_cancelled_caller_cancels_the_call():
    cancelled = asyncio.Event()

    async def call():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.ensure_future(model_routing._invoke_within(call(), 10))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled.is_set()


async def _fails_while_cancelling():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        raise RuntimeError("boom") from None


@pytest_asyncio.fixture(name="unretrieved_errors")
async def unretrieved_errors_fixture():
    """Contexts of the errors asyncio reported when a failed task was dropped without reading its exception."""
    reported: list[dict] = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    yield reported
    loop.set_exception_handler(previous)


async def _let_the_unwind_finish():
    await asyncio.sleep(0.01)
    # asyncio reports an unretrieved exception when the failed task is garbage collected.
    gc.collect()


@pytest.mark.asyncio
async def test_a_failing_call_after_the_caller_is_cancelled_is_retrieved(
    unretrieved_errors,
):
    task = asyncio.ensure_future(
        model_routing._invoke_within(_fails_while_cancelling(), 10)
    )
    await asyncio.sleep(0.01)

    with capture_logs() as cap_logs:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _let_the_unwind_finish()

    assert not unretrieved_errors
    assert not model_routing._cancelling_calls
    assert [(e["event"], e["error"]) for e in cap_logs] == [
        ("Cancelled classifier call failed while unwinding", "boom")
    ]


@pytest.mark.asyncio
async def test_a_failing_call_after_the_timeout_is_retrieved_and_logged(
    unretrieved_errors,
):
    with capture_logs() as cap_logs:
        with pytest.raises(asyncio.TimeoutError):
            await model_routing._invoke_within(_fails_while_cancelling(), 0.01)
        await _let_the_unwind_finish()

    assert not unretrieved_errors
    assert not model_routing._cancelling_calls
    assert [(e["event"], e["error"]) for e in cap_logs] == [
        ("Cancelled classifier call failed while unwinding", "boom")
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_medium_answer_routes_to_the_medium_tier(routable_context):
    registry = _registry(AsyncMock(return_value=AIMessage(content="medium")))

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), registry
    )

    assert decision == RoutingDecision(
        feature_setting="duo_developer",
        tag="medium",
        matched_keywords=[],
        outcome=RoutingOutcome.ROUTED,
        gitlab_identifier="claude_sonnet_5_5_vertex",
        classifier_identifier="claude_haiku_4_5_20251001_vertex",
    )
    assert current_model_metadata_context.get() is routable_context.by_tag["medium"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
async def test_a_long_goal_is_capped_before_the_keyword_hint():
    prompt = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="small")))
    registry = Mock(get_on_behalf=Mock(return_value=prompt))
    goal = "x" * CLASSIFIER_MAX_CHARS + " fix the typo"

    await route_default_model(goal, Mock(), None, None, Mock(), registry)

    inputs = prompt.ainvoke.call_args.args[0]
    assert len(inputs["goal"]) == CLASSIFIER_MAX_CHARS
    assert inputs["hint_tag"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
async def test_the_classifier_call_is_a_decision_operation():
    # The classifier decides which model serves the request, so it is a decision call.
    ainvoke = AsyncMock(return_value=AIMessage(content="small"))

    await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), _registry(ainvoke)
    )

    assert ainvoke.call_args.kwargs["operation_type"] == LLMOperationType.DECISION


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
@pytest.mark.parametrize(
    ("goal", "hint_tag", "hint_keyword", "matched_keywords"),
    [
        ("Fix the typo in the README", "small", "typo", ["typo", "readme"]),
        ("Add pagination", None, None, []),
    ],
)
async def test_keywords_are_a_hint_to_the_classifier(
    routable_context, goal, hint_tag, hint_keyword, matched_keywords
):
    ainvoke = AsyncMock(return_value=AIMessage(content="large"))

    with capture_logs() as cap_logs:
        decision = await route_default_model(
            goal, Mock(), None, None, Mock(), _registry(ainvoke)
        )

    assert decision == RoutingDecision(
        feature_setting="duo_developer",
        tag="large",
        matched_keywords=matched_keywords,
        outcome=RoutingOutcome.ROUTED,
        gitlab_identifier="claude_sonnet_4_6_vertex",
        classifier_identifier="claude_haiku_4_5_20251001_vertex",
    )
    inputs = ainvoke.call_args.args[0]
    assert (inputs["hint_tag"], inputs["hint_keyword"]) == (hint_tag, hint_keyword)
    classified = next(e for e in cap_logs if e["event"] == "Classified goal tier")
    assert classified["hint_keyword"] == hint_keyword
    assert classified["from_model"] == "claude_sonnet_4_6_vertex"


@pytest.mark.asyncio
async def test_flag_off_skips_the_classifier(routable_context):
    registry = _registry(AsyncMock())

    assert (
        await route_default_model("Fix the typo", Mock(), None, None, Mock(), registry)
        is None
    )
    assert not registry.get_on_behalf.called
    assert current_model_metadata_with_size_context.get() is routable_context


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_pinned_model_is_never_routed(routable_context):
    pinned = routable_context.model_copy(update={"feature_setting": None})
    current_model_metadata_with_size_context.set(pinned)
    registry = _registry(AsyncMock())

    assert (
        await route_default_model("Fix the typo", Mock(), None, None, Mock(), registry)
        is None
    )
    assert not registry.get_on_behalf.called
    assert current_model_metadata_with_size_context.get() is pinned


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_no_small_tag_skips_the_classifier(routable_context):
    without_small = routable_context.model_copy(
        update={"by_tag": {"large": routable_context.default}}
    )
    current_model_metadata_with_size_context.set(without_small)
    registry = _registry(AsyncMock())

    assert (
        await route_default_model("Fix the typo", Mock(), None, None, Mock(), registry)
        is None
    )
    assert not registry.get_on_behalf.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("envelope", "expected"),
    [
        ({"resource_type": "work_item", "resource_id": "7"}, "Fix typo\n\nIn README"),
        ({"resource_type": "pipeline", "resource_id": "7"}, ""),
        ({"resource_type": "work_item", "resource_id": "../../users"}, ""),
        ({"resource_type": "work_item", "resource_id": "²"}, ""),
        ({"resource_type": "work_item", "resource_id": "７"}, ""),
    ],
)
async def test_resource_task_text(envelope, expected):
    client = Mock()
    client.aget = AsyncMock(
        return_value=GitLabHttpResponse(
            200, json.dumps({"title": "Fix typo", "description": "In README"})
        )
    )
    context = [
        AdditionalContext(
            category="agent_platform_resource_context", content=json.dumps(envelope)
        )
    ]

    assert await resource_task_text(client, {"id": 3}, context) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fix the typo", "Fix the typo"),
        ("<!-- Describe the bug -->Fix the typo<!-- Add labels -->", "Fix the typo"),
        ("Fix the typo<!-- never closed", "Fix the typo"),
        ("<!--" * 100_000 + "-->Fix the typo", "Fix the typo"),
    ],
)
def test_strip_html_comments(text, expected):
    assert strip_html_comments(text) == expected


@pytest.mark.asyncio
async def test_resource_task_text_drops_template_comments():
    description = (
        "<!-- Describe the problem and how to reproduce it. -->" * 100 + "In README"
    )
    client = Mock()
    client.aget = AsyncMock(
        return_value=GitLabHttpResponse(
            200, json.dumps({"title": "Fix typo", "description": description})
        )
    )
    context = [
        AdditionalContext(
            category="agent_platform_resource_context",
            content=json.dumps({"resource_type": "work_item", "resource_id": "7"}),
        )
    ]

    assert (
        await resource_task_text(client, {"id": 3}, context) == "Fix typo\n\nIn README"
    )


@pytest.mark.asyncio
async def test_resource_task_text_when_the_request_fails():
    client = Mock()
    client.aget = AsyncMock(return_value=GitLabHttpResponse(404, "{}"))
    context = [
        AdditionalContext(
            category="agent_platform_resource_context",
            content=json.dumps({"resource_type": "work_item", "resource_id": "7"}),
        )
    ]

    assert await resource_task_text(client, {"id": 3}, context) == ""


COMMENT = '<message id="9" author="@dev">\n@duo-developer fix the typo in the README\n</message>'
RESOURCE = "Fix scheduler deadlock\n\nA concurrency fix"


def _triggered_context(event_type, resource_type="merge_request", conversation=COMMENT):
    """The envelopes Rails sends for a session triggered on an issue or merge request."""
    context = [
        AdditionalContext(
            category="agent_platform_resource_context",
            content=json.dumps({"resource_type": resource_type, "resource_id": "7"}),
        )
    ]
    if event_type:
        trigger = {"event_type": event_type, "triggering_conversation": conversation}
        context.append(
            AdditionalContext(
                category="agent_platform_trigger_context",
                content=json.dumps({k: v for k, v in trigger.items() if v}),
            )
        )
    return context


async def _route_triggered(answer, context, goal="the goal", resource=RESOURCE):
    client = Mock()
    title, description = resource.split("\n\n")
    client.aget = AsyncMock(
        return_value=GitLabHttpResponse(
            200, json.dumps({"title": title, "description": description})
        )
    )
    ainvoke = AsyncMock(return_value=AIMessage(content=answer))
    decision = await route_default_model(
        goal, client, {"id": 3}, context, Mock(), _registry(ainvoke)
    )
    return decision, ainvoke.call_args.args[0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
async def test_a_mention_is_classified_by_its_comment_with_the_resource_as_context():
    decision, inputs = await _route_triggered("large", _triggered_context("mention"))

    assert (inputs["goal"], inputs["context"]) == (COMMENT, RESOURCE)
    assert (inputs["hint_tag"], inputs["hint_keyword"]) == ("small", "typo")
    assert decision.tag == "large"


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize("event_type", ["assign", None])
async def test_other_triggers_are_classified_by_the_goal_with_the_resource_as_context(
    event_type,
):
    with capture_logs() as cap_logs:
        _, inputs = await _route_triggered("large", _triggered_context(event_type))

    assert (inputs["goal"], inputs["context"]) == ("the goal", RESOURCE)
    assert "Ignoring malformed trigger context" not in [e["event"] for e in cap_logs]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize(
    ("event_type", "trigger_event"),
    [
        ("mention", "mention"),
        ("assign", "assign"),
        (None, None),
        ("not an event name", None),
    ],
)
async def test_the_decision_records_the_trigger_event(event_type, trigger_event):
    decision, _ = await _route_triggered("large", _triggered_context(event_type))

    assert decision.trigger_event == trigger_event


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize(
    ("goal", "hint"),
    [
        # "typo" is only in the merge request text, which the goal didn't ask about.
        ("Resolve the merge conflicts in this merge request", (None, None)),
        ("Fix the typo this merge request introduced", ("small", "typo")),
    ],
)
async def test_other_triggers_take_the_keyword_hint_from_the_goal_alone(goal, hint):
    _, inputs = await _route_triggered(
        "medium",
        _triggered_context("assign"),
        goal,
        resource="Fix the typo in the README\n\nA one-word fix",
    )

    assert (inputs["hint_tag"], inputs["hint_keyword"]) == hint


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
async def test_the_classifier_log_line_records_the_input_lengths():
    with capture_logs() as cap_logs:
        await _route_triggered("large", _triggered_context("assign"))

    classified = next(e for e in cap_logs if e["event"] == "Classified goal tier")
    assert (classified["request_chars"], classified["resource_chars"]) == (
        len("the goal"),
        len(RESOURCE),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize(
    ("goal_chars", "expected_goal_chars", "expected_context_chars", "expected_hint"),
    [
        # A long goal, such as one with an inlined Workplan, leaves room for the context.
        # The keyword at its end is cut, so it gives no hint.
        (
            10_000,
            CLASSIFIER_MAX_CHARS - CLASSIFIER_CONTEXT_CHARS,
            CLASSIFIER_CONTEXT_CHARS,
            None,
        ),
        # A short goal leaves the rest to the context and keeps its keyword.
        (1000, 1000, CLASSIFIER_MAX_CHARS - 1000, "small"),
    ],
)
async def test_other_triggers_split_the_cap_between_goal_and_context(
    goal_chars, expected_goal_chars, expected_context_chars, expected_hint
):
    goal = "x" * (goal_chars - len(" fix the typo")) + " fix the typo"

    _, inputs = await _route_triggered(
        "small", _triggered_context("assign"), goal, resource="Title\n\n" + "y" * 10_000
    )

    assert inputs["goal"] == goal[:expected_goal_chars]
    assert len(inputs["context"]) == expected_context_chars
    assert inputs["hint_tag"] == expected_hint


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '"mention"',
        json.dumps({"event_type": "mention", "triggering_conversation": 123}),
    ],
)
async def test_a_malformed_trigger_context_is_classified_by_the_goal(content):
    context = _triggered_context(None) + [
        AdditionalContext(category="agent_platform_trigger_context", content=content)
    ]

    with capture_logs() as cap_logs:
        decision, inputs = await _route_triggered("large", context)

    assert (inputs["goal"], inputs["context"]) == ("the goal", RESOURCE)
    assert decision.tag == "large"
    assert any(
        log["event"] == "Ignoring malformed trigger context"
        and log["log_level"] == "debug"
        and log["error_type"] == "ValidationError"
        for log in cap_logs
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on", "routable_context")
@pytest.mark.parametrize(
    ("conversation", "goal"),
    [
        ("earlier message " * 1000 + COMMENT, "the goal"),
        (None, "<gitlab_context>how to answer</gitlab_context>" + COMMENT),
    ],
)
async def test_a_mention_keeps_the_end_of_the_discussion(conversation, goal):
    _, inputs = await _route_triggered(
        "large", _triggered_context("mention", conversation=conversation), goal
    )

    assert inputs["goal"].endswith(COMMENT)
    assert inputs["context"] == RESOURCE
    assert len(inputs["goal"]) + len(inputs["context"]) <= CLASSIFIER_MAX_CHARS


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_classifier_tag_pins_the_routing_model(routable_context):
    classifier = _metadata("claude_haiku_4_5_20251001")
    routable_context.by_tag["classifier"] = classifier
    registry = _registry(AsyncMock(return_value=AIMessage(content="small")))

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), registry
    )

    assert registry.get_on_behalf.call_args.kwargs["model_metadata"] is classifier
    assert decision.classifier_identifier == "claude_haiku_4_5_20251001"


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_tag_without_a_model_falls_back_to_default(routable_context):
    without_large = routable_context.model_copy(
        update={"by_tag": {"small": routable_context.by_tag["small"]}}
    )
    current_model_metadata_with_size_context.set(without_large)
    registry = _registry(AsyncMock(return_value=AIMessage(content="large")))

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), registry
    )

    assert decision.outcome == RoutingOutcome.FALLBACK_DEFAULT
    assert decision.gitlab_identifier == "claude_sonnet_4_6_vertex"
    assert current_model_metadata_with_size_context.get() is without_large


@pytest.fixture(name="duo_developer_under_boundary")
def duo_developer_under_boundary_fixture():
    """Set a boundary that blocks the given base models, then build duo_developer's models as the interceptor does."""

    def build(models: list[str]) -> ModelMetadataByTag:
        model_boundary_ctx.set(
            parse_model_boundary(
                {
                    "v": 1,
                    "gitlab_hosted_models_allowed": True,
                    "self_hosted_models_allowed": True,
                    "levels": [
                        {"set_by": "acme", "policy_version": 7, "models": models}
                    ],
                }
            )
        )
        by_tag = ModelMetadataByTag(
            default=_metadata("claude_sonnet_5_5_vertex"),
            by_tag=build_model_metadata_by_tag("duo_developer"),
            feature_setting="duo_developer",
        )
        current_model_metadata_with_size_context.set(by_tag)
        current_model_metadata_context.set(by_tag.default)
        return by_tag

    yield build
    current_model_metadata_with_size_context.set(None)
    current_model_metadata_context.set(None)
    model_boundary_ctx.set(None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_a_large_answer_runs_an_allowed_large_model_when_one_is_blocked(
    duo_developer_under_boundary,
):
    def pick_kimi_if_offered(candidates):
        return (
            "kimi_k3_1_pro_fireworks"
            if "kimi_k3_1_pro_fireworks" in candidates
            else candidates[0]
        )

    with patch("ai_gateway.model_metadata.random.choice", pick_kimi_if_offered):
        duo_developer_under_boundary(["kimi_k3_1_pro"])
    registry = _registry(AsyncMock(return_value=AIMessage(content="large")))

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), registry
    )

    assert decision.outcome == RoutingOutcome.ROUTED
    assert decision.gitlab_identifier in {"claude_opus_5_5", "gemini_4_neon_vertex"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_a_large_answer_keeps_the_default_when_every_large_model_is_blocked(
    duo_developer_under_boundary,
):
    # The pick stands when the boundary allows none. Claude Opus 5.5, because the test config has no Fireworks
    # endpoint for Kimi's metadata.
    with patch(
        "ai_gateway.model_metadata.random.choice", lambda candidates: candidates[0]
    ):
        by_tag = duo_developer_under_boundary(
            ["claude_opus_5_5", "kimi_k3_1_pro", "gemini_4_neon"]
        )
    assert by_tag.by_tag["large"].llm_definition.gitlab_identifier == "claude_opus_5_5"
    registry = _registry(AsyncMock(return_value=AIMessage(content="large")))

    decision = await route_default_model(
        "Add pagination", Mock(), None, None, Mock(), registry
    )

    assert decision.outcome == RoutingOutcome.FALLBACK_DEFAULT
    assert decision.gitlab_identifier == "claude_sonnet_5_5_vertex"
    assert current_model_metadata_context.get() is by_tag.default


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
@pytest.mark.parametrize("answer", ["acme", "password=hunter2"])
async def test_answer_outside_the_policy_has_no_decision(routable_context, answer):
    registry = _registry(AsyncMock(return_value=AIMessage(content=answer)))

    assert (
        await route_default_model(
            "Add pagination", Mock(), None, None, Mock(), registry
        )
        is None
    )
    assert current_model_metadata_with_size_context.get() is routable_context


@pytest.mark.asyncio
@pytest.mark.usefixtures("flag_on")
async def test_decision_carries_no_text_from_the_task(routable_context):
    # The task is user content; only policy values may reach the log and event.
    task = (
        "Acme Corp: refactor the migration, fix the typo in the README "
        "and drop password=hunter2 from security.md"
    )
    registry = _registry(AsyncMock(return_value=AIMessage(content="large")))
    policy = ModelSelectionConfig.instance().get_resolved_unit_primitive_config_map()[
        "duo_developer"
    ]
    keywords = {k for entry in policy.models_for_tags.values() for k in entry.keywords}

    decision = await route_default_model(task, Mock(), None, None, Mock(), registry)

    assert decision.matched_keywords
    assert set(decision.matched_keywords) <= keywords
    dumped = decision.model_dump_json().lower()
    for fragment in ("acme", "hunter2", "password", "security.md"):
        assert fragment not in dumped


@pytest.mark.parametrize(
    ("outcome", "log_level", "log_event"),
    [
        (RoutingOutcome.ROUTED, "info", "Routed model by goal"),
        (
            RoutingOutcome.FALLBACK_DEFAULT,
            "warning",
            "Routing tag has no resolvable model; keeping the default",
        ),
    ],
)
@pytest.mark.parametrize(
    ("source_type", "tracked_source_type"),
    [
        ("flow_trigger", "flow_trigger"),
        ("not an enum name", None),
    ],
)
def test_track_routing_decision_emits_one_log_line_and_one_event(
    outcome, log_level, log_event, source_type, tracked_source_type
):
    decision = RoutingDecision(
        feature_setting="duo_developer",
        tag="small",
        matched_keywords=["typo", "readme"],
        outcome=outcome,
        gitlab_identifier="claude_haiku_4_5_20251001_vertex",
        classifier_identifier="claude_haiku_4_5_20251001_vertex",
        trigger_event="mention",
    )
    extra = {
        "source": tracked_source_type,
        "feature_setting": "duo_developer",
        "matched_keywords": ["typo", "readme"],
        "gitlab_identifier": "claude_haiku_4_5_20251001_vertex",
        "classifier_identifier": "claude_haiku_4_5_20251001_vertex",
        "trigger_event": "mention",
    }
    internal_event_client = Mock(spec=InternalEventsClient)

    with capture_logs() as cap_logs:
        track_routing_decision(
            decision, "123", internal_event_client, source_type=source_type
        )

    assert cap_logs == [
        {
            "event": log_event,
            "log_level": log_level,
            "workflow_id": "123",
            "tag": "small",
            "outcome": outcome.value,
            **extra,
        }
    ]
    internal_event_client.track_event.assert_called_once_with(
        event_name=EventEnum.WORKFLOW_MODEL_ROUTING_DECISION.value,
        additional_properties=InternalEventAdditionalProperties(
            label="small",
            property=outcome.value,
            value=123,
            **extra,
        ),
        category="duo_workflow_service.model_routing",
        ai_context=AIContext(workflow_id="123"),
    )


def test_tracking_error_does_not_raise_and_logs():
    decision = RoutingDecision(
        feature_setting="duo_developer",
        tag="small",
        matched_keywords=["typo"],
        outcome=RoutingOutcome.ROUTED,
        gitlab_identifier="claude_haiku_4_5_20251001_vertex",
        classifier_identifier="claude_haiku_4_5_20251001_vertex",
    )
    internal_event_client = Mock(spec=InternalEventsClient)
    internal_event_client.track_event.side_effect = RuntimeError("boom")

    with capture_logs() as cap_logs:
        track_routing_decision(decision, "123", internal_event_client, source_type=None)

    failure_log = next(
        entry
        for entry in cap_logs
        if entry["event"] == "Model routing telemetry failed"
    )
    assert failure_log["log_level"] == "warning"
    assert failure_log["exc_info"] is True
