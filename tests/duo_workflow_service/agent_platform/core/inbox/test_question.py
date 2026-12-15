import base64
import operator
from typing import Annotated, Any, Optional, TypedDict
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Interrupt, Send, interrupt
from pydantic import ValidationError

from duo_workflow_service.agent_platform.core.inbox import (
    Answer,
    Claimant,
    InboundMessage,
    InvalidInput,
    Message,
    Question,
    Reply,
    RunInbox,
    TaskId,
    TextPart,
    User,
    answer_or_pause,
    answers_to,
    has_steps_left,
    uses_inbox,
    waiting_questions,
)
from duo_workflow_service.agent_platform.core.inbox import question as question_module
from duo_workflow_service.checkpointer.utils.serializer import CheckpointSerializer
from tests.duo_workflow_service.checkpointer.in_memory_rails import (
    GraphQLTipRails,
    InMemoryRails,
    gitlab_savers,
)

APPROVAL_A = Question(in_reply_to="ai-a", asker="supervisor/dev#1")
APPROVAL_B = Question(in_reply_to="ai-b", asker="supervisor/dev#2")
INPUT = Question(in_reply_to="question-1", asker="ask")


def _answered(answers: tuple[Answer, ...] | InvalidInput) -> list[tuple]:
    assert not isinstance(answers, InvalidInput), answers
    return [
        (
            answer.in_reply_to,
            answer.decision.choice if answer.decision else None,
            answer.text,
        )
        for answer in answers
    ]


class TestQuestion:
    def test_a_question_needs_an_id_for_its_answer_to_name(self):
        with pytest.raises(ValidationError):
            Question(in_reply_to="")

    def test_a_paused_question_fits_in_one_write_gitlab_stores(self):
        # GitLab keeps at most 1 KB for one write of a paused task, counted on its base64 text.
        question = Question(
            in_reply_to=f"lc_run--{uuid4()}-0",
            asker="supervisor/reviewer#toolu_01A09q90qw90lq917835lq9/helper#toolu_01B19r81rx81mr826944mr8",
        )

        _, stored = CheckpointSerializer().dumps_typed(
            (Interrupt(value=question.model_dump(mode="json"), id=uuid4().hex),)
        )

        assert len(base64.b64encode(stored)) <= 1024


class TestAnswersTo:
    @pytest.mark.parametrize(
        ("reply", "waiting", "expected"),
        [
            (Reply(choice="approve"), [APPROVAL_A], [("ai-a", "approve", "")]),
            (Reply(choice="reject"), [APPROVAL_A], [("ai-a", "reject", "")]),
            # Blank feedback is no feedback, so the decline still goes through.
            (Reply(choice="reject", text="  "), [APPROVAL_A], [("ai-a", "reject", "")]),
            (
                Reply(choice="reject", text="Not that file"),
                [APPROVAL_A, APPROVAL_B],
                [
                    ("ai-a", "reject", "Not that file"),
                    ("ai-b", "reject", "Not that file"),
                ],
            ),
            (
                Reply(text="Wait"),
                [APPROVAL_A, INPUT],
                [("ai-a", None, "Wait"), ("question-1", None, "Wait")],
            ),
            (
                Reply(choice="approve", in_reply_to="ai-b"),
                [APPROVAL_A, APPROVAL_B],
                [("ai-b", "approve", "")],
            ),
            (
                Reply(choice="approve", text="ignored on an approval"),
                [APPROVAL_A],
                [("ai-a", "approve", "")],
            ),
            (
                Reply(choice="reject"),
                [APPROVAL_A, INPUT],
                [("ai-a", "reject", ""), ("question-1", "reject", "")],
            ),
            (
                Reply(choice="reject", text="Stop"),
                [APPROVAL_A, INPUT],
                [("ai-a", "reject", "Stop"), ("question-1", "reject", "Stop")],
            ),
            (Reply(choice="approve"), [INPUT], [("question-1", "approve", "")]),
        ],
        ids=[
            "an approval answers the only question",
            "a rejection answers the only question",
            "a rejection with blank feedback is a plain rejection",
            "a rejection with feedback answers every question",
            "a typed message reaches an approval and an input question without a decision",
            "a reply that names a question answers that one",
            "an approval carries no text",
            "a rejection reaches an approval and an input question alike",
            "a rejection with feedback reaches both with the feedback",
            "an approval answers the only question, an input one included",
        ],
    )
    def test_a_reply_answers_the_questions_it_means(
        self, reply: Reply, waiting: list[Question], expected: list[tuple]
    ):
        assert _answered(answers_to(reply, waiting)) == expected

    @pytest.mark.parametrize(
        ("reply", "waiting", "reason"),
        [
            (Reply(), [APPROVAL_A], "A reply needs a decision or a message."),
            (Reply(text=""), [INPUT], "A reply needs a decision or a message."),
            (Reply(text="   "), [INPUT], "A reply needs a decision or a message."),
            (Reply(choice="approve"), [], "Nothing is waiting for an answer."),
            (
                Reply(choice="approve", in_reply_to="ai-z"),
                [APPROVAL_A],
                "No question with the ID 'ai-z' is waiting for an answer.",
            ),
            (
                Reply(choice="approve"),
                [APPROVAL_A, APPROVAL_B],
                "2 questions are waiting",
            ),
            (
                # Nothing checks a reply's fields when it's built, so the decision it makes does.
                Reply(choice="maybe"),  # type: ignore[arg-type]
                [APPROVAL_A],
                "A decision is approve or reject",
            ),
        ],
        ids=[
            "says nothing",
            "an empty message",
            "a blank message",
            "nothing waits",
            "names a question that isn't waiting",
            "an approval that names nothing, with two waiting",
            "an unknown choice",
        ],
    )
    def test_a_reply_that_answers_nothing_is_refused(
        self, reply: Reply, waiting: list[Question], reason: str
    ):
        refused = answers_to(reply, waiting)

        assert isinstance(refused, InvalidInput)
        assert refused.reason.startswith(reason)

    def test_an_approval_keeps_its_attribution_and_a_rejection_has_none(self):
        attributed = Reply(
            choice="approve",
            approval_source="pretooluse_hook",
            policy_ref={"origin": "gitlab_default"},
        )

        approval = answers_to(attributed, [APPROVAL_A])
        rejection = answers_to(
            Reply(choice="reject", approval_source="pretooluse_hook"), [APPROVAL_A]
        )

        assert not isinstance(approval, InvalidInput)
        assert not isinstance(rejection, InvalidInput)
        assert approval[0].decision is not None and rejection[0].decision is not None
        assert approval[0].decision.approval_source == "pretooluse_hook"
        assert approval[0].decision.policy_ref == {"origin": "gitlab_default"}
        assert rejection[0].decision.approval_source is None

    def test_an_answer_has_the_same_id_when_the_request_is_retried(self):
        first = answers_to(Reply(choice="approve"), [APPROVAL_A])
        retried = answers_to(Reply(choice="approve"), [APPROVAL_A])

        assert first == retried


class TestUsesInbox:
    @pytest.mark.asyncio
    async def test_only_a_run_with_an_inbox_in_its_context_uses_one(self):
        with_inbox: Optional[Runtime] = Mock(spec=Runtime, context=RunInbox())
        with_other_context: Optional[Runtime] = Mock(spec=Runtime, context={"a": 1})

        assert uses_inbox(with_inbox)
        assert not uses_inbox(with_other_context)
        assert not uses_inbox(Mock(spec=Runtime, context=None))
        assert not uses_inbox(None)


CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}


class _GateState(TypedDict, total=False):
    asks: str
    answered: Annotated[list[str], operator.add]


_GatedGraph = CompiledStateGraph[_GateState, RunInbox, _GateState, _GateState]


def _answers(reply: Reply, *waiting: Question) -> tuple[Answer, ...]:
    answers = answers_to(reply, waiting)
    assert not isinstance(answers, InvalidInput), answers
    return answers


def _gated_graph(
    *questions: Question, saver: Optional[BaseCheckpointSaver] = None
) -> _GatedGraph:
    """Prepare -> one gate for each question, in one step.

    A gate claims its answer or pauses with its question. A request to DWS compiles the graph on a saver of its own,
    which a test hands in as `saver`.
    """
    asked = {question.in_reply_to: question for question in questions}

    async def prepare(state: _GateState) -> Command:
        return Command(
            goto=[Send("gate", {"asks": question_id}) for question_id in asked]
        )

    async def gate(state: _GateState, runtime: Runtime[RunInbox]) -> _GateState:
        answer = answer_or_pause(runtime, asked[state["asks"]])
        choice = answer.decision.choice if answer.decision else "no decision"
        return {"answered": [f"{state['asks']}: {choice}"]}

    graph = StateGraph(_GateState, context_schema=RunInbox)
    graph.add_node("prepare", prepare, destinations=("gate",))
    graph.add_node("gate", gate)
    graph.add_edge(START, "prepare")
    graph.add_edge("gate", END)
    return graph.compile(checkpointer=saver or InMemorySaver())


async def _request(
    graph: _GatedGraph, graph_input: Any, *messages: InboundMessage
) -> dict[str, Any]:
    inbox = RunInbox()
    for message in messages:
        inbox.put(message)
    return await graph.ainvoke(graph_input, CONFIG, context=inbox)


class TestAnswerOrPause:
    @pytest.mark.asyncio
    async def test_a_gate_with_no_answer_pauses_with_its_question(self):
        graph = _gated_graph(APPROVAL_A)

        await _request(graph, {})

        assert await waiting_questions(graph, CONFIG) == (APPROVAL_A,)
        assert await has_steps_left(graph, CONFIG)

    @pytest.mark.asyncio
    async def test_a_resume_wakes_the_gate_and_it_claims_its_answer(self):
        graph = _gated_graph(APPROVAL_A)
        await _request(graph, {})

        result = await _request(
            graph, None, *_answers(Reply(choice="approve"), APPROVAL_A)
        )

        assert result["answered"] == ["ai-a: approve"]
        assert await waiting_questions(graph, CONFIG) == ()
        assert not await has_steps_left(graph, CONFIG)

    @pytest.mark.asyncio
    async def test_a_gate_leaves_what_is_not_its_answer_and_pauses_again(self):
        graph = _gated_graph(APPROVAL_A)
        await _request(graph, {})
        message = Message(
            id="input-1", content=(TextPart(type="text", text="hi"),), sender=User()
        )

        inbox = RunInbox()
        for delivered in (message, *_answers(Reply(choice="approve"), APPROVAL_B)):
            inbox.put(delivered)

        await graph.ainvoke(None, CONFIG, context=inbox)

        assert await waiting_questions(graph, CONFIG) == (APPROVAL_A,)
        # Both are still in the inbox for whoever they are for.
        assert inbox.claim(TaskId("the-agent"), Claimant(accepts_unaddressed=True)) == (
            message,
        )
        (left,) = inbox.claim(
            TaskId("the-other-gate"), Claimant(in_reply_to=APPROVAL_B.in_reply_to)
        )
        assert left.in_reply_to == APPROVAL_B.in_reply_to

    @pytest.mark.asyncio
    async def test_a_gate_that_is_resumed_with_a_value_fails(self):
        graph = _gated_graph(APPROVAL_A)
        await _request(graph, {})

        with pytest.raises(RuntimeError, match="resumed with a value"):
            await _request(graph, Command(resume="approve"))

    @pytest.mark.asyncio
    async def test_a_gate_that_finds_two_answers_to_its_question_takes_neither(self):
        graph = _gated_graph(APPROVAL_A)
        await _request(graph, {})
        (approval,) = _answers(Reply(choice="approve"), APPROVAL_A)
        (rejection,) = _answers(Reply(choice="reject"), APPROVAL_A)

        with pytest.raises(RuntimeError, match="takes one answer, and 2 arrived"):
            await _request(
                graph, None, approval, rejection.model_copy(update={"id": "another"})
            )

        assert await waiting_questions(graph, CONFIG) == (APPROVAL_A,)


class TestWaitingQuestions:
    @pytest.mark.asyncio
    async def test_each_paused_gate_waits_on_its_own_question(self):
        graph = _gated_graph(APPROVAL_A, APPROVAL_B)

        await _request(graph, {})

        assert await waiting_questions(graph, CONFIG) == (APPROVAL_A, APPROVAL_B)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails_class", [InMemoryRails, GraphQLTipRails], ids=["REST", "GraphQL"]
    )
    async def test_a_later_request_reads_the_question_however_gitlab_handed_it_the_tip(
        self, rails_class: type[InMemoryRails]
    ):
        """GraphQL hands a request the newest checkpoint without its pending writes, which hold the question."""
        savers = gitlab_savers(rails_class())
        await _request(_gated_graph(APPROVAL_A, saver=await savers()), {})

        later_request = _gated_graph(APPROVAL_A, saver=await savers())

        assert await waiting_questions(later_request, CONFIG) == (APPROVAL_A,)

    @pytest.mark.asyncio
    async def test_a_gate_that_was_answered_no_longer_waits(self):
        graph = _gated_graph(APPROVAL_A, APPROVAL_B)
        await _request(graph, {})

        await _request(
            graph,
            None,
            *_answers(Reply(choice="reject", in_reply_to="ai-b"), APPROVAL_B),
        )

        assert await waiting_questions(graph, CONFIG) == (APPROVAL_A,)
        assert await has_steps_left(graph, CONFIG)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "paused_with",
        ["Waiting for something else.", {"kind": "plan review"}],
        ids=["text", "a mapping that is no question"],
    )
    async def test_a_pause_that_asks_no_question_is_not_listed(self, paused_with: Any):
        async def pause(state: _GateState) -> _GateState:
            interrupt(paused_with)
            return {}

        graph = StateGraph(_GateState)
        graph.add_node("pause", pause)
        graph.add_edge(START, "pause")
        graph.add_edge("pause", END)
        compiled = graph.compile(checkpointer=InMemorySaver())

        await compiled.ainvoke({}, CONFIG)

        assert await waiting_questions(compiled, CONFIG) == ()


class TestAReplyMakesAnAnswer:
    def test_a_reply_that_made_another_kind_of_message_is_an_error(self):
        message = Message(
            id="input-1", content=(TextPart(type="text", text="hi"),), sender=User()
        )

        with (
            patch.object(
                question_module, "inbound_message", return_value=message
            ) as made,
            pytest.raises(TypeError, match="makes an answer"),
        ):
            answers_to(Reply(choice="approve"), [APPROVAL_A])

        made.assert_called_once()
