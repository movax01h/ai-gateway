from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, TypeGuard

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from duo_workflow_service.agent_platform.core.inbox.message import (
    Answer,
    Choice,
    InvalidInput,
    User,
    inbound_message,
)
from duo_workflow_service.agent_platform.core.inbox.run_inbox import (
    Claimant,
    RunInbox,
    current_task_id,
)

__all__ = [
    "Question",
    "Reply",
    "answer_or_pause",
    "answers_to",
    "has_steps_left",
    "uses_inbox",
    "waiting_questions",
]


class Question(BaseModel):
    """What a paused gate waits for, which it gives the engine as the value it pauses with.

    It names what is asked and never repeats it. A tool approval's calls stay in the message its ID names, so a
    question is the same size however many calls it asks about.

    Attributes:
        in_reply_to: The question's ID, which its asker keeps in state and its answer names.
        asker: The address of the component the gate asks for.
    """

    model_config = ConfigDict(frozen=True)

    # Never empty: an answer names its question by this ID.
    in_reply_to: str = Field(min_length=1)
    asker: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Reply:
    """What a client sent to a paused run, before the engine knows which question it answers.

    Attributes:
        choice: A decision's choice, approve or reject. None for a typed message.
        text: A rejection's feedback, or the typed message.
        in_reply_to: The ID of the question it answers, from a client that sends one.
        approval_source: Who approved.
        policy_ref: The policy that approved.
    """

    choice: Optional[Choice] = None
    text: Optional[str] = None
    in_reply_to: Optional[str] = None
    approval_source: Optional[str] = None
    policy_ref: Optional[Mapping[str, str]] = None

    @property
    def words(self) -> Optional[str]:
        """The text it carries, or None when there is none or it's blank."""
        return self.text if self.text and self.text.strip() else None

    @property
    def approves(self) -> bool:
        """Whether it's an approval."""
        return self.choice == "approve"

    @property
    def says_nothing(self) -> bool:
        """Whether it carries neither a decision nor text, as a client's reconnect does."""
        return self.choice is None and self.words is None


def uses_inbox(runtime: Optional[Runtime[Any]]) -> TypeGuard[Runtime[RunInbox]]:
    """Whether the run a node is in delivers its input through an inbox.

    Every node asks this one question. A run without an inbox takes its input as it did before the inbox.
    """
    return runtime is not None and isinstance(runtime.context, RunInbox)


def answer_or_pause(runtime: Runtime[RunInbox], question: Question) -> Answer:
    """Claim the answer to a gate's question, or pause the run until one arrives.

    A resume only wakes the run up. The answer always comes through the inbox, so a gate that wakes up without one
    pauses again.

    Raises:
        RuntimeError: If more than one answer to the question arrived, so the gate takes none of them, or if the run
            was resumed with a value, which no gate reads.
    """
    claimed = runtime.context.claim(
        current_task_id(runtime), Claimant(in_reply_to=question.in_reply_to)
    )
    answers = [message for message in claimed if isinstance(message, Answer)]
    if len(answers) > 1:
        raise RuntimeError(
            f"A question takes one answer, and {len(answers)} arrived for"
            f" {question.in_reply_to!r}."
        )
    if answers:
        return answers[0]
    interrupt(question.model_dump(mode="json"))
    raise RuntimeError(
        "A gate was resumed with a value. Its answer comes through the run's inbox."
    )


async def waiting_questions(
    graph: CompiledStateGraph[Any, Any, Any, Any], config: RunnableConfig
) -> tuple[Question, ...]:
    """The questions the paused gates of a run wait on, in the order the graph lists its paused tasks."""
    tip = await graph.aget_state(config)
    # Read by its own checkpoint ID, so a saver that was handed the tip without its writes fetches them.
    paused = await graph.aget_state(tip.config)
    asked = (
        Question.model_validate(pending.value)
        for task in paused.tasks
        # A finished task keeps the last question it asked, which nothing waits on any more.
        if task.result is None
        for pending in task.interrupts
        # A pause that asks no question, whatever it paused with, isn't listed.
        if isinstance(pending.value, Mapping) and "in_reply_to" in pending.value
    )
    return tuple({question.in_reply_to: question for question in asked}.values())


async def has_steps_left(
    graph: CompiledStateGraph[Any, Any, Any, Any], config: RunnableConfig
) -> bool:
    """Whether a run stopped before its end, so a retry takes it further."""
    return bool((await graph.aget_state(config)).next)


def answers_to(
    reply: Reply, waiting: Sequence[Question]
) -> tuple[Answer, ...] | InvalidInput:
    """The answers a client's reply makes, one for each question it answers.

    Args:
        reply: What the client sent.
        waiting: The questions the run waits on.

    Returns:
        The answers, or why the reply answers nothing.

        - A reply that names a question is for that question only. One that names none is for every waiting question.
        - A rejection or a typed message answers each question it's for.
        - A typed message has no decision. A tool approval's gate takes it as a rejection with feedback.
        - An input question takes a typed message as its answer.
        - An approval answers exactly one question.
        - An approval covers every call of the question it answers. A question is decided as one.
    """
    asked = _asked(reply, waiting)
    if isinstance(asked, InvalidInput):
        return asked
    if reply.approves:
        asked = _approved(asked)
        if isinstance(asked, InvalidInput):
            return asked
    answers = tuple(_answer(reply, question) for question in asked)
    return next(
        (answer for answer in answers if isinstance(answer, InvalidInput)),
        tuple(answer for answer in answers if isinstance(answer, Answer)),
    )


def _asked(
    reply: Reply, waiting: Sequence[Question]
) -> Sequence[Question] | InvalidInput:
    """The waiting questions a reply is for, before an approval is held to exactly one."""
    if reply.says_nothing:
        # A reconnect sends an empty message, which answers nothing and leaves the run paused.
        return InvalidInput("A reply needs a decision or a message.")
    if reply.in_reply_to is None:
        return waiting or InvalidInput("Nothing is waiting for an answer.")
    named = [
        question for question in waiting if question.in_reply_to == reply.in_reply_to
    ]
    return named or InvalidInput(
        f"No question with the ID {reply.in_reply_to!r} is waiting for an answer."
    )


def _approved(asked: Sequence[Question]) -> Sequence[Question] | InvalidInput:
    """The one question an approval answers, or why it answers none."""
    if len(asked) == 1:
        return asked
    return InvalidInput(
        f"{len(asked)} questions are waiting, and this approval doesn't say which"
        " it answers. Nothing was approved. Reject to decline them all."
    )


def _answer(reply: Reply, question: Question) -> Answer | InvalidInput:
    answer = inbound_message(
        # An engine ID, the same when the request is retried.
        f"reply-to-{question.in_reply_to}",
        []
        if reply.approves or reply.words is None
        else [{"type": "text", "text": reply.words}],
        sender=User(),
        in_reply_to=question.in_reply_to,
        # A typed message carries no decision. A tool approval's gate takes it as a rejection with feedback, and
        # records that it was a message.
        choice=reply.choice,
        approval_source=reply.approval_source if reply.approves else None,
        policy_ref=reply.policy_ref if reply.approves else None,
    )
    if isinstance(answer, (Answer, InvalidInput)):
        return answer
    raise TypeError(f"A reply makes an answer, not a {answer.type}.")
