"""What a prompt's `message` block reads, for every kind of message."""

from typing import Any, get_args

import pytest

from duo_workflow_service.agent_platform.core.inbox import (
    InboundMessage,
    Notice,
    Recovery,
    User,
    inbound_message,
)
from duo_workflow_service.agent_platform.core.inbox.message import (
    Decision,
    InvalidInput,
)
from duo_workflow_service.agent_platform.core.inbox.part import TextPart
from duo_workflow_service.agent_platform.core.inbox.view import (
    MessageView,
    inbound_messages_view,
)

USER = User()


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _message(**kwargs: Any):
    built = inbound_message(id="m1", sender=USER, **kwargs)

    assert not isinstance(built, InvalidInput), built

    return built


_A_MESSAGE = _message(content=[_text("fix the pipeline")])
_A_DIRECTIVE = _message(content=[_text("/compact")])
_AN_ANSWER = _message(content=[], in_reply_to="call-1", choice="approve")
_A_NOTICE = Notice(
    id="notice-1", content=(TextPart(type="text", text="Pipeline #1 passed."),)
)


class TestOneMessage:
    def test_the_fields_a_template_may_read(self):
        # The template contract (ADR-004 §6): renaming or removing one breaks shipped templates.
        assert tuple(MessageView.model_fields) == (
            "type",
            "text",
            "content",
            "decision",
        )

    def test_it_reads_every_kind_an_input_can_be(self):
        # The view spells the kinds out, as the contract templates branch on, so a new kind can't be left out.
        union, _discriminator = get_args(InboundMessage)
        defaults = {kind.model_fields["type"].default for kind in get_args(union)}

        assert set(get_args(MessageView.model_fields["type"].annotation)) == defaults

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            (
                _A_MESSAGE,
                MessageView(
                    type="message",
                    text="fix the pipeline",
                    content=(TextPart(type="text", text="fix the pipeline"),),
                ),
            ),
            # A directive keeps its text only: the component that claims it runs it.
            (_A_DIRECTIVE, MessageView(type="directive", text="/compact")),
            # An approval carries its decision and no text.
            (
                _AN_ANSWER,
                MessageView(
                    type="answer", text="", decision=Decision(choice="approve")
                ),
            ),
        ],
        ids=["message", "directive", "answer"],
    )
    def test_what_a_template_reads(self, message, expected):
        assert MessageView.of(message) == expected


class TestTheMessagesRenderedTogether:
    def test_it_reads_as_a_list_and_as_joined_text(self):
        view = inbound_messages_view(
            [_message(content=[_text("first")]), _message(content=[_text("second")])]
        )

        assert [message.text for message in view] == ["first", "second"]
        assert view.text == "first\n\nsecond"

    def test_a_message_without_text_leaves_no_blank_line(self):
        view = inbound_messages_view([_AN_ANSWER, _A_MESSAGE])

        assert view.text == "fix the pipeline"

    def test_an_internal_directive_never_reaches_a_template(self):
        # The engine issues it for a component to act on, and it has none of the fields a template reads.
        view = inbound_messages_view([Recovery(id="recover-1"), _A_MESSAGE])

        assert view == [MessageView.of(_A_MESSAGE)]
        assert view.text == "fix the pipeline"

    @pytest.mark.parametrize(
        ("messages", "expected"),
        [
            (
                [_A_NOTICE, _A_MESSAGE],
                "<context>\nPipeline #1 passed.\n</context>\n\nfix the pipeline",
            ),
            ([_A_NOTICE], "<context>\nPipeline #1 passed.\n</context>"),
        ],
        ids=["with_a_message", "on_its_own"],
    )
    def test_a_notice_reads_framed_apart_from_what_people_wrote(
        self, messages, expected
    ):
        assert inbound_messages_view(messages).text == expected

    def test_a_template_that_iterates_reads_a_notice_unframed(self):
        view = inbound_messages_view([_A_NOTICE, _A_MESSAGE])

        assert [(message.type, message.text) for message in view] == [
            ("notice", "Pipeline #1 passed."),
            ("message", "fix the pipeline"),
        ]
