import jsonschema
import pytest

from duo_workflow_service.agent_platform.v1.chat_engine.client_context import (
    CLIENT_CONTEXT_SCHEMA,
    client_context_notices,
)


class TestClientContextNotices:
    @pytest.mark.parametrize(
        "recipient", [None, "developer_agent"], ids=["unaddressed", "addressed"]
    )
    def test_the_client_context_becomes_a_notice_for_the_messages_recipient(
        self, recipient
    ):
        (notice,) = client_context_notices(
            {"content": "In !1."}, recipients=[recipient]
        )

        assert (notice.type, notice.text, notice.recipient) == (
            "notice",
            "In !1.",
            recipient,
        )

    def test_each_distinct_recipient_gets_its_own_notice(self):
        notices = client_context_notices(
            {"content": "In !1."},
            recipients=[None, "developer_agent/review_agent#call-7", None],
        )

        assert [(notice.text, notice.recipient) for notice in notices] == [
            ("In !1.", None),
            ("In !1.", "developer_agent/review_agent#call-7"),
        ]
        assert len({notice.id for notice in notices}) == 2

    @pytest.mark.parametrize("text", ["", "   "], ids=["empty", "blank"])
    def test_a_blank_text_brings_no_notice(self, text):
        assert client_context_notices({"content": text}) == []


class TestClientContextSchema:
    @pytest.mark.parametrize(
        "payload",
        [{"content": "In !1."}, {"content": "In !1.", "source": "mention"}],
        ids=["text", "more_fields"],
    )
    def test_it_takes_a_text_and_lets_newer_fields_through(self, payload):
        jsonschema.validate(payload, CLIENT_CONTEXT_SCHEMA)

    @pytest.mark.parametrize(
        "payload",
        [{}, {"content": 42}, ["In !1."]],
        ids=["no_text", "not_text", "not_an_object"],
    )
    def test_it_refuses_a_payload_without_a_text(self, payload):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(payload, CLIENT_CONTEXT_SCHEMA)
