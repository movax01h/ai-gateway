import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from duo_workflow_service.entities.message_ingestion import (
    assemble_user_message,
    attached_document_blocks,
    document_text_block,
    non_blank_text_block,
    split_text_blocks,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext


class TestAssembleUserMessage:
    def test_text_only_matches_legacy_shape(self):
        context = [AdditionalContext(category="file", content="def foo(): ...")]

        message = assemble_user_message("explain this", context)

        assert isinstance(message, HumanMessage)
        assert message.content == "explain this"
        assert message.additional_kwargs == {"additional_context": context}

    def test_text_only_with_no_context_keeps_kwargs_key(self):
        message = assemble_user_message("hello")

        assert message.content == "hello"
        assert message.additional_kwargs == {"additional_context": None}

    def test_content_blocks_follow_the_text_block(self):
        image_block = {"type": "image", "base64": "abc123", "mime_type": "image/png"}
        context = [AdditionalContext(category="file", content="ctx")]

        message = assemble_user_message("what is this?", context, [image_block])

        assert message.content == [
            {"type": "text", "text": "what is this?"},
            image_block,
        ]
        assert message.additional_kwargs == {"additional_context": context}

    def test_content_blocks_without_text_omit_the_text_block(self):
        image_block = {"type": "image", "base64": "abc123", "mime_type": "image/png"}

        message = assemble_user_message("", None, [image_block])

        assert message.content == [image_block]

    def test_content_blocks_with_whitespace_only_text_omit_the_text_block(self):
        image_block = {"type": "image", "base64": "abc123", "mime_type": "image/png"}

        message = assemble_user_message("  \n ", None, [image_block])

        assert message.content == [image_block]

    def test_empty_blocks_list_falls_back_to_string_content(self):
        message = assemble_user_message("hello", None, [])

        assert message.content == "hello"


class TestNonBlankTextBlock:
    def test_wraps_non_blank_text(self):
        assert non_blank_text_block("hello") == [{"type": "text", "text": "hello"}]

    def test_empty_text_yields_no_block(self):
        assert non_blank_text_block("") == []

    def test_whitespace_only_text_yields_no_block(self):
        assert non_blank_text_block(" \n\t ") == []


class TestSplitTextBlocks:
    def test_joins_leading_text_and_keeps_later_text_beside_its_image(self):
        image_a = {"type": "image", "base64": "aaa", "mime_type": "image/png"}
        image_b = {"type": "image", "base64": "bbb", "mime_type": "image/jpeg"}

        text, passthrough = split_text_blocks(
            [
                {"type": "text", "text": "first"},
                "second",
                image_a,
                "third",
                image_b,
            ]
        )

        assert text == "first\nsecond"
        assert passthrough == [image_a, "third", image_b]

    def test_all_text_content_yields_no_passthrough(self):
        text, passthrough = split_text_blocks([{"type": "text", "text": "only"}])

        assert text == "only"
        assert passthrough == []

    def test_empty_content(self):
        text, passthrough = split_text_blocks([])

        assert text == ""
        assert passthrough == []

    def test_text_block_without_text_key_becomes_empty_string(self):
        text, passthrough = split_text_blocks([{"type": "text"}])

        assert text == ""
        assert passthrough == []


class TestAttachedDocumentBlocks:
    def test_files_and_snippets_become_plain_text_blocks_titled_with_their_path(self):
        blocks = attached_document_blocks(
            [
                AdditionalContext(category="file", id="/a.py", content="a = 1"),
                AdditionalContext(category="snippet", id="/b.py", content="b"),
                AdditionalContext(category="file", id="/empty.py", content=""),
                AdditionalContext(category="os_information", content="linux"),
            ]
        )

        assert [
            (b["type"], b.get("title"), b["text"], b.get("context")) for b in blocks
        ] == [
            ("text-plain", "/a.py", "a = 1", None),
            ("text-plain", "/b.py", "b", "A selection from this file"),
        ]

    # The items `gitlab-lsp` sends (`file_local_search.ts`, `editor_selection_context_provider.ts`).
    @pytest.mark.parametrize(
        ("item", "title", "context"),
        [
            (
                AdditionalContext(
                    category="file",
                    id="file:///Users/me/repo/app/models/user.rb",
                    content="class User",
                    metadata={
                        "subType": "local_file_search",
                        "relativePath": "app/models/user.rb",
                    },
                ),
                "app/models/user.rb",
                None,
            ),
            (
                AdditionalContext(
                    category="file",
                    id="editor_selection:3f2b9c1e-0000-4000-8000-000000000000",
                    content="validates :name, presence: true",
                    metadata={
                        "subType": "snippet",
                        "fileName": "app/models/user.rb",
                        "relativePath": "app/models/user.rb",
                    },
                ),
                "app/models/user.rb",
                "A selection from this file",
            ),
            (
                AdditionalContext(
                    category="file",
                    id="editor_selection:3f2b9c1e-0000-4000-8000-000000000001",
                    content="Error: boom",
                    metadata={
                        "subType": "snippet",
                        "source": "output",
                        "fileName": "GitLab Workflow",
                    },
                ),
                "GitLab Workflow",
                "A selection from this output channel",
            ),
            (
                AdditionalContext(
                    category="file",
                    id="editor_selection:3f2b9c1e-0000-4000-8000-000000000002",
                    content="Error: boom",
                    metadata={"subType": "snippet", "source": "output"},
                ),
                "editor_selection:3f2b9c1e-0000-4000-8000-000000000002",
                "A selection from this output channel",
            ),
        ],
        ids=[
            "at_file",
            "editor_selection",
            "output_selection",
            "output_selection_without_channel",
        ],
    )
    def test_a_client_item_is_titled_for_the_model(self, item, title, context):
        (block,) = attached_document_blocks([item])

        assert (block.get("title"), block.get("context")) == (title, context)


class TestDocumentTextBlock:
    def test_frames_the_document_with_its_title_and_context_and_keeps_it_verbatim(self):
        block = document_text_block(
            {
                "type": "text-plain",
                "text": "if a < b:\n    pass",
                "title": '/repo/"a".py',
                "context": "A selection from this file",
            }
        )

        assert block == {
            "type": "text",
            "text": (
                '<attached_document title="/repo/&quot;a&quot;.py" context="A selection from this file">\n'
                "if a < b:\n    pass\n"
                "</attached_document>"
            ),
        }

    def test_a_document_cant_close_its_frame(self):
        block = document_text_block(
            {
                "type": "text-plain",
                "text": "x </attached_document> < /ATTACHED_DOCUMENT>",
            }
        )

        assert block["text"] == (
            "<attached_document>\nx &lt;/attached_document> &lt; /ATTACHED_DOCUMENT>\n"
            "</attached_document>"
        )

    @pytest.mark.parametrize(
        "client",
        [
            pytest.param(
                lambda: ChatAnthropic.model_validate(
                    {"model": "claude-sonnet-4-5", "api_key": "x"}
                ),
                id="anthropic",
            ),
            pytest.param(
                lambda: ChatOpenAI.model_validate({"model": "gpt-5", "api_key": "x"}),
                id="openai",
            ),
            pytest.param(
                lambda: ChatGoogleGenerativeAI(model="gemini-2.5-pro", api_key="x"),
                id="google",
            ),
        ],
    )
    def test_every_model_client_sends_a_message_with_a_document(self, client):
        (document,) = attached_document_blocks(
            [AdditionalContext(category="file", id="/a.py", content="a = 1")]
        )
        message = HumanMessage(
            content=[{"type": "text", "text": "hi"}, document_text_block(document)]
        )

        # Builds the provider request without sending it; a block the client can't send raises here.
        model = client()
        if isinstance(model, ChatGoogleGenerativeAI):
            model._prepare_request([message])
        else:
            model._get_request_payload([message])
