import base64
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import ToolException

from duo_workflow_service.entities.attachments import MAX_ATTACHMENTS, SessionFiles
from duo_workflow_service.entities.image_blocks import is_internal_image_block
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.view_attachment import (
    ViewAttachment,
    ViewAttachmentInput,
)
from lib.context import gitlab_user_id

PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"pixels").decode()
SESSION_FILE_URL = "/api/v4/ai/duo_workflows/workflows/1234/session_files/5"


@pytest.fixture(name="gitlab_client")
def gitlab_client_fixture():
    client = AsyncMock()
    client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body={"content_type": "image/png", "filename": "dk.png", "data": PNG_B64},
    )
    return client


@pytest.fixture(name="session_files")
def session_files_fixture():
    session_files = SessionFiles()
    session_files.records = {
        5: {
            "id": "attachment-1",
            "url": SESSION_FILE_URL,
            "filename": "dk.png",
            "mime_type": "image/png",
        }
    }
    session_files.remaining = MAX_ATTACHMENTS
    return session_files


@pytest.fixture(name="metadata")
def metadata_fixture(gitlab_client, session_files):
    return {
        "gitlab_client": gitlab_client,
        "gitlab_host": "gitlab.example.com",
        "workflow_id": "1234",
        "granted_privileges": frozenset({"read_only_gitlab"}),
        "session_files": session_files,
    }


@pytest.fixture(name="tool")
def tool_fixture(metadata):
    return ViewAttachment(metadata=metadata)


@pytest.fixture(name="security_log")
def security_log_fixture():
    with patch("duo_workflow_service.tools.view_attachment._security_log") as log:
        yield log


def logged(security_log) -> dict:
    security_log.info.assert_called_once()
    return security_log.info.call_args.kwargs


class TestViewAttachment:
    @pytest.mark.asyncio
    async def test_returns_the_image_and_spends_a_view(
        self, tool, gitlab_client, session_files, security_log
    ):
        result = await tool._arun(attachment_id=5)

        gitlab_client.aget.assert_awaited_once_with(
            path=SESSION_FILE_URL, parse_json=True
        )
        label, image = result
        assert label == {
            "type": "text",
            "text": "[attachment 5: dk.png]",
        }
        assert is_internal_image_block(image)
        assert image["base64"] == PNG_B64
        assert session_files.remaining == MAX_ATTACHMENTS - 1

        event = logged(security_log)
        assert event["event_type"] == "data.read.session_file"
        assert event["entity_id"] == "1234"
        assert event["target_id"] == 5
        assert event["details"]["outcome"] == "success"
        assert event["gitlab"]["size_bytes"] > 0

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("security_log")
    async def test_labels_the_image_with_the_recorded_filename_when_gitlab_omits_it(
        self, tool, gitlab_client
    ):
        gitlab_client.aget.return_value = GitLabHttpResponse(
            status_code=200, body={"content_type": "image/png", "data": PNG_B64}
        )

        label, _image = await tool._arun(attachment_id=5)

        assert label["text"] == "[attachment 5: dk.png]"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("security_log")
    async def test_reads_the_conversation_once_for_every_view_of_the_run(
        self, tool, session_files
    ):
        record = session_files.records[5]
        read_conversation = Mock(
            return_value=[
                HumanMessage(
                    content="look", additional_kwargs={"attachments": [record]}
                )
            ]
        )
        session_files.read_conversation_from(read_conversation)

        await tool._arun(attachment_id=5)
        await tool._arun(attachment_id=5)

        read_conversation.assert_called_once()
        # The user's file and the two views share the turn's budget.
        assert session_files.remaining == MAX_ATTACHMENTS - 3

    @pytest.mark.asyncio
    async def test_logs_the_requesting_user(self, tool, security_log):
        token = gitlab_user_id.set("42")
        try:
            await tool._arun(attachment_id=5)
        finally:
            gitlab_user_id.reset(token)

        assert logged(security_log)["author_id"] == 42

    @pytest.mark.asyncio
    async def test_refuses_without_gitlab_read_access(
        self, tool, gitlab_client, security_log
    ):
        tool.metadata["granted_privileges"] = frozenset()

        with pytest.raises(ToolException, match="read access to GitLab"):
            await tool._arun(attachment_id=5)

        gitlab_client.aget.assert_not_awaited()
        assert logged(security_log)["details"]["reason"] == "missing_privilege"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("attachment_id", [6, 0])
    async def test_refuses_a_file_this_session_did_not_record(
        self, tool, attachment_id, gitlab_client, security_log
    ):
        with pytest.raises(ToolException, match=f"no attachment {attachment_id} "):
            await tool._arun(attachment_id=attachment_id)

        gitlab_client.aget.assert_not_awaited()
        assert logged(security_log)["details"]["reason"] == "unknown_attachment"

    @pytest.mark.asyncio
    async def test_refuses_when_no_session_files_were_handed_over(
        self, tool, gitlab_client, security_log
    ):
        del tool.metadata["session_files"]

        with pytest.raises(ToolException, match="no attachment 5 "):
            await tool._arun(attachment_id=5)

        gitlab_client.aget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_refuses_once_the_turn_has_used_its_images(
        self, tool, session_files, gitlab_client, security_log
    ):
        session_files.remaining = 0

        with pytest.raises(
            ToolException, match=f"already used its {MAX_ATTACHMENTS} images"
        ):
            await tool._arun(attachment_id=5)

        gitlab_client.aget.assert_not_awaited()
        assert logged(security_log)["details"]["reason"] == "budget_spent"

    @pytest.mark.asyncio
    async def test_reports_a_file_it_could_not_fetch_without_spending_a_view(
        self, tool, gitlab_client, session_files, security_log
    ):
        gitlab_client.aget.return_value = GitLabHttpResponse(status_code=404, body={})

        with pytest.raises(
            ToolException,
            match="^Attachment 5 could not be viewed: GitLab returned HTTP 404$",
        ):
            await tool._arun(attachment_id=5)

        assert session_files.remaining == MAX_ATTACHMENTS
        assert logged(security_log)["details"]["reason"] == "fetch_failed"

    def test_display_message_names_the_attachment(self, tool):
        assert (
            tool.format_display_message(ViewAttachmentInput(attachment_id=5))
            == "View attachment 5"
        )
