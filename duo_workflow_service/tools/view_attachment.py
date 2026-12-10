import uuid
from typing import Any, ClassVar, Optional, Type

import structlog
from langchain_core.tools import ToolException
from packaging.version import Version
from pydantic import BaseModel, Field

from duo_workflow_service.entities.attachments import (
    MAX_ATTACHMENTS,
    VIEW_ATTACHMENT_TOOL_NAME,
    SessionFiles,
    attachment_content_blocks,
    fetch_session_attachment,
)
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from lib.context import gitlab_user_id

__all__ = ["ViewAttachment", "ViewAttachmentInput"]

_security_log = structlog.stdlib.get_logger("security")

# Fetching a session file is a GitLab API read with the user's credential.
_READ_PRIVILEGE = "read_only_gitlab"


class ViewAttachmentInput(BaseModel):
    attachment_id: int = Field(
        description="The N of an `[attachment N: filename]` label in the conversation."
    )


class ViewAttachment(DuoBaseTool):
    name: str = VIEW_ATTACHMENT_TOOL_NAME
    description: str = (
        "View again an image the user attached earlier in this conversation. "
        "Images are dropped from the conversation after the turn they were sent in, "
        "and only their `[attachment N: filename]` label stays. Call this tool with N "
        "when you need to look at that image again.\n"
        "\n"
        f"Each turn allows {MAX_ATTACHMENTS} images in total, from the user's latest "
        "message until you reply: the files the user attached to that message, plus "
        "every image you view with this tool."
    )
    args_schema: Type[BaseModel] = ViewAttachmentInput
    # Excludes this tool from ListTools, see STABLE_VERSION_THRESHOLD in duo_base_tool.py.
    tool_version: ClassVar[Version] = Version("0.1.0")

    async def _execute(self, attachment_id: int, **_kwargs: Any) -> list:
        session_files: Optional[SessionFiles] = (self.metadata or {}).get(
            "session_files"
        )

        if _READ_PRIVILEGE not in (
            (self.metadata or {}).get("granted_privileges") or ()
        ):
            self._log_view(attachment_id, outcome="failure", reason="missing_privilege")
            raise ToolException(
                "Viewing attachments needs read access to GitLab, which this session does not have."
            )

        if session_files is not None:
            session_files.load_if_needed()
        record = session_files.records.get(attachment_id) if session_files else None

        if session_files is None or record is None:
            self._log_view(
                attachment_id, outcome="failure", reason="unknown_attachment"
            )
            raise ToolException(
                f"There is no attachment {attachment_id} in this conversation. "
                "Use the N of an `[attachment N: filename]` label."
            )

        if session_files.remaining <= 0:
            self._log_view(attachment_id, outcome="failure", reason="budget_spent")
            raise ToolException(
                f"This turn has already used its {MAX_ATTACHMENTS} images. "
                "Answer from what you have seen, and tell the user which images you "
                "could not view."
            )

        try:
            attachment = await fetch_session_attachment(
                record["url"], self.gitlab_client, self.workflow_id, attachment_id
            )
        except ValueError as exc:
            self._log_view(attachment_id, outcome="failure", reason="fetch_failed")
            raise ToolException(
                f"Attachment {attachment_id} could not be viewed: {exc}"
            ) from exc

        session_files.remaining -= 1
        self._log_view(
            attachment_id, outcome="success", size_bytes=attachment.byte_size
        )

        # Labelled the way the user's own attachment was, so both read the same in the history.
        return attachment_content_blocks(
            [
                attachment.model_copy(
                    update={"filename": attachment.filename or record.get("filename")}
                )
            ]
        )

    def _log_view(
        self,
        attachment_id: int,
        *,
        outcome: str,
        size_bytes: Optional[int] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Record the read in the security logging standard's shape, as ``read_file`` does for uploads."""
        raw_user_id = gitlab_user_id.get()
        _security_log.info(
            "Tool read a session file",
            id=str(uuid.uuid4()),
            event_type="data.read.session_file",
            author_id=int(raw_user_id)
            if raw_user_id and raw_user_id.isdigit()
            else None,
            entity_type="workflow",
            entity_id=self.workflow_id,
            target_type="session_file",
            target_id=attachment_id,
            details={
                "outcome": outcome,
                "provider": "duo_workflow_service",
                "reason": reason,
            },
            gitlab={"data_type": "session_file", "size_bytes": size_bytes},
        )

    def format_display_message(
        self, args: ViewAttachmentInput, _tool_response: Any = None
    ) -> Optional[str]:
        return f"View attachment {args.attachment_id}"
