import json
from typing import Callable, NoReturn

import structlog

from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.gitlab.gitlab_api import Checkpoint
from duo_workflow_service.gitlab.http_client import GitlabHttpClient, GitLabHttpResponse

logger = structlog.stdlib.get_logger(__name__)


class UnsupportedStatusEvent(Exception):
    pass


class BadStatusEvent(UnsupportedStatusEvent):
    """Raised when Rails rejects a status event with HTTP 400.

    The status event and the Rails error body vary per request, so they are kept as attributes rather than only being
    embedded in the message. This lets callers that group by error message (e.g. the gRPC status details) collapse
    them to a stable string.

    Attributes:
        status_event: The workflow status event that was rejected.
        error_body: The error body returned by Rails.
    """

    def __init__(self, status_event: WorkflowStatusEventEnum, error_body):
        super().__init__(
            f"Session status cannot be updated due to bad status event: {status_event}, error: {error_body}"
        )
        self.status_event = status_event
        self.error_body = error_body


class SessionAlreadyStopped(BadStatusEvent):
    """Raised when Rails rejects a status event because the session is already ``stopped``.

    Rails stops a session on its own, for example when a newer session supersedes it, and does not let a run started
    from a pipeline revive it. The rejection is the outcome Rails wants, not a failure, so callers end the run without
    changing the Rails state.
    """


class CreatedWorkflowHasCheckpoints(UnsupportedStatusEvent):
    """Raised when a workflow still in `created` status already has checkpoints.

    The checkpoint is kept as an attribute and embedded in the message for logs, but it varies per request and can
    carry conversation content, so callers that surface the error (e.g. the gRPC status details) use the stable
    ``DETAILS`` instead.

    Attributes:
        checkpoint: The checkpoint found for the workflow.
    """

    DETAILS = "Workflow with status 'created' should not have existing checkpoints"

    def __init__(self, checkpoint: Checkpoint) -> None:
        super().__init__(f"{self.DETAILS}. Found checkpoint: {checkpoint}")
        self.checkpoint = checkpoint


class ForbiddenStatusEvent(Exception):
    def __init__(self, message: str, status_event: str):
        super().__init__(message)
        self.status_event = status_event


class GitLabStatusUpdater:
    def __init__(
        self,
        client: GitlabHttpClient,
        status_update_callback: (
            Callable[[WorkflowStatusEventEnum], NoReturn] | None
        ) = None,
    ):
        self._client = client
        self.workflow_api_path = "/api/v4/ai/duo_workflows/workflows"
        self.status_update_callback = status_update_callback

    async def get_workflow_status(self, workflow_id: str) -> str:
        response = await self._client.aget(
            path=f"{self.workflow_api_path}/{workflow_id}",
            parse_json=True,
        )

        if not response.is_success():
            logger.error(
                "Failed to get workflow status",
                workflow_id=workflow_id,
                status_code=response.status_code,
                response_body=response.body,
            )

        return response.body.get("status")

    async def _is_stopped(self, workflow_id: str) -> bool:
        """Whether Rails reports the session as ``stopped``; a failed lookup counts as not stopped."""
        try:
            status = await self.get_workflow_status(workflow_id)
        except Exception as error:
            logger.warning(
                "Failed to check whether a rejected session is stopped",
                workflow_id=workflow_id,
                error=str(error),
            )
            return False

        return status == WorkflowStatusEnum.STOPPED

    async def _update_workflow_status_in_remote(
        self,
        workflow_id: str,
        status_event: WorkflowStatusEventEnum,
        drop_reason: str | None = None,
    ) -> None:
        body: dict[str, str] = {"status_event": status_event.value}
        if drop_reason is not None:
            body["drop_reason"] = drop_reason

        result = await self._client.apatch(
            path=f"{self.workflow_api_path}/{workflow_id}",
            body=json.dumps(body),
            parse_json=True,
        )

        if not isinstance(result, GitLabHttpResponse):
            raise Exception(
                f"Unexpected response from client, status update might have failed. response: {result}"
            )

        if result.status_code == 400:
            if await self._is_stopped(workflow_id):
                raise SessionAlreadyStopped(status_event, result.body)
            raise BadStatusEvent(status_event, result.body)

        if result.status_code == 403:
            exception = ForbiddenStatusEvent(
                "Sessions status cannot be updated due to 403 response",
                status_event=status_event,
            )
            raise exception

        if result.status_code != 200:
            raise Exception(
                f"Failed to update workflow with '{status_event}' status: {result.status_code}"
            )

    async def update_workflow_status(
        self,
        workflow_id: str,
        status_event: WorkflowStatusEventEnum,
        drop_reason: str | None = None,
    ) -> None:
        """Update the status of a workflow in GitLab.

        Args:
            workflow_id (str): The ID of the workflow to update.
            status_event (WorkflowStatusEventEnum): The status event for the workflow. Can be start, finish or drop.
            drop_reason (str | None): Why the session is dropped; meaningful only with ``drop``, Rails ignores it on
                any other event. A Rails that does not know the value, or the field, records ``api_reported`` and
                still drops the session.

        Raises:
            Exception: If the update request fails.
            ToolException: If HTTP connection fails.
        """
        await self._update_workflow_status_in_remote(
            workflow_id, status_event, drop_reason
        )

        if self.status_update_callback:
            self.status_update_callback(status_event)
