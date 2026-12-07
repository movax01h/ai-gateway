from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException

from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.status_updater.gitlab_status_updater import (
    BadStatusEvent,
    ForbiddenStatusEvent,
    GitLabStatusUpdater,
    SessionAlreadyStopped,
)


@pytest.fixture(name="http_client")
def http_client_fixture():
    return AsyncMock()


@pytest.fixture(name="gitlab_status_updater")
def gitlab_status_updater_fixture(http_client):
    return GitLabStatusUpdater(http_client)


@pytest.mark.asyncio
async def test_get_workflow_status(gitlab_status_updater):
    data = {"id": 391, "status": "running"}
    mock_response = GitLabHttpResponse(
        status_code=200,
        body=data,
    )
    gitlab_status_updater._client.aget = AsyncMock(return_value=mock_response)

    result = await gitlab_status_updater.get_workflow_status(workflow_id="391")

    gitlab_status_updater._client.aget.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/391",
        parse_json=True,
    )

    assert result == "running"


@pytest.mark.asyncio
async def test_update_workflow_status(gitlab_status_updater):
    gitlab_status_updater._client.apatch = AsyncMock(
        return_value=GitLabHttpResponse(
            status_code=200, body={"workflow": {"id": 391, "status": 3}}
        )
    )

    result = await gitlab_status_updater.update_workflow_status(
        workflow_id="391", status_event=WorkflowStatusEventEnum.DROP
    )

    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "drop_reason,expected_body",
    [
        (None, '{"status_event": "drop"}'),
        ("token_rejected", '{"status_event": "drop", "drop_reason": "token_rejected"}'),
    ],
)
async def test_update_workflow_status_sends_drop_reason_only_when_given(
    gitlab_status_updater, drop_reason, expected_body
):
    gitlab_status_updater._client.apatch = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body={})
    )

    await gitlab_status_updater.update_workflow_status(
        workflow_id="391",
        status_event=WorkflowStatusEventEnum.DROP,
        drop_reason=drop_reason,
    )

    gitlab_status_updater._client.apatch.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/391",
        body=expected_body,
        parse_json=True,
    )


@pytest.mark.asyncio
async def test_update_workflow_status_when_response_error(gitlab_status_updater):
    gitlab_status_updater._client.apatch = AsyncMock(
        return_value={
            "status": 400,
            "message": "Can not drop workflow that has status failed",
        }
    )

    with pytest.raises(Exception):
        result = await gitlab_status_updater.update_workflow_status(
            workflow_id="391", status_event="drop"
        )

        assert result is None


@pytest.mark.asyncio
async def test_update_workflow_status_http_connection_error(gitlab_status_updater):
    gitlab_status_updater._client.apatch = AsyncMock(
        side_effect=ToolException("Connection refused")
    )

    with pytest.raises(Exception, match="Connection refused"):
        await gitlab_status_updater.update_workflow_status(
            workflow_id="391", status_event=WorkflowStatusEventEnum.START
        )

    gitlab_status_updater._client.apatch.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/391",
        body='{"status_event": "start"}',
        parse_json=True,
    )


@pytest.mark.asyncio
async def test_update_workflow_status_when_403_response_error(gitlab_status_updater):
    gitlab_status_updater._client.apatch = AsyncMock(
        return_value=GitLabHttpResponse(
            status_code=403, body={"message": "Unauthorized"}
        )
    )

    with pytest.raises(ForbiddenStatusEvent):
        result = await gitlab_status_updater.update_workflow_status(
            workflow_id="391", status_event=WorkflowStatusEventEnum.START
        )

        assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_lookup,expected_error",
    [
        (
            AsyncMock(
                return_value=GitLabHttpResponse(
                    status_code=200, body={"id": 391, "status": "stopped"}
                )
            ),
            SessionAlreadyStopped,
        ),
        (
            AsyncMock(
                return_value=GitLabHttpResponse(
                    status_code=200, body={"id": 391, "status": "failed"}
                )
            ),
            BadStatusEvent,
        ),
        (AsyncMock(side_effect=ToolException("Connection refused")), BadStatusEvent),
    ],
)
async def test_update_workflow_status_when_400_response_error(
    gitlab_status_updater, status_lookup, expected_error
):
    gitlab_status_updater._client.apatch = AsyncMock(
        return_value=GitLabHttpResponse(
            status_code=400,
            body={"message": "Can not retry workflow that has status stopped"},
        )
    )
    gitlab_status_updater._client.aget = status_lookup

    with pytest.raises(BadStatusEvent) as exc_info:
        await gitlab_status_updater.update_workflow_status(
            workflow_id="391", status_event=WorkflowStatusEventEnum.RETRY
        )

    assert type(exc_info.value) is expected_error
    assert exc_info.value.status_event == WorkflowStatusEventEnum.RETRY
    gitlab_status_updater._client.aget.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/391",
        parse_json=True,
    )
