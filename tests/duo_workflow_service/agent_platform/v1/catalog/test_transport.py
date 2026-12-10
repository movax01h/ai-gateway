from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from contract import contract_pb2
from duo_workflow_service.agent_platform.v1.catalog.errors import (
    CatalogFlowUnavailableError,
    CatalogItemsError,
    CatalogItemsFetchError,
)
from duo_workflow_service.agent_platform.v1.catalog.items import AiCatalogAgent
from duo_workflow_service.agent_platform.v1.catalog.transport import (
    FetchedCatalogAgents,
    fetch_catalog_agents,
    fetch_catalog_flow,
    pull_catalog_agents,
    pull_workspace_agents,
)
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse

WORKFLOW_ID = "44"


def _agent_node(**overrides) -> dict:
    return {
        "item_type": "agent",
        "item_id": "53",
        "version": "1.0.0",
        "name": "Code Reviewer",
        "description": "Reviews code.",
        "definition_kind": "inline",
        "definition": {
            "prompt": "You review code.",
            "toolset": ["read_file"],
            "mcp_tools": [],
        },
        **overrides,
    }


def _body(sub_items: list[dict], skipped_reason: str | None = None) -> dict:
    return {
        "schema_version": 1,
        "item": {
            "item_type": "flow",
            "item_id": "7",
            "version": "1.0.0",
            "name": "Parent",
            "description": "A flow.",
            "definition_kind": "inline",
            "definition": {},
            "sub_items": sub_items,
            "sub_items_skipped_reason": skipped_reason,
        },
    }


def _client(status_code: int, body) -> AsyncMock:
    client = AsyncMock()
    client.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=status_code, body=body)
    )
    return client


@pytest.mark.asyncio
async def test_requests_the_catalog_items_of_the_run():
    client = _client(200, _body([]))

    await fetch_catalog_agents(client, WORKFLOW_ID)

    client.aget.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/44/catalog_items",
        parse_json=True,
    )


@pytest.mark.asyncio
async def test_builds_one_agent_per_agent_sub_item():
    client = _client(200, _body([_agent_node(), _agent_node(item_id="54")]))

    fetched = await fetch_catalog_agents(client, WORKFLOW_ID)

    agents = fetched.agents
    assert fetched.skipped_reason is None
    assert [agent.item_id for agent in agents] == ["53", "54"]
    assert agents[0].version == "1.0.0"
    assert agents[0].catalog_name == "Code Reviewer"
    assert agents[0].description == "Reviews code."
    assert agents[0].prompt == "You review code."
    assert agents[0].toolset == ["read_file"]


@pytest.mark.asyncio
async def test_a_missing_toolset_is_empty():
    node = _agent_node(definition={"prompt": "You review code."})
    client = _client(200, _body([node]))

    fetched = await fetch_catalog_agents(client, WORKFLOW_ID)

    assert fetched.agents[0].toolset == []


@pytest.mark.asyncio
async def test_no_sub_items_returns_no_agents():
    client = _client(200, _body([]))

    fetched = await fetch_catalog_agents(client, WORKFLOW_ID)

    assert fetched.agents == []
    assert fetched.skipped_reason is None


@pytest.mark.asyncio
async def test_a_skip_reason_is_returned_with_no_agents():
    client = _client(200, _body([], skipped_reason="custom_agents_disabled"))

    fetched = await fetch_catalog_agents(client, WORKFLOW_ID)

    assert fetched.agents == []
    assert fetched.skipped_reason == "custom_agents_disabled"


@pytest.mark.asyncio
async def test_flow_sub_items_are_ignored():
    flow_node = {"item_type": "flow", "item_id": "9", "version": "1.0.0"}
    client = _client(200, _body([flow_node, _agent_node()]))

    fetched = await fetch_catalog_agents(client, WORKFLOW_ID)

    assert [agent.item_id for agent in fetched.agents] == ["53"]


@pytest.mark.asyncio
async def test_an_error_node_fails_with_the_gitlab_message():
    node = _agent_node(
        definition=None,
        definition_kind=None,
        error={
            "code": "not_visible",
            "message": "Agent 'Code Reviewer' is not visible to flows in this project",
        },
    )
    client = _client(200, _body([node]))

    with pytest.raises(CatalogItemsError, match="is not visible to flows"):
        await fetch_catalog_agents(client, WORKFLOW_ID)


@pytest.mark.asyncio
async def test_an_invalid_agent_fails_with_the_field():
    node = _agent_node(definition={"prompt": "", "toolset": []})
    client = _client(200, _body([node]))

    with pytest.raises(CatalogItemsError, match="prompt"):
        await fetch_catalog_agents(client, WORKFLOW_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 404, 422])
async def test_an_error_status_fails_with_the_gitlab_message(status_code):
    client = _client(status_code, {"message": "Workflow does not run a saved item"})

    with pytest.raises(
        CatalogItemsFetchError,
        match=f"HTTP {status_code}: Workflow does not run a saved item",
    ):
        await fetch_catalog_agents(client, WORKFLOW_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,retryable",
    [
        (403, False),
        (404, False),
        (422, False),
        (408, True),
        (429, True),
        (500, True),
        (503, True),
    ],
)
async def test_an_error_status_says_whether_a_retry_can_pass(status_code, retryable):
    """A 404 or 422 gets the same answer on every turn, so it is not retryable."""
    client = _client(status_code, {"message": "nope"})

    with pytest.raises(CatalogItemsFetchError) as exc_info:
        await fetch_catalog_agents(client, WORKFLOW_ID)

    assert exc_info.value.status_code == status_code
    assert exc_info.value.retryable is retryable


@pytest.mark.asyncio
async def test_a_body_that_is_not_an_object_fails():
    client = _client(200, ["not", "an", "object"])

    with pytest.raises(
        CatalogItemsFetchError, match="expected object, got list"
    ) as exc_info:
        await fetch_catalog_agents(client, WORKFLOW_ID)

    assert exc_info.value.status_code is None
    assert exc_info.value.retryable is False


class TestMalformedResponses:
    """What GitLab should never send.

    Each one fails the run with a typed error, never a raw exception.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"item": None},
            {"item": "not an object"},
            {"item": {"sub_items": None}},
            {"item": {"sub_items": "not a list"}},
            {"item": {"sub_items": {"item_type": "agent"}}},
        ],
        ids=[
            "empty",
            "null-item",
            "string-item",
            "null-sub-items",
            "string-sub-items",
            "dict-sub-items",
        ],
    )
    async def test_a_body_without_a_sub_items_list_yields_no_agents(self, body):
        fetched = await fetch_catalog_agents(_client(200, body), WORKFLOW_ID)

        assert fetched.agents == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "node",
        ["a string", 42, None, ["a", "list"]],
        ids=["string", "int", "null", "list"],
    )
    async def test_a_sub_item_that_is_not_an_object_is_skipped(self, node):
        fetched = await fetch_catalog_agents(
            _client(200, _body([node, _agent_node()])), WORKFLOW_ID
        )

        assert [a.item_id for a in fetched.agents] == ["53"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("overrides", "field"),
        [
            ({"item_id": None}, "item_id"),
            ({"item_id": ""}, "item_id"),
            ({"version": None}, "version"),
            ({"name": None}, "name"),
            ({"description": ""}, "description"),
            ({"definition": None}, "prompt"),
            ({"definition": {}}, "prompt"),
            ({"definition": "You review code."}, "prompt"),
            ({"definition": ["You review code."]}, "prompt"),
            ({"definition": {"prompt": "x", "toolset": "read_file"}}, "toolset"),
            ({"definition": {"prompt": "x", "toolset": [1]}}, "toolset"),
        ],
        ids=[
            "null-id",
            "blank-id",
            "null-version",
            "null-name",
            "blank-description",
            "null-definition",
            "empty-definition",
            "string-definition",
            "list-definition",
            "string-toolset",
            "int-tool",
        ],
    )
    async def test_an_agent_missing_a_field_names_it(self, overrides, field):
        client = _client(200, _body([_agent_node(**overrides)]))

        with pytest.raises(CatalogItemsError, match=field):
            await fetch_catalog_agents(client, WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_an_error_node_without_a_message_still_names_the_agent(self):
        node = _agent_node(definition=None, error={"code": "not_found"})

        with pytest.raises(CatalogItemsError, match="Code Reviewer.*53.*not_found"):
            await fetch_catalog_agents(_client(200, _body([node])), WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_an_error_node_without_a_name_is_named_by_its_id(self):
        """GitLab leaves the name out when the user may not see the agent."""
        node = {
            "item_type": "agent",
            "item_id": "53",
            "version": "1.0.0",
            "error": {"code": "unknown_item", "message": "Agent 53 was not found"},
        }

        with pytest.raises(CatalogItemsError, match="'53' \\(53\\).*not found"):
            await fetch_catalog_agents(_client(200, _body([node])), WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_an_error_node_that_is_not_an_object_still_fails(self):
        node = _agent_node(definition=None, error="refused")

        with pytest.raises(CatalogItemsError):
            await fetch_catalog_agents(_client(200, _body([node])), WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_an_error_status_with_a_non_object_body(self):
        client = _client(500, "<html>Internal Server Error</html>")

        with pytest.raises(CatalogItemsFetchError, match="HTTP 500"):
            await fetch_catalog_agents(client, WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_an_error_status_with_an_empty_body(self):
        client = _client(502, None)

        with pytest.raises(CatalogItemsFetchError, match="HTTP 502"):
            await fetch_catalog_agents(client, WORKFLOW_ID)

    @pytest.mark.asyncio
    async def test_a_transport_failure_is_not_swallowed(self):
        client = AsyncMock()
        client.aget = AsyncMock(side_effect=ConnectionError("boom"))

        with pytest.raises(ConnectionError):
            await fetch_catalog_agents(client, WORKFLOW_ID)


FLOW_DEFINITION = {
    "version": "v1",
    "environment": "ambient",
    "components": [],
}


def _flow_body(definition, sub_items=()) -> dict:
    body = _body(list(sub_items))
    body["item"]["definition"] = definition
    return body


@pytest.mark.asyncio
async def test_flow_fetch_reads_the_definition_and_agents_from_one_request():
    client = _client(200, _flow_body(FLOW_DEFINITION, [_agent_node()]))

    fetched = await fetch_catalog_flow(client, WORKFLOW_ID)

    client.aget.assert_called_once_with(
        path="/api/v4/ai/duo_workflows/workflows/44/catalog_items",
        parse_json=True,
    )
    assert fetched.definition == FLOW_DEFINITION
    assert [agent.item_id for agent in fetched.agents.agents] == ["53"]
    assert fetched.agents.skipped_reason is None


@pytest.mark.asyncio
async def test_flow_fetch_keeps_the_skip_reason():
    body = _flow_body(FLOW_DEFINITION)
    body["item"]["sub_items_skipped_reason"] = "custom_agents_disabled"
    client = _client(200, body)

    fetched = await fetch_catalog_flow(client, WORKFLOW_ID)

    assert fetched.agents.agents == []
    assert fetched.agents.skipped_reason == "custom_agents_disabled"


@pytest.mark.asyncio
async def test_flow_fetch_on_a_gitlab_without_the_endpoint_fails_clearly():
    """An older GitLab answers 404 for the unknown route."""
    client = _client(404, {"message": "404 Not Found"})

    with pytest.raises(CatalogFlowUnavailableError) as exc_info:
        await fetch_catalog_flow(client, WORKFLOW_ID)

    error = exc_info.value
    assert error.ui_message == CatalogFlowUnavailableError.UI_MESSAGE
    assert "too old" in error.ui_message
    assert "HTTP 404" in error.internal_detail
    assert "404" not in error.ui_message


@pytest.mark.asyncio
@pytest.mark.parametrize("definition", [None, {}, "v1", []])
async def test_flow_fetch_without_a_root_definition_fails_clearly(definition):
    client = _client(200, _flow_body(definition))

    with pytest.raises(CatalogFlowUnavailableError, match="too old") as exc_info:
        await fetch_catalog_flow(client, WORKFLOW_ID)

    assert "no root definition" in exc_info.value.internal_detail
    # The server reads last_error from __cause__; a cause with no status maps the run to
    # INTERNAL (a malformed 2xx body is a server fault) instead of leaving it UNKNOWN.
    cause = exc_info.value.__cause__
    assert isinstance(cause, CatalogItemsFetchError)
    assert cause.status_code is None


@pytest.mark.asyncio
async def test_flow_fetch_without_an_item_fails_clearly():
    client = _client(200, {"schema_version": 1})

    with pytest.raises(CatalogFlowUnavailableError):
        await fetch_catalog_flow(client, WORKFLOW_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 500])
async def test_flow_fetch_keeps_gitlab_refusals_other_than_404(status_code):
    client = _client(status_code, {"message": "nope"})

    with pytest.raises(CatalogItemsFetchError, match=f"HTTP {status_code}: nope"):
        await fetch_catalog_flow(client, WORKFLOW_ID)


@pytest.mark.asyncio
async def test_flow_fetch_refuses_a_refused_agent():
    node = _agent_node(error={"code": "not_found", "message": "Agent not found"})
    client = _client(200, _flow_body(FLOW_DEFINITION, [node]))

    with pytest.raises(CatalogItemsError, match="Agent not found"):
        await fetch_catalog_flow(client, WORKFLOW_ID)


@pytest.mark.asyncio
async def test_agent_fetch_keeps_404_as_a_fetch_error():
    """The agent fetch of an inline flow does not change: a 404 is not a missing flow there."""
    client = _client(404, {"message": "404 Not Found"})

    with pytest.raises(CatalogItemsFetchError) as exc_info:
        await fetch_catalog_agents(client, WORKFLOW_ID)

    assert not isinstance(exc_info.value, CatalogFlowUnavailableError)


# The PullAiCatalogItems action.

_PULLED_FIELDS: dict[str, Any] = {
    "item_id": "53",
    "version": "1.0.0",
    "name": "Code Reviewer",
    "description": "Reviews code.",
    "prompt": "You review code.",
    "toolset": ["read_file"],
}
PULLED_AGENT = contract_pb2.AiCatalogAgent(**_PULLED_FIELDS)
SERVED = FetchedCatalogAgents(agents=[AiCatalogAgent.model_validate(_PULLED_FIELDS)])

WORKSPACE_AGENT: dict[str, Any] = {
    "name": "e2e-greeter",
    "description": "Greets the user.",
    "toolset": ["read_file"],
    "prompt": "Reply with one sentence.",
}

# Answers without AI Catalog items: an action error, as for a stopped session, and another answer type.
_EXECUTOR_ERROR = contract_pb2.ActionResponse(
    plainTextResponse=contract_pb2.PlainTextResponse(error="The session was stopped")
)
_OTHER_ANSWER = contract_pb2.ActionResponse(
    plainTextResponse=contract_pb2.PlainTextResponse(response="Done")
)


def _outbox(
    *answers: contract_pb2.AiCatalogItems | contract_pb2.ActionResponse,
) -> MagicMock:
    """Return an outbox whose executor answers each pull with the next of these answers.

    AI Catalog items answer the pull. An action response is the executor's whole answer.
    """
    outbox = MagicMock()
    outbox.put_action_and_wait_for_response = AsyncMock(
        side_effect=[
            contract_pb2.ClientEvent(
                actionResponse=(
                    answer
                    if isinstance(answer, contract_pb2.ActionResponse)
                    else contract_pb2.ActionResponse(aiCatalogItems=answer)
                )
            )
            for answer in answers
        ]
    )
    return outbox


@pytest.fixture(name="mock_tenacity_sleep")
def mock_tenacity_sleep_fixture():
    """Skip the 3s, 9s and 27s waits between retries."""
    with patch("asyncio.sleep", new=AsyncMock(return_value=None)) as sleep:
        yield sleep


def _pulls(outbox: MagicMock) -> list[contract_pb2.PullAiCatalogItems]:
    return [
        call.args[0].pullAiCatalogItems
        for call in outbox.put_action_and_wait_for_response.call_args_list
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "fetched"),
    [
        (
            contract_pb2.AiCatalogItems(
                status_code=200, ai_catalog_agents=[PULLED_AGENT]
            ),
            SERVED,
        ),
        (
            contract_pb2.AiCatalogItems(
                status_code=200, skipped_reason="feature_flag_disabled"
            ),
            FetchedCatalogAgents(skipped_reason="feature_flag_disabled"),
        ),
    ],
    ids=["served", "skipped"],
)
async def test_agent_pull_returns_what_gitlab_served(answer, fetched):
    outbox = _outbox(answer)

    assert await pull_catalog_agents(outbox, WORKFLOW_ID) == fetched
    assert _pulls(outbox) == [contract_pb2.PullAiCatalogItems()]


@pytest.mark.asyncio
async def test_a_pulled_refused_agent_fails_with_the_gitlab_message():
    refused = contract_pb2.AiCatalogAgent(
        item_id="53",
        version="1.0.0",
        name="Code Reviewer",
        error="Not found or no access",
    )
    outbox = _outbox(
        contract_pb2.AiCatalogItems(status_code=200, ai_catalog_agents=[refused])
    )

    with pytest.raises(
        CatalogItemsError,
        match=r"AI Catalog agent 'Code Reviewer' \(53\) was refused: Not found or no access",
    ):
        await pull_catalog_agents(outbox, WORKFLOW_ID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_tenacity_sleep")
@pytest.mark.parametrize(
    ("answers", "status_code", "error"),
    [
        (
            [contract_pb2.AiCatalogItems(status_code=404, error="Not found")],
            404,
            "404: Not found",
        ),
        (
            [contract_pb2.AiCatalogItems(status_code=500, error="Not found")] * 4,
            500,
            "500: Not found",
        ),
        ([contract_pb2.AiCatalogItems(error="Not found")], None, "0: Not found"),
        (
            [contract_pb2.AiCatalogItems(status_code=200, error="Not found")],
            None,
            "200: Not found",
        ),
        ([_EXECUTOR_ERROR], None, "0: Action error: The session was stopped"),
        (
            [_OTHER_ANSWER],
            None,
            "0: The executor did not answer the pull with AI Catalog items",
        ),
    ],
    ids=[
        "refused",
        "server error after the retries",
        "no usable answer",
        "failed after a 2xx",
        "action error",
        "another answer type",
    ],
)
async def test_a_failed_agent_pull_fails_with_the_status(answers, status_code, error):
    outbox = _outbox(*answers)

    with pytest.raises(CatalogItemsFetchError) as raised:
        await pull_catalog_agents(outbox, WORKFLOW_ID)

    assert str(raised.value) == (
        f"The AI Catalog items pull for workflow {WORKFLOW_ID} failed with status {error}"
    )
    assert raised.value.status_code == status_code
    assert len(_pulls(outbox)) == len(answers)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_tenacity_sleep")
@pytest.mark.parametrize("status_code", [401, 429, 503])
async def test_a_pull_retries_a_retryable_status(status_code):
    outbox = _outbox(
        contract_pb2.AiCatalogItems(status_code=status_code, error="Try again"),
        contract_pb2.AiCatalogItems(status_code=200, ai_catalog_agents=[PULLED_AGENT]),
    )

    assert await pull_catalog_agents(outbox, WORKFLOW_ID) == SERVED
    assert len(_pulls(outbox)) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_tenacity_sleep")
async def test_a_pull_the_executor_never_answers_times_out_on_every_attempt(
    monkeypatch,
):
    monkeypatch.setenv("DUO_WORKFLOW_EXECUTOR_HTTP__REST_TIMEOUT_SECONDS", "0.01")
    outbox = Outbox()

    with pytest.raises(
        CatalogItemsFetchError, match="did not answer the pull within 0.01 seconds"
    ) as raised:
        await pull_catalog_agents(outbox, WORKFLOW_ID)

    assert raised.value.status_code is None
    # Each attempt was sent, and none is left waiting for an answer.
    assert outbox._queue.qsize() == 4
    assert outbox._action_response == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served", "agents"),
    [([contract_pb2.WorkspaceAgent(**WORKSPACE_AGENT)], [WORKSPACE_AGENT]), ([], [])],
    ids=["agents", "an empty list, which is an answer"],
)
async def test_workspace_pull_returns_the_agents_in_the_start_request_shape(
    served, agents
):
    outbox = _outbox(contract_pb2.AiCatalogItems(workspace_agents=served))

    assert await pull_workspace_agents(outbox, WORKFLOW_ID) == agents
    assert _pulls(outbox) == [contract_pb2.PullAiCatalogItems(workspace_agents=True)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_tenacity_sleep")
@pytest.mark.parametrize(
    "answers",
    [
        [contract_pb2.AiCatalogItems(status_code=500, error="Gitaly unavailable")] * 4,
        [contract_pb2.AiCatalogItems(error="The client does not serve them")],
        [_EXECUTOR_ERROR],
        [_OTHER_ANSWER],
    ],
    ids=[
        "GitLab error after the retries",
        "client error",
        "action error",
        "another answer type",
    ],
)
async def test_workspace_pull_returns_none_without_an_answer(answers):
    outbox = _outbox(*answers)

    assert await pull_workspace_agents(outbox, WORKFLOW_ID) is None
    assert len(_pulls(outbox)) == len(answers)
