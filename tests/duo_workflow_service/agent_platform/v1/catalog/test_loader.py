import json
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph

from contract import contract_pb2
from duo_workflow_service.agent_platform.v1.catalog import (
    AiCatalogAgent,
    CatalogAgentsUnavailableError,
    CatalogItemRef,
    CatalogItems,
    CatalogItemsError,
    CatalogItemsFetchError,
    CatalogItemSource,
    CatalogItemType,
)
from duo_workflow_service.agent_platform.v1.catalog.loader import load_catalog_items
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.checkpointer.gitlab_workflow_utils import compress_checkpoint
from duo_workflow_service.errors.typing import (
    InvalidRequestException,
    NotifiableAgentException,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from lib.context import client_capabilities, gitlab_version

AI_CATALOG = CatalogItemRef(
    source=CatalogItemSource.AI_CATALOG,
    item_type=CatalogItemType.AGENT,
    item_id="53",
    version="1.0.0",
)
WORKSPACE = CatalogItemRef(
    source=CatalogItemSource.WORKSPACE,
    item_type=CatalogItemType.AGENT_TEMPLATE,
    item_id="*",
)

_CATALOG_AGENT: dict[str, Any] = {
    "item_id": "53",
    "version": "1.0.0",
    "name": "Code Reviewer",
    "description": "Reviews code.",
    "prompt": "You review code.",
    "toolset": ["read_file"],
}
CATALOG_AGENT = AiCatalogAgent.model_validate(_CATALOG_AGENT)
# The answer to the AI Catalog agents pull.
SERVED = contract_pb2.AiCatalogItems(
    status_code=200,
    ai_catalog_agents=[contract_pb2.AiCatalogAgent(**_CATALOG_AGENT)],
)
# The same agent as the catalog items endpoint serves it.
AGENT_NODE = {
    "item_type": "agent",
    "item_id": "53",
    "version": "1.0.0",
    "name": "Code Reviewer",
    "description": "Reviews code.",
    "definition": {"prompt": "You review code.", "toolset": ["read_file"]},
}

# The start request's items, whose workspace agents the session's own replace.
REQUEST = CatalogItems.from_payload(
    {
        "workspace_agents": [
            {"name": "starter", "description": "Starts.", "prompt": "You start."}
        ]
    }
)
# The session's workspace agents, in the shape a start request sends them.
TESTER: dict[str, Any] = {
    "name": "tester",
    "description": "Runs tests.",
    "toolset": ["read_file"],
    "prompt": "You run tests.",
}
# The answer to the workspace agents pull.
PULLED = contract_pb2.AiCatalogItems(
    workspace_agents=[contract_pb2.WorkspaceAgent(**TESTER)]
)


@pytest.fixture(name="pulls")
def pulls_fixture() -> bool:
    """Whether the stream has ``pull_ai_catalog_items``.

    A test that parametrizes ``pulls`` overrides it.
    """
    return True


@pytest.fixture(name="stream_capabilities", autouse=True)
def stream_capabilities_fixture(pulls: bool):
    """Declare the stream's capabilities, on a GitLab version that forwards them."""
    capabilities_token = client_capabilities.set(
        {"pull_ai_catalog_items"} if pulls else set()
    )
    version_token = gitlab_version.set("19.4.0")
    yield
    gitlab_version.reset(version_token)
    client_capabilities.reset(capabilities_token)


def _outbox(*answers: contract_pb2.AiCatalogItems) -> MagicMock:
    """An executor stream that answers each PullAiCatalogItems action with the next of ``answers``."""
    outbox = MagicMock()
    outbox.put_action_and_wait_for_response = AsyncMock(
        side_effect=[
            contract_pb2.ClientEvent(
                actionResponse=contract_pb2.ActionResponse(aiCatalogItems=answer)
            )
            for answer in answers
        ]
    )
    return outbox


def _pulls(outbox: MagicMock) -> list[contract_pb2.PullAiCatalogItems]:
    """The PullAiCatalogItems actions sent on the stream, in order."""
    return [
        sent.args[0].pullAiCatalogItems
        for sent in outbox.put_action_and_wait_for_response.call_args_list
    ]


def _client(*responses: GitLabHttpResponse) -> MagicMock:
    """A GitLab client that answers each GET with the next of ``responses``."""
    client = MagicMock()
    client.aget = AsyncMock(side_effect=list(responses))
    return client


def _fetched(*sub_items: dict[str, Any]) -> GitLabHttpResponse:
    return GitLabHttpResponse(
        status_code=200, body={"item": {"sub_items": list(sub_items)}}
    )


def _saved(workspace_agents, compressed=True):
    """A latest checkpoint whose flow state saved ``workspace_agents``, as GitLab sends it."""
    checkpoint = {
        "channel_values": {
            # The default object hook cannot rebuild this message, so only a reader that leaves messages alone gets
            # to the agents.
            "conversation_history": {
                "agent": [
                    {"type": "AIMessage", "content": "hi", "tool_calls": "no list"}
                ]
            },
            "ai_catalog": {"workspace_agents": workspace_agents},
        }
    }
    if compressed:
        return {"compressedCheckpoint": compress_checkpoint(checkpoint)}
    return {"checkpoint": json.dumps(checkpoint)}


async def _load(
    outbox: MagicMock,
    client: Optional[MagicMock] = None,
    *,
    include: list[CatalogItemRef],
    registry_flow: bool = True,
    latest_checkpoint: Optional[dict[str, Any]] = None,
) -> CatalogItems:
    """Load the catalog items of a registry flow's session onto the start request's."""
    return await load_catalog_items(
        REQUEST,
        outbox=outbox,
        http_client=client or _client(),
        workflow_id="44",
        include=include,
        registry_flow=registry_flow,
        latest_checkpoint=latest_checkpoint,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pulls", "answers", "responses", "expected"),
    [
        (True, [SERVED], [], REQUEST.with_ai_catalog_agents([CATALOG_AGENT])),
        (
            True,
            [
                contract_pb2.AiCatalogItems(
                    status_code=200, skipped_reason="custom_agents_disabled"
                )
            ],
            [],
            REQUEST.with_ai_catalog_agents([], "custom_agents_disabled"),
        ),
        (
            False,
            [],
            [_fetched(AGENT_NODE)],
            REQUEST.with_ai_catalog_agents([CATALOG_AGENT]),
        ),
    ],
    ids=["pulled", "a skipped pull", "fetched"],
)
async def test_the_ai_catalog_agents_are_pulled_on_a_stream_that_answers_the_pull_and_fetched_otherwise(
    answers, responses, expected
):
    outbox, client = _outbox(*answers), _client(*responses)

    loaded = await _load(outbox, client, include=[AI_CATALOG])

    assert loaded == expected
    # Nothing else is sent: the flow does not include workspace agents.
    assert _pulls(outbox) == [contract_pb2.PullAiCatalogItems()] * len(answers)
    assert client.aget.await_args_list == [
        call(
            path="/api/v4/ai/duo_workflows/workflows/44/catalog_items", parse_json=True
        )
    ] * len(responses)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pulls", "answers", "responses", "cause", "ui_message"),
    [
        (
            True,
            [
                contract_pb2.AiCatalogItems(
                    status_code=200,
                    ai_catalog_agents=[
                        contract_pb2.AiCatalogAgent(item_id="53", error="not_found")
                    ],
                )
            ],
            [],
            CatalogItemsError,
            CatalogAgentsUnavailableError.REFUSED_MESSAGE,
        ),
        (
            True,
            [contract_pb2.AiCatalogItems(error="GitLab did not answer")],
            [],
            CatalogItemsFetchError,
            CatalogAgentsUnavailableError.FETCH_FAILED_MESSAGE,
        ),
        (
            False,
            [],
            [_fetched({"item_type": "agent", "item_id": "53", "error": "not_found"})],
            CatalogItemsError,
            CatalogAgentsUnavailableError.REFUSED_MESSAGE,
        ),
        (
            False,
            [],
            [GitLabHttpResponse(status_code=503, body={"message": "upstream down"})],
            CatalogItemsFetchError,
            CatalogAgentsUnavailableError.FETCH_FAILED_MESSAGE,
        ),
        (
            False,
            [],
            [GitLabHttpResponse(status_code=404, body={"message": "404 Not Found"})],
            CatalogItemsFetchError,
            CatalogAgentsUnavailableError.REFUSED_MESSAGE,
        ),
        (
            # GitLab answered 2xx with a malformed body. A server fault, not the catalog's own answer, so the run asks
            # the user to try again.
            False,
            [],
            [GitLabHttpResponse(status_code=200, body=[])],
            CatalogItemsFetchError,
            CatalogAgentsUnavailableError.FETCH_FAILED_MESSAGE,
        ),
    ],
    ids=[
        "a pulled agent refused",
        "a failed pull",
        "a fetched agent refused",
        "a server error",
        "not found",
        "a malformed body",
    ],
)
async def test_ai_catalog_agents_that_cannot_load_stop_the_flow_with_a_static_message(
    answers, responses, cause, ui_message
):
    with pytest.raises(CatalogAgentsUnavailableError) as raised:
        await _load(_outbox(*answers), _client(*responses), include=[AI_CATALOG])

    assert raised.value.ui_message == ui_message
    assert isinstance(raised.value.__cause__, cause)
    assert raised.value.internal_detail == str(raised.value.__cause__)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("latest_checkpoint", "pulls_sent"),
    [
        (
            None,
            [
                contract_pb2.PullAiCatalogItems(),
                contract_pb2.PullAiCatalogItems(workspace_agents=True),
            ],
        ),
        (_saved([TESTER]), [contract_pb2.PullAiCatalogItems()]),
    ],
    ids=["the first turn", "a later turn"],
)
async def test_the_ai_catalog_agents_load_first_on_every_turn(
    latest_checkpoint, pulls_sent
):
    outbox = _outbox(SERVED, PULLED)

    loaded = await _load(
        outbox, include=[AI_CATALOG, WORKSPACE], latest_checkpoint=latest_checkpoint
    )

    assert _pulls(outbox) == pulls_sent
    assert loaded == REQUEST.with_ai_catalog_agents(
        [CATALOG_AGENT]
    ).with_workspace_agents([TESTER])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "compressed"),
    [([TESTER], True), ([TESTER], False), ([], True)],
    ids=["compressed", "plain JSON", "an empty save"],
)
async def test_a_later_turn_binds_the_saved_workspace_agents_without_a_pull(
    saved, compressed
):
    outbox = _outbox()

    loaded = await _load(
        outbox, include=[WORKSPACE], latest_checkpoint=_saved(saved, compressed)
    )

    assert _pulls(outbox) == []
    # Bound in place of the start request's, and saved again by every entry of this turn.
    assert loaded == REQUEST.with_workspace_agents(saved)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "latest_checkpoint",
    [
        None,
        {"checkpoint": json.dumps({"channel_values": {"status": "Running"}})},
        _saved({}),
        _saved([{**TESTER, "name": ""}]),
        {"checkpoint": "not json"},
        {"checkpoint": "[]"},
        {"compressedCheckpoint": "bm90IHpsaWI="},
        {"checkpoint": None},
        {"threadTs": "1"},
    ],
    ids=[
        "the first turn",
        "nothing saved",
        "not a list",
        "no longer valid",
        "not json",
        "not an object",
        "not zlib",
        "null checkpoint",
        "no checkpoint field",
    ],
)
async def test_a_turn_without_usable_saved_workspace_agents_pulls_them(
    latest_checkpoint,
):
    outbox = _outbox(PULLED)

    loaded = await _load(
        outbox, include=[WORKSPACE], latest_checkpoint=latest_checkpoint
    )

    assert _pulls(outbox) == [contract_pb2.PullAiCatalogItems(workspace_agents=True)]
    assert loaded == REQUEST.with_workspace_agents([TESTER])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pulls", "include", "registry_flow"),
    [(True, [], True), (False, [WORKSPACE], True), (True, [WORKSPACE], False)],
    ids=["no catalog references", "no pull capability", "not a registry flow"],
)
async def test_a_flow_loads_no_items_it_does_not_take(include, registry_flow):
    outbox, client = _outbox(), _client()

    # A save a flow that takes workspace agents would bind.
    loaded = await _load(
        outbox,
        client,
        include=include,
        registry_flow=registry_flow,
        latest_checkpoint=_saved([TESTER]),
    )

    assert loaded is REQUEST
    assert _pulls(outbox) == []
    client.aget.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_pull_keeps_the_start_request_agents_and_saves_nothing():
    outbox = _outbox(
        contract_pb2.AiCatalogItems(error="The client does not serve them")
    )

    loaded = await _load(outbox, include=[WORKSPACE])

    assert _pulls(outbox) == [contract_pb2.PullAiCatalogItems(workspace_agents=True)]
    # Nothing to save, so the next turn pulls again.
    assert loaded is REQUEST
    assert loaded.saved_state is None


@pytest.mark.asyncio
async def test_an_invalid_pulled_agent_ends_the_call_with_invalid_argument():
    outbox = _outbox(
        contract_pb2.AiCatalogItems(
            workspace_agents=[contract_pb2.WorkspaceAgent(**{**TESTER, "name": ""})]
        )
    )

    with pytest.raises(NotifiableAgentException) as raised:
        await _load(outbox, include=[WORKSPACE])

    # The agents came over the network, so the UI gets a fixed message and the detail stays in the logs.
    assert raised.value.ui_message == (
        "A workspace agent is not valid. Fix it and try again."
    )
    assert raised.value.internal_detail == "Workspace agent 1: the name is missing."
    assert isinstance(raised.value.__cause__, InvalidRequestException)
    assert str(raised.value.__cause__) == raised.value.internal_detail


@pytest.mark.asyncio
async def test_a_later_turn_binds_the_agents_the_first_turn_saved_in_its_flow_state():
    first = await _load(_outbox(PULLED), include=[WORKSPACE])
    builder = StateGraph(FlowState)
    builder.add_node("agent", lambda state: {})
    builder.add_edge(START, "agent")
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "44"}}
    # What a flow's entries save, in the checkpoint GitLab keeps compressed.
    await builder.compile(checkpointer=saver).ainvoke(
        {"ai_catalog": first.saved_state}, config
    )
    checkpoint = (await saver.aget_tuple(config)).checkpoint
    outbox = _outbox()

    later = await _load(
        outbox,
        include=[WORKSPACE],
        latest_checkpoint={"compressedCheckpoint": compress_checkpoint(checkpoint)},
    )

    assert _pulls(outbox) == []
    assert later == first
