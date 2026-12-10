"""Load the catalog items a flow binds each turn.

AI Catalog agents load on every turn. Workspace agents load on a session's first turn, every entry saves them under the
``ai_catalog`` state key, and later turns read them back from the latest checkpoint, so a session keeps the agents of
its first pull.
"""

import zlib
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import structlog

from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.v1.catalog.errors import (
    CatalogAgentsUnavailableError,
    CatalogItemsError,
    CatalogItemsFetchError,
)
from duo_workflow_service.agent_platform.v1.catalog.items import CatalogItems
from duo_workflow_service.agent_platform.v1.catalog.sources import (
    CatalogItemRef,
    CatalogItemSource,
)
from duo_workflow_service.agent_platform.v1.catalog.transport import (
    PULL_AI_CATALOG_ITEMS_CAPABILITY,
    fetch_catalog_agents,
    pull_catalog_agents,
    pull_workspace_agents,
)
from duo_workflow_service.agent_platform.v1.state.base import (
    AiCatalogState,
    FlowStateKeys,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    decode_gitlab_checkpoint_payload,
)
from duo_workflow_service.client_capabilities import is_client_capable
from duo_workflow_service.errors.typing import InvalidRequestException
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.gitlab.http_client import GitlabHttpClient

__all__ = ["load_catalog_items"]

logger = structlog.stdlib.get_logger(__name__)

_INVALID_WORKSPACE_AGENTS_MESSAGE = (
    "A workspace agent is not valid. Fix it and try again."
)


async def load_catalog_items(
    items: CatalogItems,
    *,
    outbox: Outbox,
    http_client: GitlabHttpClient,
    workflow_id: str,
    include: Sequence[CatalogItemRef],
    registry_flow: bool,
    latest_checkpoint: Optional[Mapping[str, Any]],
) -> CatalogItems:
    """Return the start request's ``items`` with the flow's catalog items loaded in place.

    Args:
        items: The start request's items.
        outbox: The run's stream to its executor, which answers the pulls.
        http_client: The client that fetches the AI Catalog agents when the stream does not answer the pull.
        workflow_id: The session.
        include: The flow's ``include`` entries. Only the sources they name load.
        registry_flow: Whether the flow comes from the registry. Only a registry flow loads workspace agents.
        latest_checkpoint: The ``latest_checkpoint`` entry from the workflow config, still encoded, or ``None``.

    Returns:
        The items, keeping the workspace agents a session pulled or saved for its flow state to save.

    Raises:
        CatalogAgentsUnavailableError: If the AI Catalog agents cannot be fetched or used.
        NotifiableAgentException: If a pulled workspace agent is not valid.
    """
    sources = {ref.source for ref in include}
    if CatalogItemSource.AI_CATALOG in sources:
        items = await _load_ai_catalog_agents(items, outbox, http_client, workflow_id)
    # Only a registry flow takes workspace agents: the Duo CLI sends them to no other flow.
    if registry_flow and CatalogItemSource.WORKSPACE in sources:
        items = await _load_workspace_agents(
            items, outbox, workflow_id, latest_checkpoint
        )
    return items


async def _load_ai_catalog_agents(
    items: CatalogItems,
    outbox: Outbox,
    http_client: GitlabHttpClient,
    workflow_id: str,
) -> CatalogItems:
    """Bind the AI Catalog agents the flow references, pulled when the stream answers the pull, or fetched.

    GitLab resolves the agents from the saved flow's dependency rows and checks each one for the current user. They load
    on every turn: a pinned version cannot change, but it can be unpublished or become unreadable between turns.
    """
    try:
        if is_client_capable(PULL_AI_CATALOG_ITEMS_CAPABILITY):
            fetched = await pull_catalog_agents(outbox, workflow_id)
        else:
            fetched = await fetch_catalog_agents(http_client, workflow_id)
    except (CatalogItemsFetchError, CatalogItemsError) as exc:
        raise CatalogAgentsUnavailableError.from_error(exc) from exc
    return items.with_ai_catalog_agents(fetched.agents, fetched.skipped_reason)


async def _load_workspace_agents(
    items: CatalogItems,
    outbox: Outbox,
    workflow_id: str,
    latest_checkpoint: Optional[Mapping[str, Any]],
) -> CatalogItems:
    """Bind the saved workspace agents in place of the start request's, or pull them when none are usable.

    A failed pull keeps the start request's agents and saves nothing, so the next turn pulls again. So does the turn
    after a retry that pulled, as a retry has no input to save with.
    """
    if not is_client_capable(PULL_AI_CATALOG_ITEMS_CAPABILITY):
        return items

    agents = _saved_ai_catalog(latest_checkpoint).get("workspace_agents")
    source = "saved"
    if agents is None:
        agents = await pull_workspace_agents(outbox, workflow_id)
        source = "pulled"
    if agents is None:
        return items

    try:
        items = items.with_workspace_agents(agents)
    except CatalogItemsError as exc:
        # The cause ends the call with INVALID_ARGUMENT and the validation error. The UI shows a fixed message,
        # since the agents came over the network.
        raise NotifiableAgentException(
            _INVALID_WORKSPACE_AGENTS_MESSAGE, internal_detail=str(exc)
        ) from InvalidRequestException(str(exc))
    logger.info("Bound workspace agents", source=source, agent_count=len(agents))
    return items


def _saved_ai_catalog(raw_checkpoint: Optional[Mapping[str, Any]]) -> AiCatalogState:
    """Return the items an earlier turn saved that still pass validation.

    A kind the checkpoint did not save, cannot be read, or no longer passes validation is left out, so the turn loads it
    again.
    """
    if not raw_checkpoint:
        return {}

    try:
        # Plain dicts: rebuilding the session's messages is the costly part, and the items need none of it.
        saved = (
            decode_gitlab_checkpoint_payload(raw_checkpoint, object_hook=None)
            .get("channel_values", {})
            .get(FlowStateKeys.AI_CATALOG, {})
        )
        workspace_agents = saved.get("workspace_agents")
    except (AttributeError, KeyError, TypeError, ValueError, zlib.error) as exc:
        logger.warning(
            "Saved AI Catalog items could not be read, fetching them again",
            exc_info=exc,
        )
        return {}

    if not isinstance(workspace_agents, list):
        return {}

    try:
        CatalogItems.from_payload({"workspace_agents": workspace_agents})
    except CatalogItemsError as exc:
        # A stricter release can reject agents an earlier one saved, and nothing can fix the saved copy.
        logger.warning(
            "Saved workspace agents are no longer valid, pulling them again",
            error=str(exc),
        )
        return {}

    return {"workspace_agents": workspace_agents}
