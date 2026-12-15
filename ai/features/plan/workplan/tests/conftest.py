from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import feature_roots
from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.components.tools_registry import ToolMetadata
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.server import CONTAINER_APPLICATION_PACKAGES


@pytest.fixture(name="feature_roots_registered", autouse=True)
def feature_roots_registered_fixture():
    """Register the feature roots, as the servers do at boot.

    The registries are module globals, so they are restored afterwards to keep other tests on the same worker isolated.
    """
    with (
        patch.dict(flow_config._FEATURE_FLOW_ROOTS),
        patch.dict(feature_roots._FEATURE_PROMPT_ROOTS),
    ):
        flow_config.discover_feature_flow_configs()
        feature_roots.discover_feature_prompts()
        yield


@pytest.fixture(name="user")
def user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_workflow_execute_workflow"],
            issuer="gitlab-duo-workflow-service",
        ),
    )


@pytest.fixture(name="tool_metadata")
def tool_metadata_fixture(gl_http_client, project_mock):
    return ToolMetadata(
        workflow_id="1234",
        outbox=MagicMock(spec=Outbox),
        gitlab_client=gl_http_client,
        gitlab_host="gitlab.example.com",
        project=project_mock,
    )


@pytest.fixture(name="mock_duo_workflow_service_container", scope="module")
def mock_duo_workflow_service_container_fixture() -> Generator[
    ContainerApplication, None, None
]:
    from ai_gateway.config import Config  # pylint: disable=import-outside-toplevel

    with (
        patch("ai_gateway.searches.container.discoveryengine.SearchServiceAsyncClient"),
        patch(
            "ai_gateway.models.v2.container.connect_google_gen_vertex_ai",
            return_value=None,
        ),
    ):
        config = Config(
            _env_file=None, _env_prefix="AIGW_TEST", mock_model_responses=True
        )
        container = ContainerApplication()
        container.config.from_dict(config.model_dump())
        container.wire(packages=CONTAINER_APPLICATION_PACKAGES)
        yield container
