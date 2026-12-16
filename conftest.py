"""Fixtures shared by the tests/ tree and co-located feature tests.

Feature tests live under ai/features/<domain>/<feature>/tests/ and cannot see tests/conftest.py, so the genuinely global
fixtures are promoted here. Promote a fixture only when it is useful to both trees; everything tests/-tree-specific
stays in tests/conftest.py.

The file also holds one hook that makes each pytest process exit faster.
"""

import atexit
import gc
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from ai_gateway.prompts.base import (
    _jinja2_variables_cache,
    _jinja2_variables_recursive_cache,
)
from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context

if TYPE_CHECKING:
    from ai_gateway.container import ContainerApplication
    from duo_workflow_service.components.tools_registry import ToolMetadata


@pytest.hookimpl(trylast=True)
def pytest_unconfigure() -> None:
    """Skip the garbage collector passes when the pytest process exits.

    A test run leaves about 2 million objects on the heap of each pytest process, also in each xdist worker. When
    Python exits, the garbage collector scans the whole heap several times, and that takes seconds. ``gc.freeze()``
    moves all objects to a permanent generation that those scans skip.

    ``gc.freeze`` runs only when Python exits, so pytest's collection for unraisable exceptions runs before it. This
    hook runs after the other ``pytest_unconfigure`` hooks and registers the handler last. Thus the handler runs before
    the other exit handlers, and the other exit handlers still run.

    If this hook causes a problem, remove it. Nothing else depends on it.
    """
    atexit.register(gc.freeze)


@pytest.fixture(autouse=True)
def clear_jinja2_variables_caches() -> None:
    _jinja2_variables_cache.clear()
    _jinja2_variables_recursive_cache.clear()


@pytest.fixture(name="reset_feature_flag_context", autouse=True)
def reset_feature_flag_context_fixture() -> Iterator[None]:
    """Start every test, in every tree, with no feature flags enabled and restore the context afterwards.

    A test that sets ``current_feature_flag_context`` without resetting it cannot leak the flags into later tests. The
    token reset unwinds a value that a fixture sets inside the test, too.
    """
    token = current_feature_flag_context.set(set())
    yield
    current_feature_flag_context.reset(token)


@pytest.fixture(name="enable_feature_flags")
def enable_feature_flags_fixture() -> Callable[..., AbstractContextManager[None]]:
    """Return a context manager factory that enables feature flags and restores the context on exit.

    Example:
        with enable_feature_flags(FeatureFlag.EXPANDED_AI_LOGGING):
            ...
    """

    @contextmanager
    def _enable(*flags: str | FeatureFlag) -> Iterator[None]:
        token = current_feature_flag_context.set(
            current_feature_flag_context.get() | {str(flag) for flag in flags}
        )
        try:
            yield
        finally:
            current_feature_flag_context.reset(token)

    return _enable


@pytest.fixture(name="gl_http_client", scope="function")
def gl_http_client_fixture() -> AsyncMock:
    """Return an ``AsyncMock`` that follows the ``GitlabHttpClient`` spec."""
    return AsyncMock(spec=GitlabHttpClient)


@pytest.fixture(name="project_mock", scope="function")
def project_mock_fixture() -> Project:
    """Return a minimal ``Project`` payload for tests that need a project."""
    return Project(
        id=1,
        name="test-project",
        description="Test project",
        http_url_to_repo="http://example.com/repo.git",
        web_url="http://example.com/repo",
        default_branch=None,
        languages=[],
        exclusion_rules=None,
    )


@pytest.fixture(name="dws_user")
def dws_user_fixture() -> CloudConnectorUser:
    """Return the Duo Workflow Service user that runs a workflow."""
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_workflow_execute_workflow"],
            issuer="gitlab-duo-workflow-service",
        ),
    )


@pytest.fixture(name="workflow_id")
def workflow_id_fixture() -> str:
    return "1234"


@pytest.fixture(name="tool_metadata", scope="function")
def tool_metadata_fixture(
    gl_http_client: AsyncMock, project_mock: Project, workflow_id: str
) -> "ToolMetadata":
    # pylint: disable=import-outside-toplevel
    from duo_workflow_service.components.tools_registry import ToolMetadata
    from duo_workflow_service.executor.outbox import Outbox

    return ToolMetadata(
        workflow_id=workflow_id,
        outbox=MagicMock(spec=Outbox),
        gitlab_client=gl_http_client,
        gitlab_host="gitlab.example.com",
        project=project_mock,
    )


@pytest.fixture(name="mock_duo_workflow_service_container", scope="module")
def mock_duo_workflow_service_container_fixture() -> Iterator["ContainerApplication"]:
    """Module-scoped container fixture that wires the DI container once per test module.

    wire(packages=CONTAINER_APPLICATION_PACKAGES) costs ~220ms per call because it introspects the entire
    duo_workflow_service package. Scoping this to module means it runs once per test file instead of once per test,
    saving ~220ms × N tests.

    Tests that need to change provider behavior should use override/reset_override on specific providers (e.g.
    usage_quota.service), which is cheap and safe on a shared wired container.

    The imports are local so that loading this conftest does not import the Duo Workflow Service server.
    """
    # pylint: disable=import-outside-toplevel
    from ai_gateway.config import Config
    from ai_gateway.container import ContainerApplication
    from duo_workflow_service.server import CONTAINER_APPLICATION_PACKAGES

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
