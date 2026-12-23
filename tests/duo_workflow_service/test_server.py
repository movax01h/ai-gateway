# pylint: disable=direct-environment-variable-reference,too-many-lines
import asyncio
import contextvars
import json
import os
import signal
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterable, List, Optional, cast
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

import grpc
import litellm
import pytest
import structlog
from anthropic import APIStatusError
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from dependency_injector import providers
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    CloudConnectorUser,
    CompositeProvider,
    GitLabUnitPrimitive,
    LocalAuthProvider,
    TokenAuthority,
    UserClaims,
)
from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict
from grpc_health.v1 import health, health_pb2
from jose import jwk, jwt
from jose.backends.base import Key
from langgraph.checkpoint.base import CheckpointMetadata, empty_checkpoint
from litellm.exceptions import APIConnectionError as LiteLLMAPIConnectionError
from litellm.exceptions import BadRequestError as LiteLLMBadRequestError
from litellm.exceptions import (
    ContextWindowExceededError as LiteLLMContextWindowExceededError,
)
from packaging.version import Version
from pydantic import BaseModel, model_validator
from pydantic import ValidationError as PydanticValidationError
from structlog.testing import capture_logs

from ai_gateway.config import (
    Config,
    ConfigCustomModels,
    ConfigDuoWorkflow,
    ConfigFeatureFlags,
    ConfigGoogleCloudPlatform,
    ConfigTLS,
    get_config,
)
from ai_gateway.container import ContainerApplication
from ai_gateway.model_metadata import (
    ModelMetadata,
    ModelMetadataByTag,
    TypeModelMetadata,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    RestrictedModelAccessError,
)
from ai_gateway.model_selection.model_selection_config import LLMDefinition
from ai_gateway.model_selection.models import BaseModelParams, ModelClassProvider
from ai_gateway.prompts import BasePromptRegistry, Prompt
from ai_gateway.prompts.config.base import ModelConfig, PromptConfig
from contract import contract_pb2, contract_pb2_grpc
from duo_workflow_service.agent_platform.utils.exceptions import (
    MissingAdditionalContextError,
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.v1.catalog.errors import (
    CatalogItemsError,
    CatalogItemsFetchError,
)
from duo_workflow_service.checkpointer.gitlab_workflow import GitLabWorkflow
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.components import tools_registry
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.errors.error_handler import ModelError, ModelErrorType
from duo_workflow_service.errors.typing import (
    BOUNDARY_TOKEN_EXPIRED_DETAILS,
    CheckpointSaveError,
    EnvelopeVersionMismatchException,
    InvalidRequestException,
    InvalidWorkflowIdException,
    ModelBoundaryRejectedError,
    ToolApprovalUnavailableError,
    WorkflowAlreadyFinishedException,
    WorkflowTokenRejectedError,
)
from duo_workflow_service.executor.outbox import (
    Outbox,
    OutboxSignal,
    OutgoingMessageTooLargeError,
)
from duo_workflow_service.flow_request import (
    FetchedFlowRequest,
    InlineFlowRequest,
    LegacyWorkflowRequest,
    RegistryFlowRequest,
)
from duo_workflow_service.gitlab.executor_http_client import ExecutorGitLabHttpClient
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.gitlab.mailbox import MailboxListError
from duo_workflow_service.interceptors.authentication_interceptor import (
    AuthenticationInterceptor,
    current_user,
)
from duo_workflow_service.interceptors.metadata_context_interceptor import (
    MetadataContextInterceptor,
)
from duo_workflow_service.interceptors.model_metadata_interceptor import (
    ModelMetadataInterceptor,
)
from duo_workflow_service.interceptors.trusted_restricted_issuers import (
    TrustedRestrictedIssuerVerifier,
)
from duo_workflow_service.model_scope import CLIENT_FLOW_FEATURES
from duo_workflow_service.security.exceptions import SecurityException
from duo_workflow_service.server import (
    CATALOG_FETCH_FAILED_DETAILS,
    CATALOG_REFUSAL_DETAILS,
    CONTAINER_APPLICATION_PACKAGES,
    DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_S,
    DEFAULT_SHUTDOWN_KILL_DEADLINE_S,
    FETCHED_FLOW_BINDING_DETAILS,
    TOOL_APPROVAL_UNAVAILABLE_DETAILS,
    WORKFLOW_TASK_NAME_PREFIX,
    DuoWorkflowService,
    _boundary_token_expiry_enabled,
    _cancel_as_infra_stop,
    _configured_stream_limit_s,
    _extract_error_message,
    _flow_config_digest,
    _is_gitlab_com_instance_token,
    _restricted_access_flow,
    _restricted_access_flow_from_proof,
    _restricted_flow_instance_uids,
    _restricted_flow_proof_verifier,
    _stream_limit_seconds_for,
    _workflow_binding_matches,
    clean_start_request,
    drain_workflow_tasks,
    next_client_event,
    run,
    serve,
    setup_container,
    setup_signal_handlers,
    validate_llm_access,
    warn_if_restricted_flows_lack_instance_uids,
)
from duo_workflow_service.status_updater.gitlab_status_updater import (
    BadStatusEvent,
    CreatedWorkflowHasCheckpoints,
    ForbiddenStatusEvent,
    SessionAlreadyStopped,
    UnsupportedStatusEvent,
)
from duo_workflow_service.tools.duo_base_tool import (
    STABLE_VERSION_THRESHOLD,
    DuoBaseTool,
)
from duo_workflow_service.tools.session_context import GetSessionContext
from duo_workflow_service.tracking import MonitoringContext, current_monitoring_context
from duo_workflow_service.workflows.registry import ResolvedFlow
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_SERVICE_ERROR,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    DWS_SERVER_SHUTDOWN_STOP_REASON,
    DWS_STREAM_LIMIT_STOP_REASON,
    OUTGOING_MESSAGE_TOO_LARGE,
    AdditionalContext,
    cancel_message,
)
from lib.billing_events import BillingEvent, ExecutionEnvironment
from lib.context import agent_mode, client_capabilities, gitlab_version
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
    get_model_metadata,
    model_boundary_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_note_ctx,
    model_boundary_refusal_ctx,
    model_boundary_reroute_ctx,
    paid_credit_models_allowed_ctx,
    restricted_access_ctx,
    stream_token_expires_at_ctx,
)
from lib.events import GLReportingEventContext
from lib.events.contextvar import X_GITLAB_SELF_HOSTED_DAP_BILLING_ENABLED
from lib.internal_events.context import (
    EventContext,
    InternalEventAdditionalProperties,
    current_event_context,
)
from lib.internal_events.event_enum import (
    EventEnum,
    EventLabelEnum,
    EventPropertyEnum,
)
from lib.usage_quota.client import SKIP_USAGE_CUTOFF_CLAIM
from tests.model_selection.reroute_target import first_other_variant

# Real RSA key pair, used only by tests that exercise the actual Cloud Connector
# encode/decode path instead of stubbing claims. Same pair as tests/api/v1/test_v1_code.py.
# JSON Web Key can be generated via https://mkjwk.org/
TEST_PRIVATE_KEY = """
-----BEGIN PRIVATE KEY-----
MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQDOSYeAVOeCI7uY
/b32rEmj2uh39z0pLLJ3UbkX+Ukxe2hnnpFqzcgCcpA+XXu8Nepfw/pOcXavb5Jm
1sI3Cm7mjLe+s2+lvTp5PpUh4GMP26J2HRU9NBQdzRVzEYM5DzC9H75GCjF3POSO
sf4ouzCnsNgpDHuKm3yT0Ck1SvR/87iBYOF2xnbfegJO+O4USKZnlYythkDgkR7r
9Ris+JzbIKKOHQf/w+GPYwvL6eM8LyTb5fVZGilCzm4H9onErhJc8fQijNJSwPUn
+Md/+Uu1pmE9raHHTe9cD+QXEupJn0NWU+bXFVJochYvm8ULP4AlGpfvf3CxGg08
pyAfq+BhAgMBAAECggEATxjgjPOBRWRAJVx9/1x2bA6e/ojdebE6yQeb6jZau09v
a/PgHEzFOTMGXfNoY3Vk5c12Z6eX85LbVvVXyNUGSv5/4e5Zi/pvtlepxTCNq2Hy
/EkQgMQ8RmUBqXp4j2Nks8+9HIwCBY9ir9hN9P45nMLxT2QK5s3RybeSZW3VLE3u
IGV+S8N4K4WhSzyNdZ7hvHTzvIi8s05KAGPAAGqZyF7WNiQhIlFSI8jGj7aNx9+5
zQ5Dify1c1jRORvxdMPE5FumumLghf869Nhu8h/7NlJVokgIdVhcCcMIQlW0VZdC
uFpGfCXmEf7iSaRFjRs4De1JLCEb6BLKwxnU2BVstQKBgQDnF9lvn8SzrCFEXZhc
vhsm//xoAvLSw00ObfEUyDnnjmu5tyBncJiPe6J+aO+StI7yXzELRr+yiCky5/MJ
QqRSgKEzrl6OAiTvZqMOG5ee5gW62GQp81549ZUCyYMVsfP+DDyMQaHYWi4T8wq0
hV4uuvTQNmqzGs45Ell0fyAuAwKBgQDkhUDB2W8TB4W4qspBV9hRIUHVv998s8kJ
sLiX+fL1H8tORrqzlbcRMTxGb7X+G+3jz9NG6tqrDRmLlg3D4WPhlGgxMqDtZaDu
7KXZuKm0+nCTcNUuYgBB9uA+rWAA+eFIANLA2eLnmi4p+4t1oR+p2ap7DFHVkQMS
YYia83/MywKBgF+YCAQazR2d6K0FIo/KvCSn49uKzLPOwkNjy0RTh1B4I6vRSwA/
HXzNIey0r9W6Bx/PrNQDUi0iEhjSxkBgZuUR/J0KVmbcEDdP98dQNqoucNRXyydn
Wv8iZ5+diDIjSNEgcrN6Ot7qfwEVmqoOOWWPRNIUkJLCVehZ5NNB+yfNAoGAB04X
LtsziMkxxiB3jLUxLg7BGwMiMstQfuXOUNVlpd5ZUmxCZaFAk+UeByZlC/V6mlC3
cUnqqZMmoOawE/XtinWDCyeSK2SXS2v3NUmI60ciOCRgPDZXycQJkRdbvUw/nlyg
YBfXAA5WsXLgF2eKKpTRtVNEfm4/SeQiSMnF6RcCgYBq1nGimrNcjKOs0dxuzG6F
PO/rnSfjDo0kziQWSZa1VSX169+QRlyuonKsZlJDh9uvzsGliTmF7Q1rYGz7LdKn
8iTBxQ+vGwmSXnWU1lYxeGAzzdd3jdobmXBlXafpfNALSFMfX0AoXaZmrERrSCUd
OI8NZeUpzWYJEt7fPfKP2g==
-----END PRIVATE KEY-----
"""

TEST_PUBLIC_KEY = """
-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAzkmHgFTngiO7mP299qxJ
o9rod/c9KSyyd1G5F/lJMXtoZ56Ras3IAnKQPl17vDXqX8P6TnF2r2+SZtbCNwpu
5oy3vrNvpb06eT6VIeBjD9uidh0VPTQUHc0VcxGDOQ8wvR++RgoxdzzkjrH+KLsw
p7DYKQx7ipt8k9ApNUr0f/O4gWDhdsZ233oCTvjuFEimZ5WMrYZA4JEe6/UYrPic
2yCijh0H/8Phj2MLy+njPC8k2+X1WRopQs5uB/aJxK4SXPH0IozSUsD1J/jHf/lL
taZhPa2hx03vXA/kFxLqSZ9DVlPm1xVSaHIWL5vFCz+AJRqX739wsRoNPKcgH6vg
YQIDAQAB
-----END PUBLIC KEY-----
"""


def _token_issued_by(
    issuer: str,
    sub: str,
    gitlab_realm: str,
    user: CloudConnectorUser,
    gitlab_instance_id: str,
    scopes: list[str],
    extra_claims: dict | None = None,
) -> str:
    token, _ = TokenAuthority(TEST_PRIVATE_KEY).encode(
        sub, gitlab_realm, user, gitlab_instance_id, scopes, extra_claims=extra_claims
    )
    claims = {**jwt.get_unverified_claims(token), "iss": issuer}
    return jwt.encode(claims, TEST_PRIVATE_KEY, algorithm=TokenAuthority.ALGORITHM)


@pytest.fixture(autouse=True)
def setup_event_loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)


@pytest.fixture(name="mock_litellm_module_level_aclient")
def mock_litellm_module_level_aclient_fixture():
    """Serve() closes this shared client on shutdown; keep the real one open for later tests."""
    with patch.object(litellm, "module_level_aclient", AsyncMock()) as mock_aclient:
        yield mock_aclient


@pytest.fixture(name="mock_duo_workflow_service_container", scope="module")
def mock_duo_workflow_service_container_fixture():
    """Module-scoped container fixture that wires the DI container once for all tests.

    wire(packages=CONTAINER_APPLICATION_PACKAGES) costs ~220ms per call because it introspects the entire
    duo_workflow_service package. Scoping this fixture to module means it runs once instead of once per test (~107
    times), saving ~23s of setup time.

    The mock_usage_quota_service autouse fixture handles per-test override/reset_override, which is cheap (~1ms) and
    safe to do on a shared wired container.
    """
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


@pytest.fixture(name="simple_flow_config")
def simple_flow_config_fixture():
    return {
        "version": "v1",
        "environment": "chat",
        "components": [
            {
                "name": "test_agent",
                "type": "AgentComponent",
                "prompt_id": "model_configuration/check",
                "prompt_version": "^1.0.0",
                "toolset": [],
            }
        ],
        "flow": {"entry_point": "test_agent"},
        "routers": [{"from": "test_agent", "to": "end"}],
    }


@pytest.fixture(name="workflow_definition")
def workflow_definition_fixture() -> str:
    return "software_development"


@pytest.fixture(name="start_workflow_client_event")
def start_workflow_client_event_fixture(
    workflow_definition: str,
) -> contract_pb2.ClientEvent:
    return contract_pb2.ClientEvent(
        startRequest=contract_pb2.StartWorkflowRequest(
            workflowID="123",
            workflowDefinition=workflow_definition,
            goal="test",
            clientCapabilities=["capability_a", "capability_b"],
        )
    )


@pytest.fixture(name="start_request_iterator")
def start_request_iterator_fixture(
    start_workflow_client_event: contract_pb2.ClientEvent,
):
    async def _iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield start_workflow_client_event

    return _iterator()


@pytest.fixture(name="scopes")
def scopes_fixture():
    return ["duo_agent_platform"]


def create_mock_internal_event_client():
    """Helper function to create a mock internal event client for tests."""
    mock_client = MagicMock()
    mock_client.track_event = MagicMock()
    return mock_client


def create_mock_default_config():
    """Helper function to create a mock default config for tests."""
    mock_config = MagicMock(spec=Config)
    mock_config.custom_models = ConfigCustomModels()
    mock_config.feature_flags = ConfigFeatureFlags()
    mock_config.duo_workflow = MagicMock()
    mock_config.duo_workflow.tls = ConfigTLS()
    return mock_config


@pytest.fixture(name="servicer")
def servicer_fixture(auth_user) -> DuoWorkflowService:
    current_user.set(auth_user)

    return DuoWorkflowService()


@pytest.fixture(name="mock_context")
def mock_context_fixture() -> grpc.ServicerContext:
    mock = MagicMock(spec=grpc.ServicerContext)
    mock.invocation_metadata.return_value = []
    mock.abort.side_effect = grpc.RpcError("Aborted")
    # ExecuteWorkflow awaits this when a model boundary governs the stream, as the grpc aio context it stands in for
    # allows.
    mock.send_initial_metadata = AsyncMock()

    return mock


@pytest.fixture(autouse=True)
def mock_usage_quota_service(mock_duo_workflow_service_container):
    """Auto-use fixture to mock UsageQuotaService for each test.

    This ensures the @has_sufficient_usage_quota decorator works correctly. The container is already wired by
    mock_duo_workflow_service_container (which wires the entire duo_workflow_service package), so no additional wire()
    call is needed here.
    """

    service_instance = MagicMock()
    service_instance.execute = AsyncMock()
    service_instance.aclose = AsyncMock()

    mock_duo_workflow_service_container.usage_quota.service.override(service_instance)

    yield service_instance

    mock_duo_workflow_service_container.usage_quota.service.reset_override()


@pytest.fixture(name="use_real_model_path")
def use_real_model_path_fixture(mock_duo_workflow_service_container):
    """Override the mock model selector to use the real LiteLLM code path for this test.

    The module-scoped container uses mock_model_responses=True (FakeModel) by default. This fixture temporarily
    overrides the model selector to 'original' so that mock_acompletion_with_retry can intercept the real LiteLLM call
    path, enabling LLM operation tracking needed for billing event assertions.
    """
    mock_duo_workflow_service_container.pkg_models_v2.container._mock_selector.override(
        providers.Object("original")
    )
    yield
    mock_duo_workflow_service_container.pkg_models_v2.container._mock_selector.reset_override()


def test_setup_container_wires_and_validates():
    with (
        patch("duo_workflow_service.server.ContainerApplication") as mock_container,
        patch("duo_workflow_service.server.wire_and_validate") as mock_wire,
    ):
        setup_container(MagicMock())

    mock_wire.assert_called_once_with(
        mock_container.return_value, packages=CONTAINER_APPLICATION_PACKAGES
    )


@pytest.mark.parametrize(
    "custom_models_enabled,should_validate_llm",
    [
        ("true", False),
        ("false", True),
    ],
)
def test_run(custom_models_enabled, vertex_project, should_validate_llm):
    with (
        patch("duo_workflow_service.server.setup_container"),
        # Keep the module-global flow-config root registry out of run() tests.
        patch(
            "duo_workflow_service.server.register_served_flows"
        ) as mock_register_served_flows,
        patch("duo_workflow_service.server.schema_index") as mock_schema_index,
        patch("duo_workflow_service.server.setup_profiling") as mock_setup_profiling,
        patch(
            "duo_workflow_service.server.setup_error_tracking"
        ) as mock_setup_error_tracking,
        patch("duo_workflow_service.server.setup_monitoring") as mock_setup_monitoring,
        patch("duo_workflow_service.server.setup_logging") as mock_setup_logging,
        patch(
            "duo_workflow_service.server.validate_llm_access"
        ) as mock_validate_llm_access,
        patch(
            "duo_workflow_service.server.warn_if_restricted_flows_lack_instance_uids"
        ) as mock_warn_instance_uids,
        patch("asyncio.get_event_loop") as mock_get_loop,
    ):
        mock_loop = MagicMock(spec=asyncio.AbstractEventLoop)
        mock_loop.run_until_complete = MagicMock()
        mock_get_loop.return_value = mock_loop

        config = Config(
            google_cloud_platform=ConfigGoogleCloudPlatform(project=vertex_project),
            custom_models=ConfigCustomModels(enabled=custom_models_enabled),
        )

        run(config)

        mock_setup_profiling.assert_called_once()
        mock_setup_error_tracking.assert_called_once()
        mock_setup_monitoring.assert_called_once()
        mock_setup_logging.assert_called_once()
        mock_register_served_flows.assert_called_once_with()
        mock_schema_index.assert_called_once_with()

        if should_validate_llm:
            mock_validate_llm_access.assert_called_once()
            mock_warn_instance_uids.assert_called_once()
        else:
            mock_validate_llm_access.assert_not_called()
            mock_warn_instance_uids.assert_not_called()

        assert mock_loop.run_until_complete.call_count == 1
        actual_arg = mock_loop.run_until_complete.call_args[0][0]
        assert asyncio.iscoroutine(actual_arg)

        assert litellm.vertex_project == vertex_project

        # Clean up the coroutine to prevent the warning
        actual_arg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_run_installs_clean_io_handle_context_before_llm_validation(
    vertex_project, enabled
):
    """The wrapper goes on the loop before validate_llm_access() opens the first pooled connection."""
    calls = MagicMock()

    with (
        patch("duo_workflow_service.server.setup_container"),
        patch("duo_workflow_service.server.register_served_flows"),
        patch("duo_workflow_service.server.schema_index"),
        patch("duo_workflow_service.server.setup_profiling"),
        patch("duo_workflow_service.server.setup_error_tracking"),
        patch("duo_workflow_service.server.setup_monitoring"),
        patch("duo_workflow_service.server.setup_logging"),
        patch(
            "duo_workflow_service.server.validate_llm_access",
            calls.validate_llm_access,
        ),
        patch(
            "duo_workflow_service.server.install_clean_io_handle_context",
            calls.install_clean_io_handle_context,
        ),
        patch("asyncio.get_event_loop") as mock_get_loop,
    ):
        mock_loop = MagicMock(spec=asyncio.AbstractEventLoop)
        mock_get_loop.return_value = mock_loop

        config = Config(
            google_cloud_platform=ConfigGoogleCloudPlatform(project=vertex_project),
            custom_models=ConfigCustomModels(enabled="false"),
            duo_workflow=ConfigDuoWorkflow(clean_io_handle_context=enabled),
        )

        run(config)

        mock_loop.run_until_complete.call_args[0][0].close()

    if enabled:
        assert calls.mock_calls[:2] == [
            call.install_clean_io_handle_context(mock_loop),
            call.validate_llm_access(),
        ]
    else:
        calls.install_clean_io_handle_context.assert_not_called()
        calls.validate_llm_access.assert_called_once()


class TestRunMockUsageQuotaServer:
    @pytest.fixture(name="mock_run_dependencies")
    def mock_run_dependencies_fixture(self):
        with (
            patch("duo_workflow_service.server.setup_container"),
            # Keep the module-global flow-config root registry out of run() tests.
            patch("duo_workflow_service.server.register_served_flows"),
            patch("duo_workflow_service.server.schema_index"),
            patch("duo_workflow_service.server.setup_profiling"),
            patch("duo_workflow_service.server.setup_error_tracking"),
            patch("duo_workflow_service.server.setup_monitoring"),
            patch("duo_workflow_service.server.setup_logging"),
            patch("duo_workflow_service.server.validate_llm_access"),
            patch("asyncio.get_event_loop") as mock_get_loop,
            patch("lib.usage_quota.mock_server.start_mock_server") as mock_start,
        ):
            mock_loop = MagicMock(spec=asyncio.AbstractEventLoop)
            mock_loop.run_until_complete = MagicMock()
            mock_get_loop.return_value = mock_loop

            yield mock_loop, mock_start

            actual_arg = mock_loop.run_until_complete.call_args[0][0]
            actual_arg.close()

    def test_starts_when_enabled(self, vertex_project, mock_run_dependencies):
        _, mock_start = mock_run_dependencies
        config = Config(
            google_cloud_platform=ConfigGoogleCloudPlatform(project=vertex_project),
            custom_models=ConfigCustomModels(enabled="false"),
            mock_usage_credits=True,
        )

        run(config)

        mock_start.assert_called_once_with(port=config.mock_usage_quota_server.port)

    @pytest.mark.parametrize("mock_usage_credits", [None, "false"])
    def test_does_not_start_when_disabled(
        self,
        vertex_project,
        mock_usage_credits,
        monkeypatch,
        mock_run_dependencies,
    ):
        _, mock_start = mock_run_dependencies
        if mock_usage_credits is None:
            monkeypatch.delenv("AIGW_MOCK_USAGE_CREDITS", raising=False)
        else:
            monkeypatch.setenv("AIGW_MOCK_USAGE_CREDITS", mock_usage_credits)

        config = Config(
            google_cloud_platform=ConfigGoogleCloudPlatform(project=vertex_project),
            custom_models=ConfigCustomModels(enabled="false"),
            _env_file=None,
        )

        run(config)

        mock_start.assert_not_called()


def test_validate_ll_access(mock_duo_workflow_service_container: ContainerApplication):
    pkg_prompts = cast(
        providers.Container, mock_duo_workflow_service_container.pkg_prompts
    )
    prompt_registry = cast(BasePromptRegistry, pkg_prompts.prompt_registry())

    with patch.object(prompt_registry, "validate_default_models") as mock_validate:
        validate_llm_access()

    mock_validate.assert_awaited_once_with(GitLabUnitPrimitive.DUO_AGENT_PLATFORM)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.tools_registry._DEFAULT_TOOLS")
@patch("duo_workflow_service.server.tools_registry._READ_ONLY_GITLAB_TOOLS")
@patch("duo_workflow_service.server.tools_registry._AGENT_PRIVILEGES")
@patch("duo_workflow_service.server.convert_to_openai_tool")
async def test_list_tools(
    mock_convert_to_openai_tool,
    mock_agent_privileges,
    mock_readonly_tools,
    mock_default_tools,
    mock_context,
    servicer,
):
    # avoid duplicated mock tool with the same tool name
    _tool_class_cache = {}

    def create_mock_tool(
        name: str,
        eval_prompts: Optional[List[str]] = None,
        tool_version: Optional[Version] = None,
    ):
        cache_key = name
        if cache_key in _tool_class_cache:
            return _tool_class_cache[cache_key]

        version = tool_version or Version("1.0.0")

        class MockTool(DuoBaseTool):
            tool_version = version

            def __init__(self):
                super().__init__(
                    name=name,
                    description=f"{name} description",
                    eval_prompts=eval_prompts,
                )

            async def _execute(self, *args, **kwargs):
                pass

        _tool_class_cache[cache_key] = MockTool
        return MockTool

    def mock_convert_side_effect(tool):
        tool_name = tool.name
        return {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": f"{tool_name} description",
            },
        }

    mock_default_tools.__add__.return_value = [create_mock_tool(name="tool1")]
    mock_readonly_tools.__add__.return_value = [
        create_mock_tool(name="tool2", eval_prompts=["prompt2"])
    ]
    mock_agent_privileges.values.return_value = [
        [
            create_mock_tool(name="tool1"),
            create_mock_tool(name="tool2", eval_prompts=["prompt2"]),
        ],
        [create_mock_tool(name="tool3")],
    ]
    mock_convert_to_openai_tool.side_effect = mock_convert_side_effect
    response = await servicer.ListTools(contract_pb2.ListToolsRequest(), mock_context)
    assert isinstance(response, contract_pb2.ListToolsResponse)
    assert len(response.tools) == 3
    assert mock_convert_to_openai_tool.called

    actual_sorted = sorted(
        [MessageToDict(tool) for tool in response.tools],
        key=lambda x: x.get("function", {}).get("name", ""),
    )
    expected_sorted = sorted(
        [
            {
                "type": "function",
                "function": {"description": "tool1 description", "name": "tool1"},
            },
            {
                "type": "function",
                "function": {"description": "tool2 description", "name": "tool2"},
            },
            {
                "type": "function",
                "function": {"description": "tool3 description", "name": "tool3"},
            },
        ],
        key=lambda x: x.get("function", {}).get("name", ""),
    )
    assert actual_sorted == expected_sorted

    convert_calls = mock_convert_to_openai_tool.call_count
    second_response = await servicer.ListTools(
        contract_pb2.ListToolsRequest(), mock_context
    )
    assert mock_convert_to_openai_tool.call_count == convert_calls
    assert second_response == response


@pytest.mark.asyncio
@patch("duo_workflow_service.server.tools_registry._DEFAULT_TOOLS")
@patch("duo_workflow_service.server.tools_registry._READ_ONLY_GITLAB_TOOLS")
@patch("duo_workflow_service.server.tools_registry._AGENT_PRIVILEGES")
@patch("duo_workflow_service.server.convert_to_openai_tool")
async def test_list_tools_excludes_experimental(
    mock_convert_to_openai_tool,
    mock_agent_privileges,
    mock_readonly_tools,
    mock_default_tools,
    mock_context,
    servicer,
):
    _tool_class_cache = {}

    def create_mock_tool(
        name: str,
        tool_version: Optional[Version] = None,
    ):
        cache_key = name
        if cache_key in _tool_class_cache:
            return _tool_class_cache[cache_key]

        version = tool_version or Version("1.0.0")

        class MockTool(DuoBaseTool):
            tool_version = version

            def __init__(self):
                super().__init__(
                    name=name,
                    description=f"{name} description",
                )

            async def _execute(self, *args, **kwargs):
                pass

        _tool_class_cache[cache_key] = MockTool
        return MockTool

    def mock_convert_side_effect(tool):
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": f"{tool.name} description",
            },
        }

    stable_tool = create_mock_tool(name="stable_tool", tool_version=Version("1.0.0"))
    experimental_tool = create_mock_tool(
        name="experimental_tool", tool_version=Version("0.1.0")
    )

    mock_default_tools.__add__.return_value = [stable_tool, experimental_tool]
    mock_readonly_tools.__add__.return_value = []
    mock_agent_privileges.values.return_value = []
    mock_convert_to_openai_tool.side_effect = mock_convert_side_effect

    response = await servicer.ListTools(contract_pb2.ListToolsRequest(), mock_context)

    assert isinstance(response, contract_pb2.ListToolsResponse)
    assert len(response.tools) == 1

    tool_names = [
        MessageToDict(tool).get("function", {}).get("name") for tool in response.tools
    ]
    assert "stable_tool" in tool_names
    assert "experimental_tool" not in tool_names


@pytest.mark.asyncio
@patch("duo_workflow_service.server.tools_registry._DEFAULT_TOOLS")
@patch("duo_workflow_service.server.tools_registry._READ_ONLY_GITLAB_TOOLS")
@patch("duo_workflow_service.server.tools_registry._AGENT_PRIVILEGES")
@patch("duo_workflow_service.server.convert_to_openai_tool")
async def test_list_tools_excludes_flow_restricted(
    mock_convert_to_openai_tool,
    mock_agent_privileges,
    mock_readonly_tools,
    mock_default_tools,
    mock_context,
    servicer,
):
    def create_mock_tool(name: str, flows: Optional[frozenset[str]]):
        class MockTool(DuoBaseTool):
            tool_version = Version("1.0.0")
            allowed_flows = flows

            def __init__(self):
                super().__init__(name=name, description=f"{name} description")

            async def _execute(self, *args, **kwargs):
                pass

        return MockTool

    mock_default_tools.__add__.return_value = []
    mock_readonly_tools.__add__.return_value = []
    mock_agent_privileges.values.return_value = [
        [
            create_mock_tool("public_tool", None),
            create_mock_tool("flow_tool", frozenset({"some_flow"})),
        ]
    ]
    mock_convert_to_openai_tool.side_effect = lambda tool: {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description},
    }

    response = await servicer.ListTools(contract_pb2.ListToolsRequest(), mock_context)

    tool_names = [
        MessageToDict(tool).get("function", {}).get("name") for tool in response.tools
    ]
    assert tool_names == ["public_tool"]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.tools_registry._DEFAULT_TOOLS")
@patch("duo_workflow_service.server.tools_registry._READ_ONLY_GITLAB_TOOLS")
@patch("duo_workflow_service.server.tools_registry._AGENT_PRIVILEGES")
@patch("duo_workflow_service.server.convert_to_openai_tool")
async def test_list_tools_excludes_get_session_context(
    mock_convert_to_openai_tool,
    mock_agent_privileges,
    mock_readonly_tools,
    mock_default_tools,
    mock_context,
    servicer,
):
    """get_session_context is deliberately kept below STABLE_VERSION_THRESHOLD, so ListTools (which backs the Direct
    Access tool-discovery API) must not surface it."""

    def mock_convert_side_effect(tool):
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": f"{tool.name} description",
            },
        }

    mock_default_tools.__add__.return_value = []
    mock_readonly_tools.__add__.return_value = [GetSessionContext]
    mock_agent_privileges.values.return_value = []
    mock_convert_to_openai_tool.side_effect = mock_convert_side_effect

    response = await servicer.ListTools(contract_pb2.ListToolsRequest(), mock_context)

    assert isinstance(response, contract_pb2.ListToolsResponse)
    tool_names = [
        MessageToDict(tool).get("function", {}).get("name") for tool in response.tools
    ]
    assert "get_session_context" not in tool_names


@pytest.mark.asyncio
async def test_list_tools_includes_feature_tools(mock_context, servicer):
    """Feature tools merge into the registry when tools_registry is imported, so the cached response includes them."""
    feature_tool_names = {
        tools_registry._tool_name(tool_cls)
        for tool_classes in tools_registry.discover_feature_tools().values()
        for tool_cls in tool_classes
        if issubclass(tool_cls, DuoBaseTool)
        and tool_cls.tool_version >= STABLE_VERSION_THRESHOLD
        # A flow-restricted tool is not public.
        and tool_cls.allowed_flows is None
    }
    assert feature_tool_names

    response = await servicer.ListTools(contract_pb2.ListToolsRequest(), mock_context)

    tool_names = {MessageToDict(tool)["function"]["name"] for tool in response.tools}
    assert feature_tool_names <= tool_names
    # A feature tool locked to its flow stays out.
    assert "post_secret_fp_analysis_to_gitlab" not in tool_names


@pytest.mark.asyncio
@patch("duo_workflow_service.server.flow_registry.list_configs")
async def test_list_flows(mock_list_configs, mock_context, servicer):
    mock_list_configs.return_value = [
        {"name": "flow1", "description": "First flow config"},
        {"name": "flow2", "description": "Second flow config"},
    ]

    response = await servicer.ListFlows(contract_pb2.ListFlowsRequest(), mock_context)
    second_response = await servicer.ListFlows(
        contract_pb2.ListFlowsRequest(), mock_context
    )

    assert isinstance(response, contract_pb2.ListFlowsResponse)
    assert len(response.configs) == 2
    assert second_response == response
    mock_list_configs.assert_called_once()

    configs_dict = [MessageToDict(config) for config in response.configs]
    expected_configs = [
        {"name": "flow1", "description": "First flow config"},
        {"name": "flow2", "description": "Second flow config"},
    ]
    assert configs_dict == expected_configs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filter_params,expected_count,validation_func",
    [
        # Explicit None filters
        (None, 3, lambda configs: len(configs) == 3),  # Should return all configs
        # Filter by flow_identifier
        (
            {"flow_identifier": ["flow1", "flow3"]},
            2,
            lambda configs: all(
                config["flow_identifier"] in ["flow1", "flow3"] for config in configs
            ),
        ),
        # Filter by environment
        (
            {"environment": ["prod"]},
            1,
            lambda configs: all(config["environment"] == "prod" for config in configs),
        ),
        # Filter by version
        (
            {"version": ["v1"]},
            2,
            lambda configs: all(config["version"] == "v1" for config in configs),
        ),
        # Multiple filters (flow_identifier and environment)
        (
            {"flow_identifier": ["flow1"], "environment": ["prod"]},
            1,
            lambda configs: (
                len(configs) == 1
                and configs[0]["flow_identifier"] == "flow1"
                and configs[0]["environment"] == "prod"
            ),
        ),
        # Filter that matches no flows
        (
            {"environment": ["staging"]},
            0,
            lambda configs: True,  # No validation needed for empty result
        ),
        # Multiple values for same filter
        (
            {"environment": ["prod", "test"]},
            2,
            lambda configs: all(
                config["environment"] in ["prod", "test"] for config in configs
            ),
        ),
        # Complex multi-filter scenario
        (
            {"version": ["v1"], "environment": ["prod", "dev"]},
            2,
            lambda configs: all(
                config["version"] == "v1" and config["environment"] in ["prod", "dev"]
                for config in configs
            ),
        ),
    ],
)
@patch("duo_workflow_service.server.flow_registry.list_configs")
async def test_list_flows_with_filters(
    mock_list_configs,
    filter_params,
    expected_count,
    validation_func,
    mock_context,
    servicer,
):
    mock_list_configs.return_value = [
        {
            "flow_identifier": "flow1",
            "version": "v1",
            "environment": "prod",
            "description": "First flow config",
        },
        {
            "flow_identifier": "flow2",
            "version": "v2",
            "environment": "test",
            "description": "Second flow config",
        },
        {
            "flow_identifier": "flow3",
            "version": "v1",
            "environment": "dev",
            "description": "Third flow config",
        },
    ]

    if filter_params is None:
        request = contract_pb2.ListFlowsRequest(filters=None)
    else:
        filters = contract_pb2.ListFlowsRequestFilter(**filter_params)
        request = contract_pb2.ListFlowsRequest(filters=filters)

    response = await servicer.ListFlows(request, mock_context)

    assert len(response.configs) == expected_count

    configs_dict = [MessageToDict(config) for config in response.configs]
    assert validation_func(configs_dict)


@pytest.mark.asyncio
async def test_list_capabilities(mock_context, servicer):
    response = await servicer.ListCapabilities(
        contract_pb2.ListCapabilitiesRequest(), mock_context
    )

    assert isinstance(response, contract_pb2.ListCapabilitiesResponse)
    capabilities = [
        {"name": capability.name, "metadata": capability.metadata}
        for capability in response.capabilities
    ]
    assert capabilities == [
        {"name": "tool_call_approval", "metadata": ""},
        {"name": "tool_call_pattern_approval", "metadata": ""},
        {"name": "flow_semantic_versioning", "metadata": ""},
        {"name": "inline_flow_config_binding", "metadata": ""},
        {"name": "fetch_flow_config", "metadata": ""},
        {"name": "fetch_ai_catalog_items", "metadata": ""},
        {"name": "model_boundary", "metadata": ""},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acompletion_response_fixture",
    ["acompletion_stream_response"],
)
@pytest.mark.parametrize("self_hosted_dap_billing_enabled", ["true", "false"])
@pytest.mark.usefixtures(
    "mock_fetch_workflow_and_container_data",
    "mock_gitlab_workflow_aget_tuple",
    "mock_gitlab_workflow_aput",
    "mock_get_event",
    "use_real_model_path",
)
@patch(
    "duo_workflow_service.checkpointer.gitlab_workflow.GitLabStatusUpdater._update_workflow_status_in_remote"
)
@patch(
    "duo_workflow_service.checkpointer.gitlab_workflow.GitLabStatusUpdater.get_workflow_status",
    return_value=WorkflowStatusEnum.FINISHED,
)
@patch(
    "duo_workflow_service.interceptors.route.usage_billing.SelfHostedBillingPromptCallbackHandler.on_before_llm_call"
)
async def test_execute_workflow_emits_billing_event(
    mock_on_before_llm_call,
    _mock_get_workflow_status,
    _mock_update_workflow_status,
    self_hosted_dap_billing_enabled,
    simple_flow_config,
    servicer,
    auth_user,
    mock_send_billing_event,
    mock_acompletion_with_retry,
    monkeypatch,
):
    # A local .env can swap the catalog default for a model the LiteLLM stub
    # doesn't cover, which then calls the provider for real.
    monkeypatch.setattr(get_config().model_selection, "default_models", {})
    auth_user.can = MagicMock(return_value=True)

    mock_config = MagicMock()

    server = grpc.aio.server(interceptors=[MetadataContextInterceptor(mock_config)])
    contract_pb2_grpc.add_DuoWorkflowServicer_to_server(servicer, server)
    port = server.add_insecure_port("[::]:0")
    await server.start()

    try:
        channel = grpc.aio.insecure_channel(f"localhost:{port}")
        stub = contract_pb2_grpc.DuoWorkflowStub(channel)

        metadata = [
            (
                X_GITLAB_SELF_HOSTED_DAP_BILLING_ENABLED,
                self_hosted_dap_billing_enabled,
            ),
        ]

        async def _request_iterator():
            yield contract_pb2.ClientEvent(
                startRequest=contract_pb2.StartWorkflowRequest(
                    flowConfig=simple_flow_config,
                    flowConfigSchemaVersion="experimental",
                    workflowID="123",
                )
            )

            # Keep the connection alive
            while True:
                yield contract_pb2.ClientEvent(
                    heartbeat=contract_pb2.HeartbeatRequest(
                        timestamp=int(datetime.now(timezone.utc).timestamp())
                    )
                )
                await asyncio.sleep(0.1)

        # Make the request and consume the response
        async for _ in stub.ExecuteWorkflow(_request_iterator(), metadata=metadata):
            pass
    finally:
        await channel.close()
        await server.stop(grace=None)

    if self_hosted_dap_billing_enabled == "true":
        mock_on_before_llm_call.assert_called_once()
    else:
        mock_on_before_llm_call.assert_not_called()

    mock_acompletion_with_retry.assert_awaited()
    mock_send_billing_event.assert_called_once_with(
        auth_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "GitLabWorkflow",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "workflow_id": "123",
            "feature_qualified_name": "software_development",
            "feature_ai_catalog_item": True,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": [
                {
                    "token_count": 15,
                    "model_id": "claude-sonnet-5-5",
                    "model_engine": "litellm",
                    "model_provider": "litellm",
                    "model_vendor": "vertex_ai",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "agent_name": "test_agent",
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "operation_type": "standard",
                    "completed_at": ANY,
                }
            ],
            "tool_names": [],
            "orbit_called": False,
        },
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_when_no_events_ends(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    mock_resolve_flow.return_value = ResolvedFlow(
        factory=mock_abstract_workflow_class,
        flow_id="developer",
        schema_version="v1",
        flow_version="2.0.0-interactive",
    )
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    assert isinstance(result, AsyncIterable)
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    # The resolved flow identity must be mirrored onto the event context so
    # every internal event tracked for this session (after the resolve
    # point) carries it, under the ai_context 1-0-2 field names.
    extra = current_event_context.get().extra
    assert extra["flow_name"] == "developer"
    assert extra["item_version"] == "2.0.0-interactive"
    assert extra["item_schema_version"] == "v1"


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        (None, contract_pb2.AGENT_MODE_UNSPECIFIED),
        (contract_pb2.AGENT_MODE_AUTO, contract_pb2.AGENT_MODE_AUTO),
        (contract_pb2.AGENT_MODE_PLAN, contract_pb2.AGENT_MODE_PLAN),
    ],
)
async def test_execute_workflow_sets_agent_mode_from_the_start_request(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_workflow_client_event,
    mock_context,
    servicer,
    sent,
    expected,
):
    if sent is not None:
        start_workflow_client_event.startRequest.agent_mode = sent
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield start_workflow_client_event

    result = servicer.ExecuteWorkflow(
        request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    assert agent_mode.get() == expected


@pytest.mark.asyncio
@patch("duo_workflow_service.server.duo_workflow_metrics")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_when_message_too_large_fails_action_without_cancelling(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_metrics,
    start_request_iterator,
    mock_context,
    servicer,
):
    """An oversized response-awaiting action (e.g. runCommand) fails only that action; the stream continues."""
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()

    request_id = "test-request-id"
    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=[
            contract_pb2.Action(
                requestID=request_id,
                runCommand=contract_pb2.RunCommandAction(program="a" * 5 * 1024 * 1024),
            ),
            # A follow-up action proves the send loop survived the oversized one.
            contract_pb2.Action(
                requestID="followup-request-id",
                runCommand=contract_pb2.RunCommandAction(program="echo ok"),
            ),
            OutboxSignal.NO_MORE_OUTBOUND_REQUESTS,
        ]
    )

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    assert isinstance(result, AsyncIterable)

    # Was: pytest.raises(asyncio.CancelledError). Now the oversized action is
    # dropped and the follow-up action is yielded normally.
    action = await anext(result)
    assert action.requestID == "followup-request-id"
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_workflow.fail_outbox_action.assert_called_once()
    failed_request_id, error = mock_workflow.fail_outbox_action.call_args.args
    assert failed_request_id == request_id
    assert isinstance(error, OutgoingMessageTooLargeError)
    # server.py maps this exact string to RESOURCE_EXHAUSTED - pin it.
    assert str(error) == OUTGOING_MESSAGE_TOO_LARGE
    # Both actions are observed; only the oversized one is counted.
    assert mock_metrics.observe_outgoing_action_bytes.call_count == 2
    mock_metrics.count_oversized_outgoing_action.assert_called_once_with(
        action_class="runCommand"
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.duo_workflow_metrics")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_send_events_oversized_new_checkpoint_does_not_cancel_workflow(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_metrics,
    servicer,
):
    """An oversized newCheckpoint must be skipped without cancelling the workflow task or failing the outbox."""
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    mock_workflow_task = MagicMock()
    mock_workflow = MagicMock()

    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=[
            # Content is irrelevant: send_events always overwrites it with
            # most_recent_new_checkpoint(). Only HasField("newCheckpoint") matters.
            contract_pb2.Action(newCheckpoint=contract_pb2.NewCheckpoint()),
            contract_pb2.Action(newCheckpoint=contract_pb2.NewCheckpoint()),
            OutboxSignal.NO_MORE_OUTBOUND_REQUESTS,
        ]
    )

    mock_notifier = MagicMock()
    mock_notifier.most_recent_checkpoint_number = MagicMock(side_effect=[1, 2])
    # First call returns an oversized checkpoint; second returns a small one.
    oversized_cp = contract_pb2.NewCheckpoint(checkpoint="x" * (5 * 1024 * 1024))
    small_cp = contract_pb2.NewCheckpoint(checkpoint='{"small": true}')
    mock_notifier.most_recent_new_checkpoint = MagicMock(
        side_effect=[oversized_cp, small_cp]
    )
    mock_workflow.checkpoint_notifier = mock_notifier

    yielded = []
    async for action in servicer.send_events(mock_workflow, mock_workflow_task):
        yielded.append(action)

    # The oversized checkpoint must be skipped; the small one must be yielded.
    assert len(yielded) == 1
    mock_workflow_task.cancel.assert_not_called()
    mock_workflow.fail_outbox_action.assert_not_called()
    mock_metrics.count_oversized_outgoing_action.assert_called_once_with(
        action_class="newCheckpoint"
    )
    mock_metrics.observe_outgoing_action_bytes.assert_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_when_nothing_in_outbox(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    def side_effect():
        mock_workflow.is_done = True
        return OutboxSignal.NO_MORE_OUTBOUND_REQUESTS

    mock_workflow.get_from_outbox = AsyncMock(side_effect=side_effect)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    assert isinstance(result, AsyncIterable)
    with pytest.raises(StopAsyncIteration):
        await anext(result)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_workflow_is_cancelled_on_parent_task_cancellation(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Test that workflow task is properly cancelled when parent task is cancelled."""
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=asyncio.CancelledError("Task cancelled")
    )

    real_workflow_task: asyncio.Task = None
    original_create_task = asyncio.create_task

    def mock_create_task(coro, **kwargs):
        nonlocal real_workflow_task
        if real_workflow_task:
            return original_create_task(coro, **kwargs)

        real_workflow_task = original_create_task(coro, **kwargs)
        return real_workflow_task

    with patch("asyncio.create_task", side_effect=mock_create_task):
        result = servicer.ExecuteWorkflow(
            start_request_iterator,
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )

        with pytest.raises(asyncio.CancelledError):
            await anext(result)

        assert real_workflow_task is not None
        assert real_workflow_task.cancelled()

        mock_context.set_code.assert_called_once_with(grpc.StatusCode.CANCELLED)


def _make_notifiable_with_envelope_cause(detail: str) -> NotifiableAgentException:
    """Build a NotifiableAgentException chained from EnvelopeVersionMismatchException.

    This mirrors the actual raise path in base.py: the server checks
    ``workflow.last_error.__cause__`` for EnvelopeVersionMismatchException, not
    ``workflow.last_error`` itself.
    """
    cause = EnvelopeVersionMismatchException(detail)
    exc = NotifiableAgentException(
        "Your GitLab instance sent additional context in an incompatible version.",
        internal_detail=detail,
    )
    exc.__cause__ = cause
    return exc


def _chained(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


def _with_context(error: BaseException, context: BaseException) -> BaseException:
    error.__context__ = context
    return error


def _cyclic_error() -> BaseException:
    first, second = RuntimeError("first"), RuntimeError("second")
    first.__cause__, second.__cause__ = second, first
    return first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_error,successful_execution,stop_reason,expected_status,expected_detail_prefix",
    [
        (None, True, None, grpc.StatusCode.OK, "workflow execution success"),
        (
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            False,
            None,
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            "WORKHORSE_SERVER_SHUTDOWN",
            grpc.StatusCode.UNAVAILABLE,
            "workflow execution interrupted:",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            DWS_SERVER_SHUTDOWN_STOP_REASON,
            grpc.StatusCode.UNAVAILABLE,
            "workflow execution interrupted:",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            DWS_STREAM_LIMIT_STOP_REASON,
            grpc.StatusCode.UNAVAILABLE,
            "workflow execution interrupted:",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            "WORKHORSE_WEBSOCKET_PING_FAILED",
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            "WORKHORSE_WEBSOCKET_PONG_TIMEOUT",
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            False,
            "WORKHORSE_RUN_LIMIT",
            grpc.StatusCode.UNAVAILABLE,
            "workflow execution interrupted:",
        ),
        (
            ValueError("Some error"),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: ValueError: Some error",
        ),
        (
            None,
            False,
            None,
            grpc.StatusCode.UNKNOWN,
            "RPC ended with unknown workflow state:",
        ),
        (
            ForbiddenStatusEvent(
                message="Sessions status cannot be updated due to 403 response",
                status_event="start",
            ),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            "workflow execution didn't start due to forbidden response",
        ),
        (
            ForbiddenStatusEvent(
                message="Sessions status cannot be updated due to 403 response",
                status_event="finish",
            ),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: ForbiddenStatusEvent: Sessions status cannot be updated due to 403 response",
        ),
        (
            InvalidWorkflowIdException(
                "Workflow not found for workflow ID: invalid-id"
            ),
            False,
            None,
            grpc.StatusCode.INVALID_ARGUMENT,
            "Invalid workflow ID:",
        ),
        (
            CreatedWorkflowHasCheckpoints(
                {"threadTs": "some-ts", "compressedCheckpoint": "eJyVVFFv"}
            ),
            False,
            None,
            grpc.StatusCode.FAILED_PRECONDITION,
            "Workflow with status 'created' should not have existing checkpoints",
        ),
        (
            UnsupportedStatusEvent("some other unsupported status event"),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: UnsupportedStatusEvent:",
        ),
        (
            _make_notifiable_with_envelope_cause(
                "Envelope 'agent_platform_standard_context' version '2.0.0' "
                "does not satisfy the required constraint '^1.0.0'."
            ),
            False,
            None,
            grpc.StatusCode.FAILED_PRECONDITION,
            "Envelope 'agent_platform_standard_context' version '2.0.0'",
        ),
        (
            InvalidRequestException(
                "RESPONSE event must include a non-empty message. "
                "The workflow remains paused; please provide real user input to continue."
            ),
            False,
            None,
            grpc.StatusCode.INVALID_ARGUMENT,
            "RESPONSE event must include a non-empty message.",
        ),
        (
            MissingAdditionalContextError(
                "Missing required input 'context:inputs.issue_context.iid': "
                "'issue_context' not found in state.",
                category="issue_context",
            ),
            False,
            None,
            grpc.StatusCode.INVALID_ARGUMENT,
            "Missing required input 'context:inputs.issue_context.iid': "
            "'issue_context' not found in state.",
        ),
        (
            KeyError(
                "Missing required input 'context:issue_iid': "
                "'issue_iid' not found in state."
            ),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: KeyError:",
        ),
        (
            WorkflowAlreadyFinishedException(
                "Session has already finished and cannot be resumed."
            ),
            False,
            None,
            grpc.StatusCode.OK,
            "workflow already finished",
        ),
        (
            SessionAlreadyStopped(WorkflowStatusEventEnum.RETRY, {}),
            False,
            None,
            grpc.StatusCode.OK,
            "workflow already stopped",
        ),
        (
            RestrictedModelAccessError(),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            "Model not available for this flow",
        ),
        (
            _chained(RuntimeError("prompt build failed"), RestrictedModelAccessError()),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            "Model not available for this flow",
        ),
        (
            _chained(
                RuntimeError("outer"),
                _chained(ValueError("inner"), RestrictedModelAccessError()),
            ),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            "Model not available for this flow",
        ),
        (
            _with_context(
                RuntimeError("unrelated error in except"), RestrictedModelAccessError()
            ),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: RuntimeError",
        ),
        (
            _cyclic_error(),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "workflow execution failure: RuntimeError",
        ),
        (
            asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            BOUNDARY_TOKEN_EXPIRED_DETAILS,
        ),
        (
            WorkflowTokenRejectedError(
                "Workflow token is not authorized for the requested workflow"
            ),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            "Workflow token is not authorized for the requested workflow",
        ),
        (
            CatalogItemsError("Item 'gid://gitlab/Ai::Catalog::Item/7' is not enabled"),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            CATALOG_REFUSAL_DETAILS,
        ),
        (
            CatalogItemsFetchError("HTTP 404: not found", status_code=404),
            False,
            None,
            grpc.StatusCode.PERMISSION_DENIED,
            CATALOG_REFUSAL_DETAILS,
        ),
        (
            # A 5xx with retries exhausted is a server fault, not a refusal. The message
            # embeds GitLab's body ("upstream down"), so the details must stay static.
            CatalogItemsFetchError("HTTP 503: upstream down", status_code=503),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            CATALOG_FETCH_FAILED_DETAILS,
        ),
        (
            # A 2xx with a malformed body (no status) is a server fault too, never a refusal
            # (see is_catalog_refusal). Its body must not reach the gRPC status details.
            CatalogItemsFetchError("expected object, got list"),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            CATALOG_FETCH_FAILED_DETAILS,
        ),
        (
            # GitLab could not list the session's mailbox messages: a fault on its side, not bad input.
            MailboxListError(),
            False,
            None,
            grpc.StatusCode.INTERNAL,
            "The session's messages could not be read from GitLab. Try again.",
        ),
        (
            # The flow ran where no one can approve a tool call: not a service fault.
            ToolApprovalUnavailableError(["run_command", "create_issue"]),
            False,
            None,
            grpc.StatusCode.FAILED_PRECONDITION,
            TOOL_APPROVAL_UNAVAILABLE_DETAILS,
        ),
    ],
)
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_status_codes(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    workflow_error,
    successful_execution,
    stop_reason,
    expected_status,
    expected_detail_prefix,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Test that ExecuteWorkflow sets correct status codes for different workflow states."""
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=successful_execution)
    mock_workflow.last_error = workflow_error
    mock_workflow.last_gitlab_status = "test_status"
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    mock_monitoring_context = MagicMock()
    mock_monitoring_context.workflow_stop_reason = stop_reason
    mock_current_monitoring_context.get.return_value = mock_monitoring_context

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.set_code.assert_called_once_with(expected_status)
    actual_detail = mock_context.set_details.call_args[0][0]
    assert actual_detail.startswith(expected_detail_prefix)
    # Checkpoint content can carry conversation content and must never reach the details.
    assert "compressedCheckpoint" not in actual_detail
    # A catalog fetch failure embeds GitLab's raw response body in its message; the gRPC
    # status details are static, so that body must never appear in them.
    if expected_detail_prefix == CATALOG_FETCH_FAILED_DETAILS:
        assert actual_detail == CATALOG_FETCH_FAILED_DETAILS
        assert "upstream down" not in actual_detail
        assert "got list" not in actual_detail
    # The tool names stay in the logs.
    if expected_detail_prefix == TOOL_APPROVAL_UNAVAILABLE_DETAILS:
        assert actual_detail == TOOL_APPROVAL_UNAVAILABLE_DETAILS


async def _run_with_stream_token_expiring_in(
    expires_in,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
    graph_ended=False,
):
    """Run a flow on a stream whose token expires ``expires_in`` seconds from now (None: an ungoverned stream).

    Returns the workflow mock once the stream has ended.
    """
    client_done = asyncio.Event()

    async def open_client_stream():
        # The client keeps the stream open, as a flow waiting on its run does.
        yield start_workflow_client_event
        await client_done.wait()

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=False)
    mock_workflow.last_error = None
    mock_workflow.last_gitlab_status = "test_status"
    mock_workflow.graph_ended = graph_ended
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def run(_goal):
        try:
            await asyncio.sleep(0.2)
            mock_workflow.successful_execution.return_value = True
        except asyncio.CancelledError as err:
            mock_workflow.last_error = err

    mock_workflow.run = run
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_current_monitoring_context.get.return_value = MagicMock(
        workflow_stop_reason=None
    )

    token = stream_token_expires_at_ctx.set(
        None if expires_in is None else int(time.time()) + expires_in
    )
    try:
        result = servicer.ExecuteWorkflow(
            open_client_stream(),
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )
        with pytest.raises(StopAsyncIteration):
            await anext(result)
    finally:
        client_done.set()
        stream_token_expires_at_ctx.reset(token)
    return mock_workflow


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_ends_a_governed_run_when_its_token_expires(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A run on a governed stream stops when the token it opened with expires."""
    mock_workflow = await _run_with_stream_token_expiring_in(
        -1,
        mock_resolve_flow,
        mock_abstract_workflow_class,
        mock_current_monitoring_context,
        start_workflow_client_event,
        mock_context,
        servicer,
    )

    assert AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED in str(mock_workflow.last_error)
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.PERMISSION_DENIED)
    mock_context.set_details.assert_called_once_with(BOUNDARY_TOKEN_EXPIRED_DETAILS)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_does_not_end_a_run_whose_graph_ended_before_its_token_expired(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A finished graph only has teardown left, which a cancel at expiry would fail."""
    mock_workflow = await _run_with_stream_token_expiring_in(
        -1,
        mock_resolve_flow,
        mock_abstract_workflow_class,
        mock_current_monitoring_context,
        start_workflow_client_event,
        mock_context,
        servicer,
        graph_ended=True,
    )

    assert mock_workflow.last_error is None
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_does_not_end_a_run_already_stopping_for_another_reason(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A stop already under way keeps its own outcome when the token expires."""
    # A side effect wins over the return value the harness sets.
    mock_current_monitoring_context.get.side_effect = lambda *_args, **_kwargs: (
        MagicMock(workflow_stop_reason="user stop")
    )
    mock_workflow = await _run_with_stream_token_expiring_in(
        -1,
        mock_resolve_flow,
        mock_abstract_workflow_class,
        mock_current_monitoring_context,
        start_workflow_client_event,
        mock_context,
        servicer,
    )

    assert mock_workflow.last_error is None


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_does_not_replace_a_cancel_already_under_way_at_token_expiry(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A run being cancelled when the token expires keeps the cancel it already has."""
    received = []

    async def stopped_by_the_user(_goal):
        asyncio.current_task().cancel("stopped by the user")
        try:
            await asyncio.sleep(0.2)
        except asyncio.CancelledError as err:
            received.append(str(err))
            # The stop is still winding down when the token expires, within the next second.
            try:
                await asyncio.sleep(1.5)
            except asyncio.CancelledError as again:
                received.append(str(again))

    def build_workflow(*_args, **_kwargs):
        # Built after the harness set the workflow up, so this run replaces the harness's.
        workflow = mock_abstract_workflow_class.return_value
        workflow.run = stopped_by_the_user
        return workflow

    mock_abstract_workflow_class.side_effect = build_workflow
    await _run_with_stream_token_expiring_in(
        1,
        mock_resolve_flow,
        mock_abstract_workflow_class,
        mock_current_monitoring_context,
        start_workflow_client_event,
        mock_context,
        servicer,
    )

    assert received == ["stopped by the user"]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_keeps_a_governed_run_past_its_token_expiry_when_the_cut_off_is_off(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
    monkeypatch,
):
    """DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED=false turns off only the cut-off at token expiry."""
    monkeypatch.setenv("DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED", "false")
    _boundary_token_expiry_enabled.cache_clear()
    try:
        mock_workflow = await _run_with_stream_token_expiring_in(
            -1,
            mock_resolve_flow,
            mock_abstract_workflow_class,
            mock_current_monitoring_context,
            start_workflow_client_event,
            mock_context,
            servicer,
        )
    finally:
        _boundary_token_expiry_enabled.cache_clear()

    assert mock_workflow.last_error is None
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_leaves_an_ungoverned_run_alone(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A run on a stream with no token deadline is untouched."""
    mock_workflow = await _run_with_stream_token_expiring_in(
        None,
        mock_resolve_flow,
        mock_abstract_workflow_class,
        mock_current_monitoring_context,
        start_workflow_client_event,
        mock_context,
        servicer,
    )

    assert mock_workflow.last_error is None
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_ends_a_governed_run_waiting_on_a_tool_answer_at_token_expiry(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A governed run waiting on the client's answer to a tool's HTTP request ends when its token expires, with no
    further model call."""
    outbox = Outbox()
    client_done = asyncio.Event()
    model_calls_after_tool: list[float] = []

    async def open_client_stream():
        # The client holds the tool answer: it keeps the stream open and never answers.
        yield start_workflow_client_event
        await client_done.wait()

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=False)
    mock_workflow.last_error = None
    mock_workflow.last_gitlab_status = "test_status"
    mock_workflow.graph_ended = False
    mock_workflow.get_from_outbox = outbox.get

    async def run(_goal):
        try:
            await ExecutorGitLabHttpClient(outbox, rest_timeout=30).aget(
                "/api/v4/projects/1"
            )
            model_calls_after_tool.append(time.time())
            mock_workflow.successful_execution.return_value = True
        except asyncio.CancelledError as err:
            mock_workflow.last_error = err
        finally:
            outbox.close()

    mock_workflow.run = run
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_current_monitoring_context.get.return_value = MagicMock(
        workflow_stop_reason=None
    )

    expires_at = int(time.time()) + 1
    token = stream_token_expires_at_ctx.set(expires_at)
    sent = []
    try:
        result = servicer.ExecuteWorkflow(
            open_client_stream(),
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )
        async with asyncio.timeout(10):
            async for action in result:
                sent.append(action.WhichOneof("action"))
    finally:
        client_done.set()
        stream_token_expires_at_ctx.reset(token)

    assert sent == ["runHTTPRequest"]
    assert model_calls_after_tool == []
    assert AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED in str(mock_workflow.last_error)
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.PERMISSION_DENIED)
    mock_context.set_details.assert_called_once_with(BOUNDARY_TOKEN_EXPIRED_DETAILS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_error_message,expected_status,expected_detail_prefix",
    [
        (
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            # Tuple-style error from LangGraph cleanup
            (AIO_CANCEL_STOP_WORKFLOW_REQUEST, "<Task cancelled>"),
            grpc.StatusCode.OK,
            "workflow execution stopped",
        ),
        (
            # The token-expiry cancel can land in the run's teardown, after its own handler.
            AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
            grpc.StatusCode.PERMISSION_DENIED,
            BOUNDARY_TOKEN_EXPIRED_DETAILS,
        ),
        (
            "Some other cancellation",
            grpc.StatusCode.CANCELLED,
            "RPC cancelled by client",
        ),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.log_exception")
async def test_execute_workflow_cancellation_handling(
    mock_log_exception,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    cancel_error_message,
    expected_status,
    expected_detail_prefix,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Test that ExecuteWorkflow handles different CancelledError scenarios correctly.

    This test verifies that:
    1. Simple string error messages are handled correctly
    2. Tuple-style error messages (from LangGraph cleanup) are handled correctly
    3. Cancellations are expected and are not reported as errors
    """
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "retry"
    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=asyncio.CancelledError(cancel_error_message)
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(asyncio.CancelledError):
        await anext(result)

    # Verify status code and details
    mock_context.set_code.assert_called_once_with(expected_status)
    actual_detail = mock_context.set_details.call_args[0][0]
    assert actual_detail.startswith(expected_detail_prefix)

    # Neither the RPC cancellation nor the workflow task honouring it is an error
    mock_log_exception.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outbox_error,service_error",
    [
        (RuntimeError("boom"), True),
        (asyncio.CancelledError("Some other cancellation"), False),
        # gRPC closed the response stream, for example after the client went away.
        (GeneratorExit(), False),
    ],
    ids=["gitlab_side_failure", "client_cancellation", "response_stream_closed"],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_abort_marks_gitlab_side_failures(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    outbox_error,
    service_error,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """The run is cancelled with a message that tells a GitLab-side failure of the RPC from a client cancellation."""

    async def open_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield start_workflow_client_event
        # The client stream stays open, so only the outbox error can abort the run.
        await asyncio.Event().wait()

    run_started = asyncio.Event()
    run_cancelled: asyncio.Future = asyncio.get_running_loop().create_future()

    async def run(*_args, **_kwargs):
        run_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as err:
            run_cancelled.set_result(err)
            raise

    async def get_from_outbox():
        await run_started.wait()
        raise outbox_error

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = run
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    mock_workflow.get_from_outbox = get_from_outbox
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        open_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises((StopAsyncIteration, asyncio.CancelledError)):
        await anext(result)

    message = cancel_message(run_cancelled.result())
    assert message is not None
    assert message.startswith(AIO_CANCEL_SERVICE_ERROR) is service_error
    assert type(outbox_error).__name__ in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_error_message,expect_marked_closed",
    [
        ("Some other cancellation", True),
        (AIO_CANCEL_STOP_WORKFLOW_REQUEST, False),
        (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, False),
        (AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED, False),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_marks_client_stream_closed_on_client_cancellation(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    cancel_error_message,
    expect_marked_closed,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    """A client cancellation fails outbox actions at once; a stop request keeps the stream usable."""

    async def open_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield start_workflow_client_event
        # The client stream stays open, so only the cancellation can mark it closed.
        await asyncio.Event().wait()

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=asyncio.CancelledError(cancel_error_message)
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        open_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(asyncio.CancelledError):
        await anext(result)

    assert mock_workflow.mark_client_stream_closed.called is expect_marked_closed


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_marks_client_stream_closed_when_client_stream_ends(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    """When the client stream ends, outbox actions fail at once instead of waiting out their timeouts."""
    client_stream_closed = asyncio.Event()

    async def run_until_cancelled(_goal):
        await asyncio.Event().wait()

    async def get_from_outbox():
        await client_stream_closed.wait()
        return OutboxSignal.NO_MORE_OUTBOUND_REQUESTS

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = run_until_cancelled
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    mock_workflow.mark_client_stream_closed = MagicMock(
        side_effect=client_stream_closed.set
    )
    mock_workflow.get_from_outbox = get_from_outbox
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(asyncio.CancelledError):
        await anext(result)

    mock_workflow.mark_client_stream_closed.assert_called()
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.CANCELLED)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.log_exception")
async def test_execute_workflow_reports_task_ignoring_cancellation(
    mock_log_exception,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    """A workflow task that outlives TASK_CANCELLATION_TIMEOUT is still reported as an error."""
    cancellation_timeout = 0.01

    async def run_ignoring_cancellation(_goal):
        # Keep running for well past the timeout (e.g. stuck cleanup), then honour the cancellation.
        deadline = asyncio.get_running_loop().time() + cancellation_timeout * 20
        while asyncio.get_running_loop().time() < deadline:
            try:
                await asyncio.sleep(cancellation_timeout)
            except asyncio.CancelledError:
                pass
        raise asyncio.CancelledError()

    async def fail_after_workflow_starts():
        await asyncio.sleep(0)
        raise RuntimeError("send failed")

    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = run_ignoring_cancellation
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    mock_workflow.get_from_outbox = fail_after_workflow_starts
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    with patch.object(servicer, "TASK_CANCELLATION_TIMEOUT", cancellation_timeout):
        result = servicer.ExecuteWorkflow(
            start_request_iterator,
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )

        with pytest.raises(StopAsyncIteration):
            await anext(result)

    logged = [c.args[0] for c in mock_log_exception.call_args_list]
    assert [type(e) for e in logged] == [RuntimeError, TimeoutError]


async def _start_workflow_and_drain(
    mock_resolve_flow, mock_abstract_workflow_class, request_iterator, context, servicer
):
    workflow = mock_abstract_workflow_class.return_value
    workflow.is_done = False
    workflow.run = AsyncMock()
    workflow.cleanup = AsyncMock()
    workflow.get_from_outbox = AsyncMock(
        side_effect=[OutboxSignal.NO_MORE_OUTBOUND_REQUESTS]
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    result = servicer.ExecuteWorkflow(
        request_iterator,
        context,
        internal_event_client=create_mock_internal_event_client(),
    )
    async for _ in result:
        pass


@pytest.mark.asyncio
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_logs_when_client_owns_path_policy(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_log,
    start_workflow_client_event,
    mock_context,
    servicer,
    client_owns_path_policy,
):
    start_workflow_client_event.startRequest.clientCapabilities[:] = [
        "file_access_policy"
    ]

    async def request_iterator():
        yield start_workflow_client_event

    await _start_workflow_and_drain(
        mock_resolve_flow,
        mock_abstract_workflow_class,
        request_iterator(),
        mock_context,
        servicer,
    )

    messages = [c.args[0] for c in mock_log.info.call_args_list]
    assert any("Client owns file-path policy" in m for m in messages)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_does_not_log_path_policy_without_capability(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_log,
    start_request_iterator,
    mock_context,
    servicer,
):
    await _start_workflow_and_drain(
        mock_resolve_flow,
        mock_abstract_workflow_class,
        start_request_iterator,
        mock_context,
        servicer,
    )

    messages = [c.args[0] for c in mock_log.info.call_args_list]
    assert not any("Client owns file-path policy" in m for m in messages)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@pytest.mark.parametrize(
    ("unidirectional_streaming_enabled", "request_iterator_count"),
    [
        ("", 6),
        ("enabled", 3),
    ],
)
async def test_execute_workflow(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    unidirectional_streaming_enabled,
    request_iterator_count,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    mock_workflow_instance = mock_abstract_workflow_class.return_value
    mock_workflow_instance.is_done = False
    mock_workflow_instance.run = AsyncMock()
    mock_workflow_instance.cleanup = AsyncMock()

    checkpoint = contract_pb2.NewCheckpoint(checkpoint='{"checkpoint":1}')
    mock_notifier = MagicMock()
    mock_notifier.most_recent_checkpoint_number = MagicMock(side_effect=[1, 2, 3, 4])
    mock_notifier.most_recent_new_checkpoint = MagicMock(return_value=checkpoint)
    mock_workflow_instance.checkpoint_notifier = mock_notifier

    mock_workflow_instance.get_from_outbox = AsyncMock(
        side_effect=[
            contract_pb2.Action(
                newCheckpoint=contract_pb2.NewCheckpoint(), requestID="1"
            ),
            contract_pb2.Action(requestID="2"),
            contract_pb2.Action(
                newCheckpoint=contract_pb2.NewCheckpoint(), requestID="3"
            ),
            contract_pb2.Action(requestID="4"),
            contract_pb2.Action(
                newCheckpoint=contract_pb2.NewCheckpoint(), requestID="5"
            ),
            contract_pb2.Action(
                newCheckpoint=contract_pb2.NewCheckpoint(), requestID="6"
            ),
            OutboxSignal.NO_MORE_OUTBOUND_REQUESTS,
        ]
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield start_workflow_client_event

        for _ in range(request_iterator_count):
            yield contract_pb2.ClientEvent(
                actionResponse=contract_pb2.ActionResponse(
                    plainTextResponse=contract_pb2.PlainTextResponse(
                        response="the response"
                    )
                )
            )

    mock_context.invocation_metadata.return_value = [
        ("x-gitlab-unidirectional-streaming", unidirectional_streaming_enabled),
    ]
    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    assert isinstance(result, AsyncIterable)
    assert (await anext(result)).WhichOneof("action") == "newCheckpoint"
    assert (await anext(result)).WhichOneof("action") != "newCheckpoint"
    assert (await anext(result)).WhichOneof("action") == "newCheckpoint"
    assert (await anext(result)).WhichOneof("action") != "newCheckpoint"
    assert (await anext(result)).WhichOneof("action") == "newCheckpoint"
    assert (await anext(result)).WhichOneof("action") == "newCheckpoint"
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    assert (
        mock_workflow_instance.set_action_response.call_count == request_iterator_count
    )

    assert client_capabilities.get() == {"capability_a", "capability_b"}


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(
    os.environ,
    {
        "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_generate_token_reuses_the_loaded_signing_key(
    mock_token_authority,
    mock_context,
    servicer,
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)
    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    first, second = (
        token_authority_call.args[0]
        for token_authority_call in mock_token_authority.call_args_list
    )
    assert isinstance(first, Key)
    assert first is second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scopes",
    [["duo_agent_platform", "duo_chat", "include_file_context", "unknown_scope"]],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token(
    mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    args = mock_token_authority.return_value.encode.call_args.args
    passed_scopes = args[-1]
    assert set(passed_scopes) == {
        "duo_agent_platform",
        "duo_chat",
        "include_file_context",
    }
    mock_generate_token_response.assert_called_once_with(
        token="token",
        expiresAt=one_hour_later,
        server_capabilities=[
            "tool_call_approval",
            "tool_call_pattern_approval",
            "flow_semantic_versioning",
            "inline_flow_config_binding",
            "fetch_flow_config",
            "fetch_ai_catalog_items",
            "model_boundary",
        ],
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_carries_instance_uuid_from_subject(
    mock_token_authority,
    mock_context,
):
    # Self-hosted instances sign their own tokens: the UUID is in ``sub`` and there is no
    # ``gitlab_instance_uid``.
    claims = UserClaims(
        scopes=["duo_agent_platform"],
        issuer="https://gitlab.example.com",
        subject="instance-uuid",
        gitlab_realm="self-managed",
    )
    current_user.set(CloudConnectorUser(authenticated=True, claims=claims))
    servicer = DuoWorkflowService()
    mock_token_authority.return_value.encode.return_value = ("token", 0)

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["gitlab_instance_uid"] == "instance-uuid"


def test_flow_config_digest_is_independent_of_map_insertion_order():
    first = struct_pb2.Struct()
    first.update({"name": "catalog-flow", "config": {"enabled": True, "count": 2}})
    second = struct_pb2.Struct()
    second.update({"config": {"count": 2, "enabled": True}, "name": "catalog-flow"})

    assert _flow_config_digest(first) == _flow_config_digest(second)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra", [{"flow_config_digest": "untrusted-incoming-digest"}]
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_binds_authoritative_inline_flow_config(
    mock_token_authority,
    mock_context,
    servicer,
    simple_flow_config,
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    flow_config = struct_pb2.Struct()
    flow_config.update(simple_flow_config)

    await servicer.GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config=flow_config), mock_context
    )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["flow_config_digest"] == _flow_config_digest(flow_config)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra", [None, {"flow_config_digest": "untrusted-incoming-digest"}]
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_without_inline_flow_config_has_no_digest_binding(
    mock_token_authority,
    mock_context,
    servicer,
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert "flow_config_digest" not in extra_claims


CUSTOMERS_DOT_ISSUER = "https://customers.gitlab.com"
GITLAB_COM_ISSUER = "https://gitlab.com"
_ORGANIZATION_CLAIMS = {
    "gitlab_organization_uuid": "5a3c7a4e-0000-4000-8000-000000000001",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incoming_claims,incoming_issuer,incoming_realm,instance_uid,propagated",
    [
        pytest.param(
            _ORGANIZATION_CLAIMS, GITLAB_COM_ISSUER, "saas", "uid-1", True, id="saas"
        ),
        pytest.param(
            _ORGANIZATION_CLAIMS,
            GITLAB_COM_ISSUER,
            "saas",
            None,
            True,
            id="saas-no-uid",
        ),
        # The re-minted token takes its realm from the unsigned x-gitlab-realm header (saas in this test), so a claim an
        # instance reported must not be copied, even next to a verified instance identity.
        pytest.param(
            _ORGANIZATION_CLAIMS,
            CUSTOMERS_DOT_ISSUER,
            "self-managed",
            "uid-1",
            False,
            id="self-managed-with-uid",
        ),
        pytest.param(
            _ORGANIZATION_CLAIMS,
            CUSTOMERS_DOT_ISSUER,
            "self-managed",
            None,
            False,
            id="self-managed-no-uid",
        ),
        pytest.param(
            _ORGANIZATION_CLAIMS,
            CUSTOMERS_DOT_ISSUER,
            "dedicated",
            None,
            False,
            id="dedicated",
        ),
        pytest.param({}, GITLAB_COM_ISSUER, "saas", "uid-1", False, id="no-claims"),
    ],
)
@patch("duo_workflow_service.server.oidc_gitlab_url", return_value=GITLAB_COM_ISSUER)
@patch.dict(
    os.environ,
    {
        "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_generate_token_propagates_organization_claims_end_to_end(
    _mock_oidc_gitlab_url,
    mock_context,
    incoming_claims,
    incoming_issuer,
    incoming_realm,
    instance_uid,
    propagated,
):
    """Propagate the organization UUID only for a caller whose verified token comes from GitLab.com."""
    incoming_user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_agent_platform"], gitlab_instance_uid=instance_uid
        ),
    )
    incoming_token = _token_issued_by(
        incoming_issuer,
        "user-1",
        incoming_realm,
        incoming_user,
        "1234",
        ["duo_agent_platform"],
        extra_claims={"gitlab_root_namespace_id": "123", **incoming_claims},
    )
    provider = CompositeProvider(
        [LocalAuthProvider(structlog, TEST_PRIVATE_KEY, TEST_PUBLIC_KEY)], structlog
    )
    decoded_user = provider.authenticate(incoming_token)
    assert (
        decoded_user.claims.gitlab_organization_uuid or None
    ) == incoming_claims.get("gitlab_organization_uuid")

    current_user.set(decoded_user)
    mock_context.invocation_metadata.return_value = [
        ("x-gitlab-global-user-id", "user-1"),
        ("x-gitlab-realm", "saas"),
        ("x-gitlab-instance-id", "1234"),
    ]

    response = await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(), mock_context
    )
    minted_user = provider.authenticate(response.token)

    assert minted_user.authenticated
    expected_org_uuid = (
        incoming_claims.get("gitlab_organization_uuid") if propagated else None
    )
    assert (minted_user.claims.gitlab_organization_uuid or None) == expected_org_uuid


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_encodes_with_user_lacking_gated_claims(
    mock_token_authority, mock_context
):
    """A TokenAuthority that copies claims from the user's extra claims can't bypass the reader gate."""
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            extra={**_ORGANIZATION_CLAIMS, "gitlab_root_namespace_id": "123"},
        ),
    )
    current_user.set(user)

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(), mock_context
    )

    encoded_user = mock_token_authority.return_value.encode.call_args.args[2]
    assert encoded_user.claims.extra == {"gitlab_root_namespace_id": "123"}
    assert user.claims.extra.keys() >= _ORGANIZATION_CLAIMS.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,claim,value",
    [
        ("flow_config_id", "flow_config_id", "developer"),
        ("flow_version", "flow_version", "^3.0.0"),
        ("flow_config_schema_version", "flow_config_schema_version", "experimental"),
        ("workflowID", "workflow_id", "42"),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_binds_request_claim(
    mock_token_authority,
    mock_context,
    servicer,
    field,
    claim,
    value,
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)

    await servicer.GenerateToken(
        contract_pb2.GenerateTokenRequest(**{field: value}), mock_context
    )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims[claim] == value


WORKFLOW_BINDING_ABORT = (
    grpc.StatusCode.PERMISSION_DENIED,
    "Workflow token is not authorized for the requested workflow",
)
UNBOUND_WORKFLOW_TOKEN_ABORT = (
    grpc.StatusCode.PERMISSION_DENIED,
    "Workflow token is not bound to a workflow",
)


async def _execute_workflow_with_id(servicer, mock_context, workflow_id):
    """Drive ExecuteWorkflow far enough to pass (or trip) the binding guard.

    Downstream failures are irrelevant here; the assertions below look only at
    whether the guard aborted or recorded a rejection on the workflow it built.
    `abort` is replaced with an AsyncMock because the handler awaits it and the
    shared fixture supplies a plain MagicMock.
    """
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    start_request = contract_pb2.StartWorkflowRequest(
        workflowDefinition="software_development"
    )
    start_request.workflowID = workflow_id
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    try:
        await anext(result)
    except Exception:  # pylint: disable=broad-except
        pass


def _binding_guard_aborted(mock_context) -> bool:
    return any(
        c.args == WORKFLOW_BINDING_ABORT for c in mock_context.abort.await_args_list
    )


def _recorded_token_rejection(mock_resolve_flow):
    """Return what the handler set as `token_rejection` on the workflow it built."""
    return mock_resolve_flow.return_value.factory.return_value.token_rejection


@pytest.mark.parametrize(
    "bound,requested,expected",
    [
        ("42", "42", True),
        ("42", "gid://gitlab/Ai::DuoWorkflows::Workflow/42", True),
        # Longer than Python's int-string digit limit: the matcher must say
        # mismatch rather than raise.
        ("42", "4" * 5000, False),
    ],
)
def test_workflow_binding_matches(bound, requested, expected):
    assert _workflow_binding_matches(bound, requested) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,workflow_id",
    [
        ({"workflow_id": "42"}, "99"),
        ({"workflow_id": "not-a-number"}, "42"),
        ({"workflow_id": ""}, "42"),
        ({"workflow_id": True}, "1"),
        ({"workflow_id": -5}, "5"),
        ({"workflow_id": None}, "42"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_mismatched_workflow_binding(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    workflow_id,
):
    """A mismatch for an id that names a session is carried into the run, not aborted.

    The run drops the session and fails loudly; an abort here would reach the client as a normal close with no word to
    Rails, so the handler builds the workflow and marks it instead.
    """
    await _execute_workflow_with_id(servicer, mock_context, workflow_id)

    assert not _binding_guard_aborted(mock_context)
    mock_resolve_flow.assert_called_once()
    rejection = _recorded_token_rejection(mock_resolve_flow)
    assert isinstance(rejection, WorkflowTokenRejectedError)
    assert rejection.details == WORKFLOW_BINDING_ABORT[1]
    assert rejection.drop_reason == "token_rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,workflow_id",
    [
        ({"workflow_id": ""}, "0"),
        ({"workflow_id": "0"}, "#0"),
        ({"workflow_id": "42"}, "99?gid://gitlab/Ai::DuoWorkflows::Workflow/42"),
        ({"workflow_id": "42"}, "99#gid://x/42"),
        ({"workflow_id": "42"}, "gid://gitlab/Project/42"),
        ({"workflow_id": "42"}, " 42 "),
        ({"workflow_id": "42"}, "\u0664\u0662"),
        ({"workflow_id": "42"}, "042"),
        ({"workflow_id": "42"}, "abc"),
        ({"workflow_id": "42"}, "4" * 5000),
        ({"workflow_id": 0}, "0"),
        # A `#`/global-id form matches a binding but is not URL-safe: carried raw
        # into the run its drop PATCH to /workflows/<id> would break, so a mismatch
        # on one aborts up front rather than dropping an id Rails never receives.
        ({"workflow_id": "7"}, "#42"),
        ({"workflow_id": "7"}, "gid://gitlab/Ai::DuoWorkflows::Workflow/42"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_aborts_mismatch_for_an_id_it_cannot_drop(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    workflow_id,
):
    """A mismatch aborts before any workflow setup when the requested id cannot be dropped as-is.

    Either it names no session, or it is a `#`/global-id form whose raw drop PATCH would break at Workhorse.
    """
    await _execute_workflow_with_id(servicer, mock_context, workflow_id)

    assert _binding_guard_aborted(mock_context)
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [{"workflow_id": "42"}])
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_logs_mismatched_workflow_binding(
    mock_resolve_flow,
    mock_log,
    mock_context,
    servicer,
):
    await _execute_workflow_with_id(servicer, mock_context, "9" * 100)

    # 100 digits name no session, so this mismatch takes the abort path; the
    # warning is logged on both paths and truncates the requested id.
    assert _binding_guard_aborted(mock_context)
    mock_resolve_flow.assert_not_called()
    mock_log.warning.assert_any_call(
        "Workflow token bound to a different workflow",
        bound_workflow_id="42",
        requested_workflow_id="9" * 64,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,workflow_id",
    [
        ({"workflow_id": "42"}, "42"),
        ({"workflow_id": "42"}, "gid://gitlab/Ai::DuoWorkflows::Workflow/42"),
        ({"workflow_id": "42"}, "#42"),
        ({"workflow_id": 42}, "42"),
        ({}, "42"),
        (None, "42"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_allows_matching_workflow_token(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    workflow_id,
):
    await _execute_workflow_with_id(servicer, mock_context, workflow_id)

    assert not _binding_guard_aborted(mock_context)
    mock_resolve_flow.assert_called_once()
    assert _recorded_token_rejection(mock_resolve_flow) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [{"binds_workflow": True}])
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_unbound_token_from_a_binding_instance(
    mock_resolve_flow,
    mock_log,
    mock_context,
    servicer,
):
    await _execute_workflow_with_id(servicer, mock_context, "42")

    assert mock_context.abort.await_args_list == []
    mock_resolve_flow.assert_called_once()
    rejection = _recorded_token_rejection(mock_resolve_flow)
    assert type(rejection) is WorkflowTokenRejectedError
    assert rejection.details == UNBOUND_WORKFLOW_TOKEN_ABORT[1]
    assert rejection.drop_reason == "token_rejected"
    mock_log.warning.assert_any_call(
        "Workflow token without a workflow binding",
        token_issuer=ANY,
        requested_workflow_id="42",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [{"binds_workflow": True}])
@pytest.mark.parametrize("workflow_id", ["9" * 100, "#42", "abc"])
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_aborts_unbound_token_for_an_id_it_cannot_drop(
    mock_resolve_flow,
    mock_log,
    mock_context,
    servicer,
    workflow_id,
):
    await _execute_workflow_with_id(servicer, mock_context, workflow_id)

    assert UNBOUND_WORKFLOW_TOKEN_ABORT in [
        c.args for c in mock_context.abort.await_args_list
    ]
    mock_resolve_flow.assert_not_called()
    mock_log.warning.assert_any_call(
        "Workflow token without a workflow binding",
        token_issuer=ANY,
        requested_workflow_id=workflow_id[:64],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {},
        {"binds_workflow": "true"},
        {"binds_workflow": False},
        {"binds_workflow": True, "workflow_id": "42"},
    ],
)
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_leaves_other_tokens_alone(
    mock_resolve_flow,
    mock_log,
    mock_context,
    servicer,
):
    await _execute_workflow_with_id(servicer, mock_context, "42")

    assert mock_context.abort.await_args_list == []
    mock_resolve_flow.assert_called_once()
    assert _recorded_token_rejection(mock_resolve_flow) is None
    logged = [call.args[0] for call in mock_log.warning.call_args_list if call.args]
    assert "Workflow token without a workflow binding" not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [{"workflow_id": "42"}])
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_with_empty_id_never_reaches_the_binding_guard(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """An empty workflowID is short-circuited by the usage-quota decorator.

    It returns before ExecuteWorkflow's body runs, so no claim guard sees it and nothing is aborted. Asserted here so
    the binding guard is not later widened to duplicate a check that already stops the request upstream.
    """
    await _execute_workflow_with_id(servicer, mock_context, "")

    assert not _binding_guard_aborted(mock_context)
    assert mock_context.abort.await_args_list == []
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_is_debug", [True])
@pytest.mark.parametrize(
    "claims_extra", [{"workflow_id": "42"}, {"binds_workflow": True}]
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_exempts_debug_user_from_workflow_binding(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    await _execute_workflow_with_id(servicer, mock_context, "99")

    assert not _binding_guard_aborted(mock_context)
    mock_resolve_flow.assert_called_once()
    assert _recorded_token_rejection(mock_resolve_flow) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,claims_extra",
    [
        ("flow_config_id", None),
        ("flow_config_id", {"flow_config_id": "developer"}),
        ("flow_version", None),
        ("flow_version", {"flow_version": "^3.0.0"}),
        ("flow_config_schema_version", None),
        ("flow_config_schema_version", {"flow_config_schema_version": "v1"}),
        ("workflow_id", None),
        ("workflow_id", {"workflow_id": "42"}),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_without_field_has_no_binding(
    mock_token_authority,
    mock_context,
    servicer,
    claim,
    claims_extra,
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert claim not in extra_claims


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {
            SKIP_USAGE_CUTOFF_CLAIM: True,
            "non_propagated_claim": "should_be_excluded",
        }
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_propagates_skip_usage_cutoff(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    kwargs = mock_token_authority.return_value.encode.call_args.kwargs
    assert kwargs["extra_claims"][SKIP_USAGE_CUTOFF_CLAIM] is True
    assert "non_propagated_claim" not in kwargs["extra_claims"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,claims_extra",
    [
        (
            "tool_access_policies",
            {"tool_access_policies": '{"allow": ["read_file"], "deny": []}'},
        ),
        ("tool_access_policies", {"tool_access_policies": '{"allow": [], "deny": []}'}),
        ("gitlab_root_namespace_id", {"gitlab_root_namespace_id": "123"}),
        ("gitlab_global_user_id", {"gitlab_global_user_id": "global-user-1"}),
        ("gitlab_user_id", {"gitlab_user_id": "42"}),
        ("gitlab_subject_type", {"gitlab_subject_type": "user"}),
        (
            "gitlab_self_hosted_model_fingerprints",
            {"gitlab_self_hosted_model_fingerprints": ["ktTm_EwT6572WMstsyejVw"]},
        ),
        (
            "gitlab_self_hosted_model_fingerprints",
            {"gitlab_self_hosted_model_fingerprints": []},
        ),
        ("tool_access_policies", {}),
        ("gitlab_root_namespace_id", {}),
        ("gitlab_global_user_id", {}),
        ("gitlab_user_id", {}),
        ("gitlab_subject_type", {}),
        ("gitlab_self_hosted_model_fingerprints", {}),
        ("tool_access_policies", None),
        ("gitlab_root_namespace_id", None),
        ("gitlab_global_user_id", None),
        ("gitlab_user_id", None),
        ("gitlab_subject_type", None),
        ("gitlab_self_hosted_model_fingerprints", None),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_propagates_extra_claim(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    claim,
    claims_extra,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    kwargs = mock_token_authority.return_value.encode.call_args.kwargs
    if claims_extra and claim in claims_extra:
        assert kwargs["extra_claims"].get(claim) == claims_extra[claim]
    else:
        assert claim not in kwargs["extra_claims"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {"gitlab_paid_credit_models_allowed": False},
        {"gitlab_paid_credit_models_allowed": True},
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_propagates_paid_credit_models_allowed(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    claims_extra,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert (
        extra_claims["gitlab_paid_credit_models_allowed"]
        is claims_extra["gitlab_paid_credit_models_allowed"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {},  # no gitlab_paid_credit_models_allowed
        None,  # no extra claims
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_omits_absent_paid_credit_models_allowed(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    claims_extra,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert "gitlab_paid_credit_models_allowed" not in extra_claims


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,metadata,expected_global_user_id",
    [
        # Signed claim wins over the client-supplied header
        (
            {"gitlab_global_user_id": "claim-user"},
            [("x-gitlab-global-user-id", "header-user")],
            "claim-user",
        ),
        ({"gitlab_global_user_id": "claim-user"}, [], "claim-user"),
        # Header is the fallback when the token carries no usable claim
        ({}, [("x-gitlab-global-user-id", "header-user")], "header-user"),
        (None, [("x-gitlab-global-user-id", "header-user")], "header-user"),
        (
            {"gitlab_global_user_id": ""},
            [("x-gitlab-global-user-id", "header-user")],
            "header-user",
        ),
        (
            {"gitlab_global_user_id": 123},
            [("x-gitlab-global-user-id", "header-user")],
            "header-user",
        ),
        ({}, [], None),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_resolves_global_user_id(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    metadata,
    expected_global_user_id,
):
    mock_context.invocation_metadata.return_value = metadata
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    args = mock_token_authority.return_value.encode.call_args.args
    assert args[0] == expected_global_user_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [{"binds_workflow": True}, {}],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_propagates_binds_workflow(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    claims_extra,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims.get("binds_workflow") == claims_extra.get("binds_workflow")


@pytest.mark.asyncio
@patch.dict(
    os.environ,
    {
        "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_generate_token_propagates_gitlab_root_namespace_id_end_to_end(
    mock_context,
):
    """Mints an incoming token through the real Cloud Connector encode/decode path (no mocked claims, no mocked
    TokenAuthority) and asserts the outgoing workload token still carries `gitlab_root_namespace_id`.

    Unlike the
    stubbed-claims tests above, this fails if the claim key used by the
    encoder ever drifts from the key `_PROPAGATED_EXTRA_CLAIMS` and
    `root_namespace_id_from_claims_extra` read on decode.
    """
    incoming_user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(scopes=["duo_agent_platform"], gitlab_instance_uid="uid-1"),
    )
    incoming_token = _token_issued_by(
        "gitlab-rails",
        "user-1",
        "saas",
        incoming_user,
        "1234",
        ["duo_agent_platform"],
        extra_claims={"gitlab_root_namespace_id": "123"},
    )

    provider = CompositeProvider(
        [LocalAuthProvider(structlog, TEST_PRIVATE_KEY, TEST_PUBLIC_KEY)], structlog
    )
    decoded_user = provider.authenticate(incoming_token)
    assert decoded_user.authenticated
    assert decoded_user.claims.extra["gitlab_root_namespace_id"] == "123"

    current_user.set(decoded_user)
    servicer = DuoWorkflowService()
    mock_context.invocation_metadata.return_value = [
        ("x-gitlab-global-user-id", "user-1"),
        ("x-gitlab-realm", "saas"),
        ("x-gitlab-instance-id", "1234"),
    ]

    response = await servicer.GenerateToken(
        contract_pb2.GenerateTokenRequest(), mock_context
    )

    outgoing_claims = jwt.decode(
        response.token,
        TEST_PUBLIC_KEY,
        audience="gitlab-duo-workflow-service",
        algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
    )
    assert outgoing_claims["gitlab_root_namespace_id"] == "123"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,claim,value",
    [
        ("flow_config_id", "flow_config_id", "developer"),
        ("flow_version", "flow_version", "^3.0.0"),
        ("flow_config_schema_version", "flow_config_schema_version", "experimental"),
        ("workflowID", "workflow_id", "42"),
    ],
)
@patch.dict(
    os.environ,
    {
        "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_generate_token_binds_request_claim_end_to_end(
    mock_context, field, claim, value
):
    incoming_user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(scopes=["duo_agent_platform"], gitlab_instance_uid="uid-1"),
    )
    incoming_token = _token_issued_by(
        "gitlab-rails", "user-1", "saas", incoming_user, "1234", ["duo_agent_platform"]
    )
    provider = CompositeProvider(
        [LocalAuthProvider(structlog, TEST_PRIVATE_KEY, TEST_PUBLIC_KEY)], structlog
    )
    current_user.set(provider.authenticate(incoming_token))
    mock_context.invocation_metadata.return_value = [
        ("x-gitlab-global-user-id", "user-1"),
        ("x-gitlab-realm", "saas"),
        ("x-gitlab-instance-id", "1234"),
    ]

    response = await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(**{field: value}), mock_context
    )
    decoded_user = provider.authenticate(response.token)

    assert decoded_user.authenticated
    assert decoded_user.claims.extra[claim] == value


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_without_skip_usage_cutoff(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    kwargs = mock_token_authority.return_value.encode.call_args.kwargs
    assert SKIP_USAGE_CUTOFF_CLAIM not in kwargs["extra_claims"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scopes",
    [
        [
            "duo_workflow_execute_workflow",
            "duo_chat",
            "include_file_context",
            "unknown_scope",
        ]
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_with_legacy_duo_workflow_execute_workflow_up(
    mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    args = mock_token_authority.return_value.encode.call_args.args
    passed_scopes = args[-1]
    assert set(passed_scopes) == {
        "duo_workflow_execute_workflow",
        "duo_chat",
        "include_file_context",
    }
    mock_generate_token_response.assert_called_once_with(
        token="token",
        expiresAt=one_hour_later,
        server_capabilities=[
            "tool_call_approval",
            "tool_call_pattern_approval",
            "flow_semantic_versioning",
            "inline_flow_config_binding",
            "fetch_flow_config",
            "fetch_ai_catalog_items",
            "model_boundary",
        ],
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_returns_server_capabilities(
    mock_token_authority, mock_context, servicer
):
    """Test that GenerateToken returns server capabilities in the response."""
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    expires_at_timestamp = int(one_hour_later.timestamp())
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", expires_at_timestamp)
    )

    response = await servicer.GenerateToken(
        contract_pb2.GenerateTokenRequest(), mock_context
    )

    # Verify the response includes server capabilities
    assert response.token == "token"
    assert response.expiresAt == expires_at_timestamp
    assert response.server_capabilities == [
        "tool_call_approval",
        "tool_call_pattern_approval",
        "flow_semantic_versioning",
        "inline_flow_config_binding",
        "fetch_flow_config",
        "fetch_ai_catalog_items",
        "model_boundary",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("issuer", ["gitlab-duo-workflow-service"])
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_with_self_signed_token_issuer(mock_context, servicer):

    with pytest.raises(grpc.RpcError):
        await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Unauthorized to generate token"
    )


@pytest.mark.asyncio
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_unauthorized_for_chat_workflow(
    auth_user, mock_context, servicer
):
    # Mock the can method to return False for chat primitive
    auth_user.can = MagicMock(return_value=False)

    request = contract_pb2.GenerateTokenRequest(workflowDefinition="chat")

    with pytest.raises(grpc.RpcError):
        await servicer.GenerateToken(request, mock_context)

    # Verify user.can was called with DUO_CHAT primitive
    auth_user.can.assert_called_once_with(
        unit_primitive=GitLabUnitPrimitive.DUO_CHAT,
        disallowed_issuers=[CloudConnectorConfig().service_name],
    )

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Unauthorized to generate token"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["duo_chat"]])
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_unauthorized_for_any_flow(
    auth_user, mock_context, servicer
):
    # Mock the can method to return False for chat primitive
    auth_user.can = MagicMock(return_value=False)

    request = contract_pb2.GenerateTokenRequest(workflowDefinition="agent")

    with pytest.raises(grpc.RpcError):
        await servicer.GenerateToken(request, mock_context)

    auth_user.can.assert_has_calls(
        [
            call(
                unit_primitive=GitLabUnitPrimitive.DUO_AGENT_PLATFORM,
                disallowed_issuers=[CloudConnectorConfig().service_name],
            ),
            call(
                unit_primitive=GitLabUnitPrimitive.DUO_WORKFLOW_EXECUTE_WORKFLOW,
                disallowed_issuers=[CloudConnectorConfig().service_name],
            ),
        ]
    )

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Unauthorized to generate token"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reflection_enabled",
    [False, True],
)
@patch("duo_workflow_service.server.setup_signal_handlers")
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
async def test_grpc_server(
    mock_cloud_connector_ready,
    mock_setup_signal_handlers,
    reflection_enabled,
    mock_litellm_module_level_aclient,
):
    """Test that the gRPC server starts correctly and sets up signal handlers."""
    mock_server = AsyncMock()
    mock_server.add_insecure_port.return_value = None
    mock_server.start.return_value = None
    mock_server.wait_for_termination.return_value = None

    env = {
        "DUO_WORKFLOW_AUTH__ENABLED": "true",
        "DUO_WORKFLOW_GRPC_REFLECTION_ENABLED": (
            "true" if reflection_enabled else "false"
        ),
    }

    with (
        patch.dict(os.environ, env),
        patch(
            "duo_workflow_service.server.grpc.aio.server",
            return_value=mock_server,
        ),
        patch(
            "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
        ) as mock_add_servicer,
        patch(
            "duo_workflow_service.server.reflection.enable_server_reflection"
        ) as mock_enable_reflection,
        patch("duo_workflow_service.server.MonitoringInterceptor"),
    ):
        mock_config = create_mock_default_config()
        await serve(mock_config, 50052)

    mock_server.add_insecure_port.assert_called_once_with("[::]:50052")
    mock_server.start.assert_called_once()
    mock_server.wait_for_termination.assert_called_once()
    mock_add_servicer.assert_called_once()
    if reflection_enabled:
        mock_enable_reflection.assert_called_once()
    else:
        mock_enable_reflection.assert_not_called()
    mock_setup_signal_handlers.assert_called_once()
    mock_cloud_connector_ready.assert_called_once()
    mock_litellm_module_level_aclient.close.assert_awaited_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.setup_signal_handlers")
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
async def test_grpc_server_litellm_client_close_failure_does_not_propagate(
    mock_cloud_connector_ready,
    mock_setup_signal_handlers,
    mock_litellm_module_level_aclient,
):
    """Test that a failure closing the litellm client is swallowed during shutdown."""
    mock_litellm_module_level_aclient.close.side_effect = RuntimeError("boom")

    mock_server = AsyncMock()
    mock_server.add_insecure_port.return_value = None
    mock_server.start.return_value = None
    mock_server.wait_for_termination.return_value = None

    with (
        patch(
            "duo_workflow_service.server.grpc.aio.server",
            return_value=mock_server,
        ),
        patch("duo_workflow_service.server.MonitoringInterceptor"),
    ):
        mock_config = create_mock_default_config()
        await serve(mock_config, 50052)

    mock_litellm_module_level_aclient.close.assert_awaited_once()


@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_litellm_module_level_aclient")
async def test_grpc_server_sets_health_status_serving(mock_cloud_connector_ready):
    """Test that serve() sets both health statuses to SERVING on startup."""
    mock_server = AsyncMock()
    mock_server.add_insecure_port.return_value = None
    mock_server.start.return_value = None
    mock_server.wait_for_termination.return_value = None

    captured = {}

    original_cls = health.aio.HealthServicer

    def capture_health_servicer(*args, **kwargs):
        instance = original_cls(*args, **kwargs)
        captured["instance"] = instance
        return instance

    with (
        patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"}),
        patch(
            "duo_workflow_service.server.grpc.aio.server",
            return_value=mock_server,
        ),
        patch(
            "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
        ),
        patch("duo_workflow_service.server.MonitoringInterceptor"),
        patch(
            "duo_workflow_service.server.health.aio.HealthServicer",
            side_effect=capture_health_servicer,
        ),
    ):
        mock_config = create_mock_default_config()
        await serve(mock_config, 50052)

    health_servicer = captured["instance"]
    assert health_servicer._server_status[""] == health_pb2.HealthCheckResponse.SERVING
    assert (
        health_servicer._server_status["DuoWorkflow"]
        == health_pb2.HealthCheckResponse.SERVING
    )
    mock_cloud_connector_ready.assert_called_once()


@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_litellm_module_level_aclient")
async def test_grpc_server_does_not_start_with_an_invalid_model_catalog(
    _mock_cloud_connector_ready,
):
    mock_server = AsyncMock()

    with (
        patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"}),
        patch(
            "duo_workflow_service.server.grpc.aio.server",
            return_value=mock_server,
        ),
        patch(
            "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
        ),
        patch("duo_workflow_service.server.MonitoringInterceptor"),
        patch(
            "duo_workflow_service.server.load_model_catalog",
            side_effect=ValueError("invalid catalog"),
        ) as load_model_catalog,
    ):
        with pytest.raises(ValueError, match="invalid catalog"):
            await serve(create_mock_default_config(), 50052)

    load_model_catalog.assert_called_once_with()
    mock_server.start.assert_not_called()


@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_litellm_module_level_aclient")
async def test_grpc_server_suppresses_the_disallowed_feature_flags(
    _mock_cloud_connector_ready,
):
    mock_config = create_mock_default_config()
    mock_config.feature_flags.disallowed_flags = {"self-managed": {"ai_model_catalog"}}

    with (
        patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"}),
        patch("duo_workflow_service.server.grpc.aio.server", return_value=AsyncMock()),
        patch(
            "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
        ),
        patch("duo_workflow_service.server.MonitoringInterceptor"),
        patch("duo_workflow_service.server.FeatureFlagInterceptor") as interceptor,
    ):
        await serve(mock_config, 50052)

    interceptor.assert_called_once_with(
        disallowed_flags={"self-managed": {"ai_model_catalog"}}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signal_type,grace_period_env,expected_grace_period",
    [
        (signal.SIGTERM, "15", 15),
        (signal.SIGTERM, None, None),
        (signal.SIGINT, "20", 20),
        (signal.SIGINT, None, None),
    ],
)
async def test_signal_handler_calls_server_stop(
    signal_type, grace_period_env, expected_grace_period
):
    """Test that signal handlers call server.stop() with the correct grace period."""
    mock_server = AsyncMock()
    mock_server.stop = AsyncMock()
    loop = asyncio.get_running_loop()

    env_dict = {}
    if grace_period_env is not None:
        env_dict["DUO_WORKFLOW_SHUTDOWN_GRACE_PERIOD_S"] = grace_period_env

    mock_health_servicer = AsyncMock()

    with (
        patch.dict(os.environ, env_dict, clear=True),
        patch("duo_workflow_service.server.log") as mock_log,
    ):
        setup_signal_handlers(mock_server, loop, mock_health_servicer)

        os.kill(os.getpid(), signal_type)

        # Give the event loop time to process the signal
        await asyncio.sleep(0.1)

        mock_server.stop.assert_called()
        call_args = mock_server.stop.call_args
        assert call_args[1]["grace"] == expected_grace_period

        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any("graceful shutdown" in log_call.lower() for log_call in log_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("signal_type", [signal.SIGTERM, signal.SIGINT])
async def test_signal_handler_sets_not_serving_on_shutdown(signal_type):
    mock_server = AsyncMock()
    health_servicer = health.aio.HealthServicer()
    loop = asyncio.get_running_loop()

    with patch.dict(os.environ, {}, clear=True):
        setup_signal_handlers(mock_server, loop, health_servicer)
        os.kill(os.getpid(), signal_type)
        await asyncio.sleep(0.1)

    assert (
        health_servicer._server_status[""] == health_pb2.HealthCheckResponse.NOT_SERVING
    )
    assert (
        health_servicer._server_status["DuoWorkflow"]
        == health_pb2.HealthCheckResponse.NOT_SERVING
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grace_period_env,drain_timeout_env,kill_deadline_env,expect_warning",
    [
        ("5", "3", None, False),
        ("5", "5", None, True),
        (None, "12", None, True),
        ("5", "5", "30", False),
    ],
)
async def test_signal_handler_warns_when_shutdown_budget_reaches_kill_deadline(
    grace_period_env, drain_timeout_env, kill_deadline_env, expect_warning
):
    env = {"DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S": drain_timeout_env}
    if grace_period_env is not None:
        env["DUO_WORKFLOW_SHUTDOWN_GRACE_PERIOD_S"] = grace_period_env
    if kill_deadline_env is not None:
        env["DUO_WORKFLOW_SHUTDOWN_KILL_DEADLINE_S"] = kill_deadline_env

    with (
        patch.dict(os.environ, env, clear=True),
        patch("duo_workflow_service.server.log") as mock_log,
    ):
        setup_signal_handlers(AsyncMock(), asyncio.get_running_loop(), AsyncMock())

    budget_warnings = [
        call
        for call in mock_log.warning.call_args_list
        if "SIGKILL deadline" in call.args[0]
    ]
    assert len(budget_warnings) == (1 if expect_warning else 0)
    if expect_warning:
        assert budget_warnings[0].kwargs["drain_timeout_s"] == float(drain_timeout_env)


@pytest.mark.asyncio
async def test_signal_handler_falls_back_to_default_drain_timeout_when_env_is_invalid():
    drain_calls = []

    async def fake_drain(timeout):
        drain_calls.append(timeout)

    with (
        patch.dict(
            os.environ, {"DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S": "soon"}, clear=True
        ),
        patch("duo_workflow_service.server.log") as mock_log,
        patch(
            "duo_workflow_service.server.drain_workflow_tasks", side_effect=fake_drain
        ),
    ):
        setup_signal_handlers(AsyncMock(), asyncio.get_running_loop(), AsyncMock())
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.1)

    assert drain_calls == [DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_S]
    invalid_warnings = [
        call
        for call in mock_log.warning.call_args_list
        if "Invalid DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S" in call.args[0]
    ]
    assert len(invalid_warnings) == 1
    assert invalid_warnings[0].kwargs["value"] == "soon"


@pytest.mark.asyncio
async def test_signal_handler_falls_back_to_default_kill_deadline_when_env_is_invalid():
    env = {
        "DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S": "5",
        "DUO_WORKFLOW_SHUTDOWN_GRACE_PERIOD_S": "5",
        "DUO_WORKFLOW_SHUTDOWN_KILL_DEADLINE_S": "later",
    }

    with (
        patch.dict(os.environ, env, clear=True),
        patch("duo_workflow_service.server.log") as mock_log,
    ):
        setup_signal_handlers(AsyncMock(), asyncio.get_running_loop(), AsyncMock())

    warnings = [call.args[0] for call in mock_log.warning.call_args_list]
    assert "Invalid DUO_WORKFLOW_SHUTDOWN_KILL_DEADLINE_S, using default" in warnings
    budget_warning = next(
        call
        for call in mock_log.warning.call_args_list
        if "SIGKILL deadline" in call.args[0]
    )
    assert budget_warning.kwargs["kill_deadline_s"] == DEFAULT_SHUTDOWN_KILL_DEADLINE_S


@pytest.mark.asyncio
async def test_signal_handler_drains_workflows_before_server_stop():
    calls = []
    mock_server = AsyncMock()
    mock_server.stop = AsyncMock(side_effect=lambda **_: calls.append("stop"))

    async def fake_drain(timeout):
        calls.append(("drain", timeout))

    loop = asyncio.get_running_loop()

    with (
        patch.dict(
            os.environ, {"DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S": "2.5"}, clear=True
        ),
        patch(
            "duo_workflow_service.server.drain_workflow_tasks", side_effect=fake_drain
        ),
    ):
        setup_signal_handlers(mock_server, loop, AsyncMock())
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.1)

    assert calls == [("drain", 2.5), "stop"]


@pytest.mark.asyncio
async def test_drain_workflow_tasks_cancels_workflow_tasks_with_infra_stop():
    cancel_messages = []

    async def workflow_run():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as e:
            cancel_messages.append(str(e))

    monitoring_context = MonitoringContext(workflow_id="wf-1")
    token = current_monitoring_context.set(monitoring_context)
    try:
        workflow_task = asyncio.create_task(
            workflow_run(), name=f"{WORKFLOW_TASK_NAME_PREFIX}wf-1"
        )
    finally:
        current_monitoring_context.reset(token)
    unrelated_task = asyncio.create_task(asyncio.Event().wait(), name="unrelated")
    await asyncio.sleep(0)

    with patch("duo_workflow_service.server.log") as mock_log:
        await drain_workflow_tasks(timeout=1.0)

    assert workflow_task.done()
    assert cancel_messages == [AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST]
    assert monitoring_context.workflow_stop_reason == DWS_SERVER_SHUTDOWN_STOP_REASON
    assert not unrelated_task.done()
    mock_log.warning.assert_not_called()

    unrelated_task.cancel()


@pytest.mark.asyncio
async def test_drain_workflow_tasks_logs_tasks_still_running_after_timeout():
    release = asyncio.Event()

    async def stubborn_run():
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    task = asyncio.create_task(
        stubborn_run(), name=f"{WORKFLOW_TASK_NAME_PREFIX}wf-stuck"
    )
    await asyncio.sleep(0)

    with patch("duo_workflow_service.server.log") as mock_log:
        await drain_workflow_tasks(timeout=0.05)

    mock_log.warning.assert_called_once()
    assert mock_log.warning.call_args.kwargs["workflow_tasks"] == [
        f"{WORKFLOW_TASK_NAME_PREFIX}wf-stuck"
    ]

    release.set()
    await task


@pytest.fixture(name="stream_limit_env")
def stream_limit_env_fixture():
    with ExitStack() as stack:

        def set_stream_limit(value: str) -> None:
            stack.enter_context(
                patch.dict(os.environ, {"DUO_WORKFLOW_STREAM_LIMIT_S": value})
            )
            _configured_stream_limit_s.cache_clear()

        yield set_stream_limit
    _configured_stream_limit_s.cache_clear()


_BL_SECURITY_REGISTRY_REQUEST = RegistryFlowRequest(
    config_id="bl_security", schema_version="experimental", version="1.0.0"
)


@pytest.mark.parametrize(
    ("flow_request", "expected"),
    [
        (_BL_SECURITY_REGISTRY_REQUEST, 3420.0),
        (
            RegistryFlowRequest(
                config_id="developer", schema_version="v1", version="1.0.0"
            ),
            0.0,
        ),
        (
            InlineFlowRequest(
                config_struct=struct_pb2.Struct(),
                schema_version="v1",
                workflow_definition="bl_security",
            ),
            0.0,
        ),
        (FetchedFlowRequest(workflow_definition="bl_security"), 0.0),
        (LegacyWorkflowRequest(workflow_definition="software_development"), 0.0),
    ],
    ids=["registry_bl_security", "registry_other", "inline", "catalog", "legacy"],
)
def test_stream_limit_seconds_for_applies_only_to_resumable_registry_flows(
    stream_limit_env, flow_request, expected
):
    stream_limit_env("3420")

    assert _stream_limit_seconds_for(flow_request) == expected


@pytest.mark.parametrize("stream_limit", ["", "0"])
def test_stream_limit_seconds_for_is_off_when_unset(stream_limit_env, stream_limit):
    stream_limit_env(stream_limit)

    with patch("duo_workflow_service.server.log") as mock_log:
        assert _stream_limit_seconds_for(_BL_SECURITY_REGISTRY_REQUEST) == 0.0

    mock_log.warning.assert_not_called()


@pytest.mark.parametrize(
    "stream_limit", ["59.9", "3600", "-5", "nan", "inf", "not-a-number"]
)
def test_stream_limit_seconds_for_rejects_values_out_of_range(
    stream_limit_env, stream_limit
):
    stream_limit_env(stream_limit)

    with patch("duo_workflow_service.server.log") as mock_log:
        assert _stream_limit_seconds_for(_BL_SECURITY_REGISTRY_REQUEST) == 0.0
        assert _stream_limit_seconds_for(_BL_SECURITY_REGISTRY_REQUEST) == 0.0

    mock_log.warning.assert_called_once()


@pytest.mark.parametrize("stream_limit", ["60", "3599"])
def test_stream_limit_seconds_for_accepts_range_bounds(stream_limit_env, stream_limit):
    stream_limit_env(stream_limit)

    assert _stream_limit_seconds_for(_BL_SECURITY_REGISTRY_REQUEST) == float(
        stream_limit
    )


async def _run_with_stream_limit(
    mock_abstract_workflow_class,
    mock_resolve_flow,
    start_workflow_client_event,
    mock_context,
    servicer,
    stream_limit: float,
    run_forever: bool,
    later_client_events: Optional[list] = None,
    keep_client_stream_open: bool = True,
    outbox_drain_s: float = 0.0,
    run_s: float = 0.01,
    teardown_s: float = 0.0,
) -> MonitoringContext:
    """Run ExecuteWorkflow with a stream limit and return the call's MonitoringContext.

    A cancelled run takes 0.1s to finish, so a 0.05s timer fires while an earlier stop is still under way.
    """
    run_finished = asyncio.Event()
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.last_error = None
    mock_workflow.last_gitlab_status = "running"
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=not run_forever)
    # A bare MagicMock attribute is truthy and would silently disable the cut.
    mock_workflow.graph_ended = False

    async def run(_goal):
        try:
            if teardown_s:
                mock_workflow.graph_ended = True
                await asyncio.sleep(teardown_s)
            if run_forever:
                await asyncio.Event().wait()
            # A short run gives a wrongly scheduled zero-delay timer the chance to fire.
            if run_s:
                await asyncio.sleep(run_s)
        except asyncio.CancelledError as e:
            mock_workflow.last_error = e
            await asyncio.sleep(0.1)
        finally:
            run_finished.set()

    async def get_from_outbox():
        await run_finished.wait()
        await asyncio.sleep(outbox_drain_s)
        return OutboxSignal.NO_MORE_OUTBOUND_REQUESTS

    mock_workflow.run = run
    mock_workflow.get_from_outbox = get_from_outbox
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    async def client_stream():
        yield start_workflow_client_event
        for event in later_client_events or []:
            yield event
        if keep_client_stream_open:
            await asyncio.Event().wait()

    monitoring_context = MonitoringContext()
    token = current_monitoring_context.set(monitoring_context)
    try:
        with patch(
            "duo_workflow_service.server._stream_limit_seconds_for",
            return_value=stream_limit,
        ):
            result = servicer.ExecuteWorkflow(
                client_stream(),
                mock_context,
                internal_event_client=create_mock_internal_event_client(),
            )
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(result), timeout=5)
    finally:
        current_monitoring_context.reset(token)
    return monitoring_context


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_stream_limit_ends_stream_as_resumable(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    monitoring_context = await _run_with_stream_limit(
        mock_abstract_workflow_class,
        mock_resolve_flow,
        start_workflow_client_event,
        mock_context,
        servicer,
        stream_limit=0.05,
        run_forever=True,
    )

    last_error = mock_abstract_workflow_class.return_value.last_error
    assert str(last_error) == AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST
    assert monitoring_context.workflow_stop_reason == DWS_STREAM_LIMIT_STOP_REASON
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.UNAVAILABLE)


@pytest.mark.asyncio
@patch("duo_workflow_service.server._cancel_as_infra_stop")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_without_stream_limit_schedules_no_stop(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_cancel_as_infra_stop,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    await _run_with_stream_limit(
        mock_abstract_workflow_class,
        mock_resolve_flow,
        start_workflow_client_event,
        mock_context,
        servicer,
        stream_limit=0.0,
        run_forever=False,
    )

    mock_cancel_as_infra_stop.assert_not_called()
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server._cancel_as_infra_stop")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_ending_before_stream_limit_cancels_the_timer(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_cancel_as_infra_stop,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    loop = asyncio.get_running_loop()
    real_call_later = loop.call_later
    stream_limit_timers = []

    def record_call_later(delay, callback, *args, **kwargs):
        handle = real_call_later(delay, callback, *args, **kwargs)
        if getattr(callback, "__name__", "") == "end_stream_at_limit":
            stream_limit_timers.append(handle)
        return handle

    # The limit is far beyond the run, so the timer can only stop firing by being cancelled.
    with patch.object(loop, "call_later", record_call_later):
        await _run_with_stream_limit(
            mock_abstract_workflow_class,
            mock_resolve_flow,
            start_workflow_client_event,
            mock_context,
            servicer,
            stream_limit=60.0,
            run_forever=False,
        )

    assert len(stream_limit_timers) == 1
    assert stream_limit_timers[0].cancelled()
    mock_cancel_as_infra_stop.assert_not_called()
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server._cancel_as_infra_stop")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_stream_limit_ignores_a_finished_run(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_cancel_as_infra_stop,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    # The run finishes in its first step, before any timer can fire, but the stream stays open
    # past the limit while the outbox drains.
    with patch("duo_workflow_service.server.log") as mock_log:
        await _run_with_stream_limit(
            mock_abstract_workflow_class,
            mock_resolve_flow,
            start_workflow_client_event,
            mock_context,
            servicer,
            stream_limit=0.05,
            run_forever=False,
            outbox_drain_s=0.1,
            run_s=0,
        )

    mock_cancel_as_infra_stop.assert_not_called()
    assert (
        call("Workflow stream reached its time limit", stream_limit_s=0.05)
        not in mock_log.info.call_args_list
    )
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@patch("duo_workflow_service.server._cancel_as_infra_stop")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_stream_limit_ignores_a_run_in_teardown(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_cancel_as_infra_stop,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    # The graph is done but the run task stays alive (final PATCH) past the limit.
    with patch("duo_workflow_service.server.log") as mock_log:
        await _run_with_stream_limit(
            mock_abstract_workflow_class,
            mock_resolve_flow,
            start_workflow_client_event,
            mock_context,
            servicer,
            stream_limit=0.05,
            run_forever=False,
            run_s=0,
            teardown_s=0.2,
        )

    mock_cancel_as_infra_stop.assert_not_called()
    assert (
        call("Workflow stream reached its time limit", stream_limit_s=0.05)
        not in mock_log.info.call_args_list
    )
    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
async def test_cancel_as_infra_stop_leaves_a_finished_task_alone():
    monitoring_context = MonitoringContext(workflow_id="wf-1")
    token = current_monitoring_context.set(monitoring_context)
    try:
        task = asyncio.create_task(asyncio.sleep(0))
    finally:
        current_monitoring_context.reset(token)
    await task

    _cancel_as_infra_stop(task, "DWS_STREAM_LIMIT")

    assert monitoring_context.workflow_stop_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("later_client_events", "keep_client_stream_open", "expected_stop_reason"),
    [
        (
            [
                contract_pb2.ClientEvent(
                    stopWorkflow=contract_pb2.StopWorkflowRequest(
                        reason="stop_button_click"
                    )
                )
            ],
            True,
            "stop_button_click",
        ),
        # The client closing its stream cancels the run without a stop reason.
        ([], False, None),
    ],
    ids=["user_stop", "client_stream_closed"],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_stream_limit_keeps_a_stop_already_under_way(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    later_client_events,
    keep_client_stream_open,
    expected_stop_reason,
    start_workflow_client_event,
    mock_context,
    servicer,
):
    monitoring_context = await _run_with_stream_limit(
        mock_abstract_workflow_class,
        mock_resolve_flow,
        start_workflow_client_event,
        mock_context,
        servicer,
        stream_limit=0.05,
        run_forever=True,
        later_client_events=later_client_events,
        keep_client_stream_open=keep_client_stream_open,
    )

    assert monitoring_context.workflow_stop_reason == expected_stop_reason
    last_error = mock_abstract_workflow_class.return_value.last_error
    assert str(last_error) != AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST
    assert call(grpc.StatusCode.UNAVAILABLE) not in mock_context.set_code.call_args_list


@pytest.mark.asyncio
async def test_drain_workflow_tasks_without_workflows_is_noop():
    with patch("duo_workflow_service.server.log") as mock_log:
        await drain_workflow_tasks(timeout=1.0)

    mock_log.info.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_names_task_after_workflow_id(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=True)
    mock_workflow.last_error = None
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    with patch(
        "duo_workflow_service.server.asyncio.create_task", wraps=asyncio.create_task
    ) as mock_create_task:
        result = servicer.ExecuteWorkflow(
            start_request_iterator,
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )
        with pytest.raises(StopAsyncIteration):
            await anext(result)

    task_names = [call.kwargs.get("name") for call in mock_create_task.call_args_list]
    assert f"{WORKFLOW_TASK_NAME_PREFIX}123" in task_names


class TestServeTLS:
    """Tests for TLS/gRPCS support in duo_workflow_service.server.serve()."""

    @staticmethod
    def _make_tls_config(tls_enabled: bool, cert_file=None, key_file=None):
        """Return a minimal mock Config with TLS settings for duo_workflow."""

        mock_config = MagicMock(spec=Config)
        mock_config.custom_models = ConfigCustomModels()
        mock_config.feature_flags = ConfigFeatureFlags()
        mock_config.duo_workflow = MagicMock()
        mock_config.duo_workflow.tls = ConfigTLS(
            enabled=tls_enabled, cert_file=cert_file, key_file=key_file
        )
        return mock_config

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
    @patch("duo_workflow_service.server.setup_signal_handlers")
    @patch(
        "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
        return_value=True,
    )
    @pytest.mark.usefixtures("mock_litellm_module_level_aclient")
    async def test_serve_insecure_when_tls_disabled(
        self, mock_cloud_connector_ready, _
    ):
        mock_server = AsyncMock()
        mock_server.add_secure_port.return_value = None
        mock_server.start.return_value = None
        mock_server.wait_for_termination.return_value = None

        mock_config = self._make_tls_config(tls_enabled=False)

        with (
            patch(
                "duo_workflow_service.server.grpc.aio.server",
                return_value=mock_server,
            ),
            patch(
                "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
            ),
            patch("duo_workflow_service.server.MonitoringInterceptor"),
        ):
            await serve(mock_config, 50052)

        mock_server.add_insecure_port.assert_called_once_with("[::]:50052")
        mock_server.add_secure_port.assert_not_called()
        mock_cloud_connector_ready.assert_called_once()

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
    @patch("duo_workflow_service.server.setup_signal_handlers")
    @patch(
        "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
        return_value=True,
    )
    @pytest.mark.usefixtures("mock_litellm_module_level_aclient")
    async def test_serve_secure_when_tls_enabled(
        self, mock_cloud_connector_ready, mock_setup_signal_handlers, tmp_path
    ):
        cert_file = tmp_path / "server.crt"
        key_file = tmp_path / "server.key"
        cert_file.write_bytes(b"CERT_DATA")
        key_file.write_bytes(b"KEY_DATA")

        mock_server = AsyncMock()
        mock_server.add_insecure_port.return_value = None
        mock_server.add_secure_port.return_value = None
        mock_server.start.return_value = None
        mock_server.wait_for_termination.return_value = None

        mock_config = self._make_tls_config(
            tls_enabled=True,
            cert_file=str(cert_file),
            key_file=str(key_file),
        )
        mock_credentials = MagicMock()

        with (
            patch(
                "duo_workflow_service.server.grpc.aio.server",
                return_value=mock_server,
            ),
            patch(
                "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
            ),
            patch(
                "duo_workflow_service.server.grpc.ssl_server_credentials",
                return_value=mock_credentials,
            ),
            patch("duo_workflow_service.server.MonitoringInterceptor"),
        ):
            await serve(mock_config, 50052)

        mock_server.add_secure_port.assert_called_once_with(
            "[::]:50052", mock_credentials
        )
        mock_server.add_insecure_port.assert_not_called()
        mock_setup_signal_handlers.assert_called_once()
        mock_cloud_connector_ready.assert_called_once()

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
    @patch("duo_workflow_service.server.setup_signal_handlers")
    @patch(
        "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
        return_value=True,
    )
    @pytest.mark.usefixtures("mock_litellm_module_level_aclient")
    async def test_serve_tls_enabled_reads_cert_and_key_files(
        self, mock_cloud_connector_ready, mock_setup_signal_handlers, tmp_path
    ):
        cert_file = tmp_path / "server.crt"
        key_file = tmp_path / "server.key"
        cert_file.write_bytes(b"MY_CERT")
        key_file.write_bytes(b"MY_KEY")

        mock_server = AsyncMock()
        mock_server.add_insecure_port.return_value = None
        mock_server.add_secure_port.return_value = None
        mock_server.start.return_value = None
        mock_server.wait_for_termination.return_value = None

        mock_config = self._make_tls_config(
            tls_enabled=True,
            cert_file=str(cert_file),
            key_file=str(key_file),
        )
        captured_credentials_args = {}

        def capture_credentials(pairs):
            captured_credentials_args["pairs"] = pairs
            return MagicMock()

        with (
            patch(
                "duo_workflow_service.server.grpc.aio.server",
                return_value=mock_server,
            ),
            patch(
                "duo_workflow_service.server.contract_pb2_grpc.add_DuoWorkflowServicer_to_server"
            ),
            patch(
                "duo_workflow_service.server.grpc.ssl_server_credentials",
                side_effect=capture_credentials,
            ),
            patch("duo_workflow_service.server.MonitoringInterceptor"),
        ):
            await serve(mock_config, 50052)

        mock_setup_signal_handlers.assert_called_once()
        mock_cloud_connector_ready.assert_called_once()
        private_key, certificate_chain = captured_credentials_args["pairs"][0]
        assert private_key == b"MY_KEY"
        assert certificate_chain == b"MY_CERT"


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_missing_workflow_metadata(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    auth_user,
    start_request_iterator,
    mock_context,
    servicer,
):
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_error = ValueError("validation error")
    mock_workflow.successful_execution = MagicMock(return_value=False)
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_abstract_workflow_class.assert_called_once_with(
        workflow_id="123",
        workflow_metadata={},
        workflow_type=GLReportingEventContext.from_workflow_definition(
            "software_development"
        ),  # backward compatibility when workflow_definition is empty
        user=auth_user,
        additional_context=None,
        mcp_tools=[],
        approval=contract_pb2.Approval(),
        language_server_version=None,
        preapproved_tools=[],
        streaming=False,
        resume_checkpoint_ts=None,
    )

    mock_context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
    mock_context.set_details.assert_called_once_with(
        "workflow execution failure: ValueError: validation error"
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_context_window_exceeded_error_is_collapsed(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    # The extracted message is collapsed to a stable "Context window exceeded"
    # detail instead of the provider-specific payload.
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_error = LiteLLMContextWindowExceededError(
        message=(
            "litellm.ContextWindowExceededError: litellm.BadRequestError: "
            'BedrockException: Context Window Error - {"message":"The model '
            'returned the following errors: Input is too long for requested model."}'
        ),
        model="claude-sonnet-4-6",
        llm_provider="bedrock",
    )
    mock_workflow.successful_execution = MagicMock(return_value=False)
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
    mock_context.set_details.assert_called_once_with(
        "workflow execution failure: ContextWindowExceededError: "
        "Context window exceeded"
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_checkpoint_save_error_details_are_collapsed(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    start_request_iterator,
    mock_context,
    servicer,
):
    # The Rails error body embedded in a CheckpointSaveError varies per request, so
    # the gRPC details must collapse to the exception type plus a stable message.
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_error = CheckpointSaveError(
        "Failed to save checkpoint: {'message': '400 Bad request - "
        "PG::UntranslatableCharacter: ERROR: unsupported Unicode escape sequence'}"
    )
    mock_workflow.successful_execution = MagicMock(return_value=False)
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
    mock_context.set_details.assert_called_once_with(
        "workflow execution failure: CheckpointSaveError: Failed to save checkpoint"
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_valid_workflow_metadata(
    mock_resolve_flow, mock_abstract_workflow_class, auth_user, mock_context, servicer
):
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_error = None
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mcp_tools = [
        contract_pb2.McpTool(name="get_issue", description="Tool to get issue")
    ]
    approval = contract_pb2.Approval(approval=contract_pb2.Approval.Approved())
    preapproved_tools = ["get_issue"]

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="#123",
                workflowMetadata=json.dumps({"key": "value"}),
                mcpTools=mcp_tools,
                approval=approval,
                preapproved_tools=preapproved_tools,
                additional_context=[
                    contract_pb2.AdditionalContext(
                        category="merge_request",
                        id="1",
                        content="merge request data",
                        metadata="{}",
                    ),
                ],
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    assert isinstance(result, AsyncIterable)
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_abstract_workflow_class.assert_called_once_with(
        workflow_id="#123",
        workflow_metadata={"key": "value"},
        workflow_type=GLReportingEventContext.from_workflow_definition(
            "software_development"
        ),  # backward compatibility when workflow_definition is empty,
        user=auth_user,
        additional_context=[
            AdditionalContext(
                category="merge_request",
                id="1",
                content="merge request data",
                metadata={},
            ),
        ],
        mcp_tools=mcp_tools,
        approval=approval,
        language_server_version=None,
        preapproved_tools=preapproved_tools,
        streaming=False,
        resume_checkpoint_ts=None,
    )

    mock_context.set_code.assert_called_once_with(grpc.StatusCode.OK)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_request_kwargs,expected_resume_checkpoint_ts",
    [
        ({"resume_checkpoint_ts": "1f0a-checkpoint-id"}, "1f0a-checkpoint-id"),
        ({"resume_checkpoint_ts": ""}, None),
        ({}, None),
    ],
    ids=["forwards_requested_checkpoint", "none_when_empty", "none_when_unset"],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_forwards_resume_checkpoint_ts(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    start_request_kwargs,
    expected_resume_checkpoint_ts,
):
    """The requested checkpoint reaches the workflow.

    Proto3 reports an unset optional string as "", so an absent field must arrive as None rather than an empty string
    that would be treated as a checkpoint.
    """
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_error = None
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123", **start_request_kwargs
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    _args, kwargs = mock_abstract_workflow_class.call_args
    assert kwargs["resume_checkpoint_ts"] == expected_resume_checkpoint_ts


def _catalog_start_request(
    *agents: contract_pb2.WorkspaceAgent,
) -> contract_pb2.StartWorkflowRequest:
    """A registry start request carrying a catalog_items envelope."""
    return contract_pb2.StartWorkflowRequest(
        workflowID="123",
        flowConfigId="developer",
        flowConfigSchemaVersion="v1",
        flowVersion="2.0.0",
        catalog_items=contract_pb2.CatalogItems(
            catalog_items_v1=contract_pb2.CatalogItemsV1(workspace_agents=list(agents))
        ),
    )


async def _execute_workflow(
    servicer: DuoWorkflowService,
    mock_context: grpc.ServicerContext,
    start_request: contract_pb2.StartWorkflowRequest,
) -> None:
    """Drive ExecuteWorkflow to completion with a single start request."""

    async def request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises((StopAsyncIteration, grpc.RpcError)):
        await anext(result)


@pytest.fixture(name="mock_flow_factory")
def mock_flow_factory_fixture():
    """A resolved flow whose factory records its call and whose workflow finishes at once."""
    with (
        patch("duo_workflow_service.server.AbstractWorkflow") as workflow_class,
        patch("duo_workflow_service.server.resolve_flow") as resolve_flow,
    ):
        workflow = workflow_class.return_value
        workflow.is_done = True
        workflow.last_error = None
        workflow.run = AsyncMock()
        workflow.cleanup = AsyncMock()
        workflow.get_from_outbox = AsyncMock(
            return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
        )
        resolve_flow.return_value = ResolvedFlow(factory=workflow_class)

        yield workflow_class


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_request,expected_agent_names",
    [
        (
            _catalog_start_request(
                contract_pb2.WorkspaceAgent(
                    name="tester", description="Runs tests.", prompt="Be terse."
                )
            ),
            ["workspace/agents/tester"],
        ),
        (_catalog_start_request(), []),
        (contract_pb2.StartWorkflowRequest(workflowID="123"), None),
    ],
    ids=["items_reach_the_flow", "empty_envelope_still_passed", "no_envelope_omitted"],
)
async def test_execute_workflow_forwards_catalog_items(
    mock_flow_factory,
    mock_context,
    servicer,
    start_request,
    expected_agent_names,
):
    """Whether the argument is passed follows the request shape, not the payload.

    ``None`` means the argument must be absent: the workflow classes behind unsupported request shapes do not accept
    it. An empty envelope is still passed, so that a future item kind leaving ``workspace_agents`` empty is not
    dropped.
    """
    await _execute_workflow(servicer, mock_context, start_request)

    kwargs = mock_flow_factory.call_args.kwargs
    if expected_agent_names is None:
        assert "catalog_items" not in kwargs
    else:
        assert [
            agent.name for agent in kwargs["catalog_items"].workspace_agents
        ] == expected_agent_names


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_invalid_catalog_items(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """A bad payload aborts before resolution, so no workflow is ever created."""
    await _execute_workflow(
        servicer,
        mock_context,
        _catalog_start_request(contract_pb2.WorkspaceAgent(name="tester")),
    )

    mock_resolve_flow.assert_not_called()
    mock_context.abort.assert_called_once()
    assert mock_context.abort.call_args[0][0] == grpc.StatusCode.INVALID_ARGUMENT
    assert mock_context.abort.call_args[0][1] == (
        "Workspace agent 'tester': the description is missing."
    )


@pytest.mark.parametrize(
    "has_flow_config",
    [True, False],
    ids=["with_flow_config", "without_flow_config"],
)
def test_clean_start_request(has_flow_config):
    # Create a test request with workflow metadata and additional_context
    start_request = contract_pb2.StartWorkflowRequest(
        workflowID="test-id",
        goal="test-goal",
        workflowMetadata=json.dumps({"key": "value"}),
        additional_context=[
            contract_pb2.AdditionalContext(
                category="file",
                id="1",
                content="/home/johndoe/projects/app.py",
                metadata="{}",
            ),
        ],
    )
    if has_flow_config:
        start_request.flowConfig.CopyFrom(struct_pb2.Struct())
    start_request.approval.CopyFrom(
        contract_pb2.Approval(
            approval=contract_pb2.Approval.Approved(
                tool_name="create_file_with_contents",
                tool_args_json='{"contents": "sensitive user content"}',
                policy_ref=contract_pb2.Approval.PolicyRef(
                    origin="gitlab_default",
                    file=".gitlab/duo/pretooluse.rego",
                ),
            )
        )
    )
    client_event = contract_pb2.ClientEvent(startRequest=start_request)

    # Call the clean_start_request function
    cleaned_request, extra = clean_start_request(client_event)

    # Verify that the cleaned request is a new object (not the same instance)
    assert cleaned_request is not client_event

    # Verify that the original request still has its metadata and additional_context
    assert client_event.startRequest.workflowMetadata == json.dumps({"key": "value"})
    assert len(client_event.startRequest.additional_context) == 1

    # Verify that the cleaned request has no metadata but retains other fields
    assert cleaned_request.startRequest.workflowMetadata == ""
    assert cleaned_request.startRequest.workflowID == "test-id"
    assert cleaned_request.startRequest.goal == ""
    assert len(cleaned_request.startRequest.additional_context) == 0
    assert not cleaned_request.startRequest.HasField("flowConfig")
    assert not cleaned_request.startRequest.HasField("approval")
    assert client_event.startRequest.HasField("approval")
    # policy_ref rides inside approval: clearing approval drops it from the
    # log copy while the original keeps it for the workflow.
    assert client_event.startRequest.approval.approval.HasField("policy_ref")
    assert client_event.startRequest.approval.approval.policy_ref.origin == (
        "gitlab_default"
    )

    # Verify hasFlowConfig reflects the original state
    assert extra["hasFlowConfig"] is has_flow_config


@pytest.mark.asyncio
async def test_next_client_event():
    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            heartbeat=contract_pb2.HeartbeatRequest(timestamp=123)
        )
        yield contract_pb2.ClientEvent(
            heartbeat=contract_pb2.HeartbeatRequest(timestamp=456)
        )
        yield contract_pb2.ClientEvent(
            actionResponse=contract_pb2.ActionResponse(
                plainTextResponse=contract_pb2.PlainTextResponse(
                    response="the response"
                )
            )
        )

    iterator = mock_request_iterator()

    with patch("duo_workflow_service.server.log") as mock_log:
        result = await next_client_event(iterator)
        assert result.HasField("heartbeat")
        result = await next_client_event(iterator)
        assert result.HasField("heartbeat")
        result = await next_client_event(iterator)
        assert result.actionResponse.plainTextResponse.response == "the response"
        assert not result.HasField("heartbeat")
        mock_log.info.assert_called()


@pytest.mark.asyncio
async def test_next_client_event_client_streaming_closed():
    mock_iterator = AsyncMock()
    mock_iterator.__next__.side_effect = StopAsyncIteration
    result = await next_client_event(mock_iterator)
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_ids,expected_action_ids",
    [
        (
            ["request-1", "request-2", "request-3"],
            ["request-1", "request-2", "request-3"],
        ),
        (["single-request"], ["single-request"]),
        ([], []),
        (
            ["req-a", "req-b", "req-c", "req-d", "req-e"],
            ["req-a", "req-b", "req-c", "req-d", "req-e"],
        ),
    ],
)
async def test_self_hosted_execute_workflow(
    billing_event_service,
    request_ids,
    expected_action_ids,
    auth_user,
    mock_context,
    servicer,
):
    """Test that TrackSelfHostedExecuteWorkflow echoes back client events with matching requestID."""
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id in request_ids:
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1773",
                featureQualifiedName="test_feature",
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    assert isinstance(result, AsyncIterable)

    received_action_ids = []
    async for action in result:
        assert isinstance(action, contract_pb2.TrackSelfHostedAction)
        received_action_ids.append(action.requestID)

    assert received_action_ids == expected_action_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["duo_chat"]])
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_track_self_hosted_execute_workflow_unauthorized(
    billing_event_service, auth_user, mock_context, servicer
):
    auth_user.can = MagicMock(return_value=False)

    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        yield contract_pb2.TrackSelfHostedClientEvent(
            requestID="test-req",
            workflowID="#1337",
            featureQualifiedName="test_feature",
            featureAiCatalogItem=True,
        )

    result_generator = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    with pytest.raises(grpc.RpcError):
        _ = [action async for action in result_generator]

    auth_user.can.assert_called_once_with(
        unit_primitive=GitLabUnitPrimitive.DUO_AGENT_PLATFORM,
        disallowed_issuers=[CloudConnectorConfig().service_name],
    )

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Unauthorized to track self-hosted workflow execution",
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_billing_event(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        yield contract_pb2.TrackSelfHostedClientEvent(
            requestID="test-req-id",
            workflowID="#1337",
            featureQualifiedName="test_feature",
            featureAiCatalogItem=True,
        )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]
    assert len(actions) == 1
    assert actions[0].requestID == "test-req-id"

    billing_event_client.send_billing_event.assert_called_once_with(
        auth_user,
        BillingEvent.DAP_FLOW_ON_COMPLETION,
        "DuoWorkflowService",
        unit_of_measure="request",
        quantity=1,
        metadata={
            "workflow_id": "#1337",
            "feature_qualified_name": "test_feature",
            "feature_ai_catalog_item": True,
            "execution_environment": ExecutionEnvironment.DAP.value,
            "llm_operations": [
                {
                    "token_count": 1,
                    "model_id": "self-hosted-model",
                    "model_engine": "litellm",
                    "model_provider": "litellm",
                    "model_vendor": None,
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "agent_name": None,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "operation_type": "standard",
                    "completed_at": None,
                }
            ],
            "tool_names": [],
            "orbit_called": False,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_type", "expected_source"),
    [
        ("merge_request_code_conflict", "merge_request_code_conflict"),
        ("", None),
        ("Not A Source!", None),
        ("a" * 65, None),
        ("merge_request_code_conflict\n", None),
    ],
    ids=["valid", "empty", "invalid_characters", "too_long", "trailing_newline"],
)
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_billing_event_source(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
    source_type,
    expected_source,
):
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        yield contract_pb2.TrackSelfHostedClientEvent(
            requestID="test-req-id",
            workflowID="#1337",
            featureQualifiedName="test_feature",
            sourceType=source_type,
        )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    _ = [action async for action in result]

    metadata = billing_event_client.send_billing_event.call_args.kwargs["metadata"]
    assert metadata.get("source") == expected_source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tracked", "expected_success_logs"),
    [(True, 1), (False, 0)],
)
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_logs_success_only_when_tracked(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
    tracked,
    expected_success_logs,
):
    """The success log is only emitted when the billing event was actually tracked, e.g. not when billing events are
    disabled."""
    auth_user.can = MagicMock(return_value=True)
    billing_event_client.send_billing_event.return_value = tracked

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        yield contract_pb2.TrackSelfHostedClientEvent(
            requestID="test-req-id",
            workflowID="#1337",
            featureQualifiedName="test_feature",
            featureAiCatalogItem=True,
        )

    with capture_logs() as cap_logs:
        result = servicer.TrackSelfHostedExecuteWorkflow(
            mock_request_iterator(),
            mock_context,
            billing_service=billing_event_service,
        )
        actions = [action async for action in result]

    assert [a.requestID for a in actions] == ["test-req-id"]
    billing_event_client.send_billing_event.assert_called_once()
    success_logs = [
        log
        for log in cap_logs
        if log["event"] == "Successfully sent billing event for self-hosted LLM auth"
    ]
    assert len(success_logs) == expected_success_logs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "feature_qualified_name",
    [
        "code_review/v1",
        "sast_fp_detection/v1",
        "secrets_fp_detection/v1",
        "resolve_sast_vulnerability/v1",
    ],
)
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_bills_once_per_workflow_feature_only_once(
    _mock_container,
    feature_qualified_name,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    """Repeated client events for a once-per-workflow feature emit only one billing event, but every LLM call is still
    acknowledged so the call proceeds."""
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id in ("req-1", "req-2", "req-3"):
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1337",
                featureQualifiedName=feature_qualified_name,
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]

    assert [a.requestID for a in actions] == ["req-1", "req-2", "req-3"]
    assert billing_event_client.send_billing_event.call_count == 1
    metadata = billing_event_client.send_billing_event.call_args.kwargs["metadata"]
    assert metadata["feature_qualified_name"] == feature_qualified_name


@pytest.mark.asyncio
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_bills_per_call_for_other_features(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    """Features not in BILL_ONCE_PER_WORKFLOW_FEATURES still bill per LLM call (regression guard)."""
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id in ("req-1", "req-2", "req-3"):
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1337",
                featureQualifiedName="software_development/v1",
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]

    assert [a.requestID for a in actions] == ["req-1", "req-2", "req-3"]
    assert billing_event_client.send_billing_event.call_count == 3


@pytest.mark.asyncio
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_mixes_bill_once_and_per_call_features(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    """A stream containing once-per-workflow + standard features bills 1 + N.

    Each once-per-workflow prefix has its own budget, so code_review and sast_fp_detection each emit once even though
    both are in the bill-once set.
    """
    auth_user.can = MagicMock(return_value=True)

    events = [
        ("req-1", "code_review/v1"),
        ("req-2", "code_review/v1"),
        ("req-3", "software_development/v1"),
        ("req-4", "software_development/v1"),
        ("req-5", "sast_fp_detection/v1"),
        ("req-6", "sast_fp_detection/v1"),
    ]

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id, feature in events:
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1337",
                featureQualifiedName=feature,
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]

    assert [a.requestID for a in actions] == [
        "req-1",
        "req-2",
        "req-3",
        "req-4",
        "req-5",
        "req-6",
    ]
    # 1 (code_review) + 2 (software_development per call) + 1 (sast_fp_detection)
    assert billing_event_client.send_billing_event.call_count == 4
    billed_features = [
        c.kwargs["metadata"]["feature_qualified_name"]
        for c in billing_event_client.send_billing_event.call_args_list
    ]
    assert billed_features == [
        "code_review/v1",
        "software_development/v1",
        "software_development/v1",
        "sast_fp_detection/v1",
    ]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_dedups_across_feature_versions(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    """Different versions of the same once-per-workflow feature share the budget.

    Dedup is keyed on the prefix (everything before the first '/'), matching Ruby's
    `feature_qualified_name&.split('/')&.first`.
    """
    auth_user.can = MagicMock(return_value=True)

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id, feature in [
            ("req-1", "code_review/v1"),
            ("req-2", "code_review/v2"),
            ("req-3", "code_review"),
        ]:
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1337",
                featureQualifiedName=feature,
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]

    assert [a.requestID for a in actions] == ["req-1", "req-2", "req-3"]
    assert billing_event_client.send_billing_event.call_count == 1


@pytest.mark.asyncio
@patch("duo_workflow_service.server.ContainerApplication")
async def test_track_self_hosted_execute_workflow_failure_does_not_consume_once_budget(
    _mock_container,
    billing_event_service,
    billing_event_client,
    auth_user,
    mock_context,
    servicer,
):
    """A failed emission must not mark the once-per-workflow feature as billed.

    Otherwise a transient Snowplow/quota failure on the first LLM call would silently drop the entire workflow's bill.
    """
    auth_user.can = MagicMock(return_value=True)
    # First emission raises; the second one succeeds and consumes the budget;
    # the third would be suppressed and never hits the client.
    billing_event_client.send_billing_event.side_effect = [
        RuntimeError("snowplow down"),
        None,
    ]

    async def mock_request_iterator() -> AsyncIterable[
        contract_pb2.TrackSelfHostedClientEvent
    ]:
        for request_id in ("req-1", "req-2", "req-3"):
            yield contract_pb2.TrackSelfHostedClientEvent(
                requestID=request_id,
                workflowID="#1337",
                featureQualifiedName="code_review/v1",
                featureAiCatalogItem=True,
            )

    result = servicer.TrackSelfHostedExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        billing_service=billing_event_service,
    )

    actions = [action async for action in result]

    # Every LLM call is acknowledged, even the one whose billing call raised.
    assert [a.requestID for a in actions] == ["req-1", "req-2", "req-3"]
    # Two attempts: req-1 raised (budget not consumed), req-2 succeeded
    # (budget consumed), req-3 was suppressed.
    assert billing_event_client.send_billing_event.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flow_config_schema_version,ignore_schema_version,expected_version",
    [
        ("experimental", True, "v1"),
        ("experimental", False, "experimental"),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.language_server_version")
async def test_execute_workflow_with_flow_config_schema_version_parameterized(
    mock_language_server_version,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    simple_flow_config,
    flow_config_schema_version,
    ignore_schema_version,
    expected_version,
    mock_context,
    servicer,
):
    # Setup mocks
    mock_language_server_version.get.return_value.ignore_broken_flow_schema_version.return_value = ignore_schema_version
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    authorized_flow_config = struct_pb2.Struct()
    authorized_flow_config.update(simple_flow_config)
    current_user.set(
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["duo_agent_platform"],
                extra={
                    "flow_config_digest": _flow_config_digest(authorized_flow_config)
                },
            ),
        )
    )

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="#1337",
                workflowDefinition="test",
                flowConfig=simple_flow_config,
                flowConfigSchemaVersion=flow_config_schema_version,
            )
        )

    # Setup user and context

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    expected_struct = struct_pb2.Struct()
    expected_struct.update(simple_flow_config)
    mock_resolve_flow.assert_called_once_with(
        InlineFlowRequest(
            config_struct=expected_struct,
            schema_version=expected_version,
            workflow_definition="test",
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {"flow_config_digest": "wrong-digest"},
        {"flow_config_digest": ""},
        {"flow_config_digest": 123},
        {"flow_config_digest": None},
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_unauthorized_inline_flow_config(
    mock_resolve_flow,
    mock_context,
    servicer,
    simple_flow_config,
):
    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                workflowDefinition="catalog-flow",
                flowConfig=simple_flow_config,
                flowConfigSchemaVersion="v1",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(grpc.RpcError):
        await anext(result)

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the supplied flow config",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_request",
    [
        pytest.param(
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
            id="registry-flow",
        ),
        pytest.param(
            contract_pb2.StartWorkflowRequest(workflowDefinition="developer/v1"),
            id="legacy-definition",
        ),
        pytest.param(contract_pb2.StartWorkflowRequest(), id="default-workflow"),
    ],
)
@pytest.mark.parametrize("claims_extra", [{"flow_config_digest": "bound-catalog-flow"}])
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_non_inline_flow_with_bound_token(
    mock_resolve_flow,
    mock_context,
    servicer,
    start_request,
):
    start_request.workflowID = "123"
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(grpc.RpcError):
        await anext(result)

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the supplied flow config",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [None, {}])
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_accepts_unbound_inline_flow_config_from_old_rails(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    simple_flow_config,
):
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                workflowDefinition="catalog-flow",
                flowConfig=simple_flow_config,
                flowConfigSchemaVersion="v1",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_allows_debug_user_to_change_inline_flow_config(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    simple_flow_config,
):
    current_user.set(CloudConnectorUser(authenticated=True, is_debug=True))
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                workflowDefinition="catalog-flow",
                flowConfig=simple_flow_config,
                flowConfigSchemaVersion="v1",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.duo_workflow_metrics")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_tracks_receive_start_request_internal_event(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_duo_workflow_metrics,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Test that both the receive_start_request internal event and Prometheus metric are tracked when ExecuteWorkflow is
    called."""
    # Setup mocks
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    # Setup user and context

    # Execute the test with mocked internal_event_client parameter
    mock_internal_event_client = create_mock_internal_event_client()
    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=mock_internal_event_client,
    )

    # Consume the async iterator to trigger the internal event tracking
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    # Verify the Prometheus metric was tracked
    mock_duo_workflow_metrics.count_agent_platform_receive_start_counter.assert_called_once_with(
        flow_type="software_development"
    )

    # Verify the internal event was tracked
    mock_internal_event_client.track_event.assert_called_with(
        event_name=EventEnum.RECEIVE_START_REQUEST.value,
        additional_properties=InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_RECEIVE_START_REQUEST_LABEL.value,
            property=EventPropertyEnum.WORKFLOW_ID.value,
            value=123,
        ),
        category="software_development",
    )


@pytest.mark.asyncio
async def test_send_events_sends_all_checkpoints_if_number_increases(servicer):
    yielded = []

    events = [
        contract_pb2.Action(
            newCheckpoint=contract_pb2.NewCheckpoint(),
        ),
        contract_pb2.Action(
            newCheckpoint=contract_pb2.NewCheckpoint(),
        ),
        OutboxSignal.NO_MORE_OUTBOUND_REQUESTS,
    ]

    mock_workflow_task = MagicMock()

    mock_workflow = MagicMock()
    mock_workflow.get_from_outbox = AsyncMock(side_effect=events)

    # Mock checkpoint_number to keep increasing so we send all checkpoints
    mock_notifier = MagicMock()
    mock_notifier.most_recent_checkpoint_number = MagicMock(side_effect=[1, 2])

    # Then mock the checkpoints returned to be different
    checkpoint1 = contract_pb2.NewCheckpoint(checkpoint='{"checkpoint":1}')
    checkpoint2 = contract_pb2.NewCheckpoint(checkpoint='{"checkpoint":2}')
    mock_notifier.most_recent_new_checkpoint = MagicMock(
        side_effect=[checkpoint1, checkpoint2]
    )
    mock_workflow.checkpoint_notifier = mock_notifier
    async for action in servicer.send_events(mock_workflow, mock_workflow_task):
        yielded.append(action)

    assert len(yielded) == 2
    assert yielded[0].newCheckpoint.checkpoint == '{"checkpoint":1}'
    assert yielded[1].newCheckpoint.checkpoint == '{"checkpoint":2}'


@pytest.mark.asyncio
async def test_send_events_sends_skips_checkpoint_if_already_sent(servicer):
    yielded = []

    # Add 2 newCheckpoint but we only expect to yield them once
    events = [
        contract_pb2.Action(
            newCheckpoint=contract_pb2.NewCheckpoint(),
        ),
        contract_pb2.Action(
            newCheckpoint=contract_pb2.NewCheckpoint(),
        ),
        OutboxSignal.NO_MORE_OUTBOUND_REQUESTS,
    ]

    mock_workflow_task = MagicMock()

    mock_workflow = MagicMock()
    mock_workflow.get_from_outbox = AsyncMock(side_effect=events)

    # Now we mock most_recent_checkpoint_number to always return the same
    # value. This should ensure that send_events skips the later checkpoints as
    # it assumes it has already been sent.
    mock_notifier = MagicMock()
    mock_notifier.most_recent_checkpoint_number = MagicMock(side_effect=[1, 1])

    checkpoint1 = contract_pb2.NewCheckpoint(checkpoint='{"checkpoint":1}')
    mock_notifier.most_recent_new_checkpoint = MagicMock(side_effect=[checkpoint1])
    mock_workflow.checkpoint_notifier = mock_notifier
    async for action in servicer.send_events(mock_workflow, mock_workflow_task):
        yielded.append(action)

    assert len(yielded) == 1
    assert yielded[0].newCheckpoint.checkpoint == '{"checkpoint":1}'


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["duo_agent_platform", "duo_chat"]])
@pytest.mark.parametrize(
    "workflow_definition, expected_mapped_definition, claims_extra",
    [
        (
            "duo_planner/experimental",
            "duo_planner/v1",
            {"flow_config_id": "duo_planner"},
        ),
        (
            "security_analyst_agent/experimental",
            "security_analyst_agent/v1",
            {"flow_config_id": "security_analyst_agent"},
        ),
        ("duo_planner/v1", "duo_planner/v1", {"flow_config_id": "duo_planner"}),
        (
            "security_analyst_agent/v1",
            "security_analyst_agent/v1",
            {"flow_config_id": "security_analyst_agent"},
        ),
        ("chat", "chat", None),
        ("software_development", "software_development", None),
        (
            "",
            "software_development",
            None,
        ),  # empty defaults to software_development via normalization
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.GLReportingEventContext")
async def test_workflow_definition_mapping(
    mock_gl_event_context_cls,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    expected_mapped_definition,
    claims_extra,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Integration test: verify experimental→v1 mapping is applied before billing/metrics."""
    # Setup mocks
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_gl_event_context_cls.from_workflow_definition.return_value = MagicMock(
        value="test"
    )

    # Setup user and context

    mock_internal_event_client = create_mock_internal_event_client()

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=mock_internal_event_client,
    )

    # Consume the async iterator
    with pytest.raises(StopAsyncIteration):
        await anext(result)

    # Verify the MAPPED definition was passed to GLReportingEventContext (billing/metrics)
    mock_gl_event_context_cls.from_workflow_definition.assert_called_once_with(
        expected_mapped_definition, False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        pytest.param(None, id="old-rails-token-without-claims"),
        pytest.param({}, id="old-rails-token-without-flow-binding"),
        pytest.param(
            {"flow_config_id": "developer"}, id="new-rails-token-with-binding"
        ),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_with_flow_config_id_happy_path(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    claims_extra,
):
    """Registry flows work with old unbound and new bound Rails tokens."""
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_resolve_flow.assert_called_once_with(
        RegistryFlowRequest(config_id="developer", schema_version="v1", version="1.0.0")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,start_request",
    [
        (
            {"flow_config_id": "secrets_fp_detection"},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
        ),
        (
            {"flow_config_id": ""},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
        ),
        (
            {"flow_config_id": 123},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
        ),
        (
            {"flow_config_id": None},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
        ),
        (
            {"flow_config_id": "secrets_fp_detection"},
            contract_pb2.StartWorkflowRequest(workflowDefinition="developer/v1"),
        ),
        (
            {"flow_config_id": "developer"},
            contract_pb2.StartWorkflowRequest(
                workflowDefinition="software_development"
            ),
        ),
        (
            {"flow_config_id": "developer"},
            contract_pb2.StartWorkflowRequest(
                flowConfig=struct_pb2.Struct(
                    fields={"version": struct_pb2.Value(string_value="v1")}
                ),
                flowConfigSchemaVersion="v1",
            ),
        ),
        (
            {"flow_config_id": "developer"},
            contract_pb2.StartWorkflowRequest(),
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_unauthorized_foundational_flow(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    start_request,
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    start_request.workflowID = "123"
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(grpc.RpcError):
        await anext(result)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the requested flow",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_is_debug", [True])
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_debug_user_bypasses_flow_binding(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    user_is_debug,
):
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,flow_version",
    [
        pytest.param(
            {"flow_config_id": "developer"}, "^3.0.0", id="no-version-binding"
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": "^3.0.0"},
            "^3.0.0",
            id="version-range-binding",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": "1.1.0"},
            "1.1.0",
            id="exact-version-binding",
        ),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_with_flow_version_happy_path(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    claims_extra,
    flow_version,
):
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion=flow_version,
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_resolve_flow.assert_called_once_with(
        RegistryFlowRequest(
            config_id="developer", schema_version="v1", version=flow_version
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,start_request",
    [
        pytest.param(
            {"flow_config_id": "workplan", "flow_version": "1.0.0"},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="workplan",
                flowConfigSchemaVersion="v1",
                flowVersion="1.1.0",
            ),
            id="flag-gated-version-swap",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": "^3.0.0"},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^2.0.0",
            ),
            id="major-version-swap",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": "^3.0.0"},
            contract_pb2.StartWorkflowRequest(workflowDefinition="developer/v1"),
            id="legacy-definition-downgrade",
        ),
        pytest.param(
            {"flow_version": "^3.0.0"},
            contract_pb2.StartWorkflowRequest(
                flowConfig=struct_pb2.Struct(
                    fields={"version": struct_pb2.Value(string_value="v1")}
                ),
                flowConfigSchemaVersion="v1",
            ),
            id="inline-flow-config",
        ),
        pytest.param(
            {"flow_version": "^3.0.0"},
            contract_pb2.StartWorkflowRequest(
                workflowDefinition="software_development"
            ),
            id="legacy-workflow",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": ""},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            id="empty-claim",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": 3},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="3",
            ),
            id="non-string-claim",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_version": None},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            id="null-claim",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_unauthorized_flow_version(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    start_request,
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    start_request.workflowID = "123"
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(grpc.RpcError):
        await anext(result)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the requested flow version",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_is_debug", [True])
@pytest.mark.parametrize(
    "claims_extra",
    [
        {
            "flow_config_id": "developer",
            "flow_version": "^3.0.0",
            "flow_config_schema_version": "experimental",
        }
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_debug_user_bypasses_flow_version_binding(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    user_is_debug,
    claims_extra,
):
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,start_request,expected",
    [
        pytest.param(
            {
                "flow_config_id": "fix_pipeline",
                "flow_version": "1.0.0",
                "flow_config_schema_version": "experimental",
            },
            contract_pb2.StartWorkflowRequest(
                flowConfigId="fix_pipeline",
                flowConfigSchemaVersion="experimental",
                flowVersion="1.0.0",
            ),
            RegistryFlowRequest(
                config_id="fix_pipeline", schema_version="experimental", version="1.0.0"
            ),
            id="experimental-binding",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_config_schema_version": "v1"},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            RegistryFlowRequest(
                config_id="developer", schema_version="v1", version="^3.0.0"
            ),
            id="v1-binding",
        ),
        pytest.param(
            {
                "flow_config_id": "duo_planner",
                "flow_config_schema_version": "experimental",
            },
            contract_pb2.StartWorkflowRequest(
                workflowDefinition="duo_planner/experimental"
            ),
            RegistryFlowRequest(
                config_id="duo_planner", schema_version="experimental", version="1.0.0"
            ),
            id="legacy-definition-before-billing-mapping",
        ),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_with_flow_config_schema_version_binding(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_context,
    servicer,
    claims_extra,
    start_request,
    expected,
):
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    start_request.workflowID = "123"
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_resolve_flow.assert_called_once_with(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,start_request",
    [
        pytest.param(
            {
                "flow_config_id": "fix_pipeline",
                "flow_version": "1.0.0",
                "flow_config_schema_version": "experimental",
            },
            contract_pb2.StartWorkflowRequest(
                flowConfigId="fix_pipeline",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
            ),
            id="experimental-to-v1-swap",
        ),
        pytest.param(
            {
                "flow_config_id": "resolve_dependency_bump",
                "flow_version": "1.0.0",
                "flow_config_schema_version": "v1",
            },
            contract_pb2.StartWorkflowRequest(
                flowConfigId="resolve_dependency_bump",
                flowConfigSchemaVersion="experimental",
                flowVersion="1.0.0",
            ),
            id="v1-to-experimental-swap",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_config_schema_version": "v1"},
            contract_pb2.StartWorkflowRequest(
                workflowDefinition="developer/experimental"
            ),
            id="legacy-definition-swap",
        ),
        pytest.param(
            {"flow_config_schema_version": "v1"},
            contract_pb2.StartWorkflowRequest(
                flowConfig=struct_pb2.Struct(
                    fields={"version": struct_pb2.Value(string_value="v1")}
                ),
                flowConfigSchemaVersion="v1",
            ),
            id="inline-flow-config",
        ),
        pytest.param(
            {"flow_config_schema_version": "v1"},
            contract_pb2.StartWorkflowRequest(
                workflowDefinition="software_development"
            ),
            id="legacy-workflow",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_config_schema_version": ""},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            id="empty-claim",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_config_schema_version": 1},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            id="non-string-claim",
        ),
        pytest.param(
            {"flow_config_id": "developer", "flow_config_schema_version": None},
            contract_pb2.StartWorkflowRequest(
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="^3.0.0",
            ),
            id="null-claim",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_unauthorized_flow_config_schema_version(
    mock_resolve_flow,
    mock_context,
    servicer,
    claims_extra,
    start_request,
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    start_request.workflowID = "123"
    start_request.goal = "test goal"

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start_request)

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(grpc.RpcError):
        await anext(result)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the requested flow schema version",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_empty_workflow_id_silently_drops(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """Empty workflowID is treated as a never-started connection and dropped silently.

    An empty workflowID indicates the client connected but didn't provide a meaningful request.  We drop it without
    logging a 'Finished RPC' entry or calling abort() so that these no-op connections don't appear as executed flows in
    observability tooling.
    """

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="",
                workflowDefinition="software_development",
                goal="test",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    items = [item async for item in result]

    assert items == []
    mock_resolve_flow.assert_not_called()
    mock_context.abort.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_id",
    ["", None],
    ids=["empty-string", "missing-field"],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_missing_or_empty_workflow_id_never_starts_workflow(
    mock_resolve_flow,
    workflow_id,
    mock_context,
    servicer,
):
    """resolve_flow is never called and the connection is dropped silently when workflowID is absent or empty."""

    start_request_kwargs: dict = {
        "workflowDefinition": "software_development",
        "goal": "test",
    }
    if workflow_id is not None:
        start_request_kwargs["workflowID"] = workflow_id

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(**start_request_kwargs)
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    items = [item async for item in result]

    assert items == []
    mock_resolve_flow.assert_not_called()
    mock_context.abort.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_flow_config_id_and_flow_config_conflict(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """Server returns INVALID_ARGUMENT when both flowConfigId and flowConfig are set."""
    flow_config = struct_pb2.Struct()
    flow_config.update({"version": "v1", "environment": "test"})

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId="developer",
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
                flowConfig=flow_config,
                goal="test",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises((StopAsyncIteration, grpc.RpcError)):
        await anext(result)

    # Validation fails before resolution — resolve_flow should never be called
    mock_resolve_flow.assert_not_called()
    mock_context.abort.assert_called_once()
    assert mock_context.abort.call_args[0][0] == grpc.StatusCode.INVALID_ARGUMENT
    assert "mutually exclusive" in mock_context.abort.call_args[0][1]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_value_error_from_resolve_returns_invalid_argument(
    mock_resolve_flow,
    start_request_iterator,
    mock_context,
    servicer,
):
    """ValueError from resolve_flow surfaces as INVALID_ARGUMENT, not INTERNAL."""
    mock_resolve_flow.side_effect = ValueError("Unknown flow: bad/v1")

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises((StopAsyncIteration, grpc.RpcError)):
        await anext(result)

    mock_context.abort.assert_called()
    abort_calls = [
        c
        for c in mock_context.abort.call_args_list
        if c[0][0] == grpc.StatusCode.INVALID_ARGUMENT
    ]
    assert len(abort_calls) > 0, "Expected INVALID_ARGUMENT abort"


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_flow_config_validation_error_is_collapsed(
    mock_resolve_flow,
    start_request_iterator,
    mock_context,
    servicer,
):
    """FlowConfig Pydantic validation errors are collapsed before being surfaced."""
    mock_resolve_flow.side_effect = ValueError(
        "Failed to create flow from FlowConfig protobuf: 1 validation error for "
        "FlowConfig\nprompts.0.unit_primitives.0\n  Input should be 'duo_chat' "
        "[type=enum, input_value='unkk', input_type=str]\n"
        "For further information visit https://errors.pydantic.dev/2.13/v/enum"
    )

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises((StopAsyncIteration, grpc.RpcError)):
        await anext(result)

    abort_calls = [
        c
        for c in mock_context.abort.call_args_list
        if c[0][0] == grpc.StatusCode.INVALID_ARGUMENT
    ]
    assert len(abort_calls) > 0, "Expected INVALID_ARGUMENT abort"
    assert (
        abort_calls[0][0][1]
        == "Failed to create flow from FlowConfig protobuf: validation error"
    )


# ---------------------------------------------------------------------------
# ValidateFlowConfig tests
# ---------------------------------------------------------------------------


def _make_flow_config_struct(
    version: str = "v1",
    environment: str = "ambient",
    entry_point: str = "comp",
    component_name: str = "comp",
    component_type: str = "AgentComponent",
    prompt_id: str = "test_prompt",
    toolset: Optional[List] = None,
    inputs: Optional[List] = None,
    routers: Optional[List] = None,
    prompts: Optional[List] = None,
    subagents: Optional[List] = None,
    include: Optional[List] = None,
) -> struct_pb2.Struct:
    """Build a minimal valid flow config as a protobuf Struct."""
    if toolset is None:
        toolset = []
    if inputs is None:
        inputs = [{"from": "context:goal", "as": "goal"}]
    if routers is None:
        routers = [{"from": component_name, "to": "end"}]
    if prompts is None:
        prompts = [
            {
                "prompt_id": prompt_id,
                "name": prompt_id,
                "unit_primitives": ["duo_agent_platform"],
                "prompt_template": {"system": "Hello {{ goal }}"},
            }
        ]

    config_dict: dict[str, Any] = {
        "version": version,
        "environment": environment,
        "flow": {"entry_point": entry_point},
        "components": [
            {
                "name": component_name,
                "type": component_type,
                "prompt_id": prompt_id,
                "toolset": toolset,
                "inputs": inputs,
            }
        ],
        "routers": routers,
        "prompts": prompts,
    }
    if subagents is not None:
        config_dict["components"][0]["subagents"] = subagents
    if include is not None:
        config_dict["include"] = include

    struct = struct_pb2.Struct()
    struct.update(config_dict)
    return struct


_AI_CATALOG_AGENT_REF: dict[str, Any] = {
    "source": "ai-catalog",
    "item_type": "agent",
    "item_id": "42",
    "version": "1.0.0",
}
_AI_CATALOG_UNVERSIONED: dict[str, Any] = {
    key: value for key, value in _AI_CATALOG_AGENT_REF.items() if key != "version"
}
_AI_CATALOG_UNIDENTIFIED: dict[str, Any] = {**_AI_CATALOG_AGENT_REF, "item_id": ""}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize(
    "entry,include,expected_error",
    [
        (_AI_CATALOG_AGENT_REF, _AI_CATALOG_AGENT_REF, None),
        (_AI_CATALOG_UNVERSIONED, _AI_CATALOG_UNVERSIONED, "must declare a version"),
        (
            _AI_CATALOG_UNIDENTIFIED,
            _AI_CATALOG_UNIDENTIFIED,
            "must name an agent",
        ),
        (
            _AI_CATALOG_AGENT_REF,
            {**_AI_CATALOG_AGENT_REF, "version": "2.0.0"},
            "'include' section does not declare them",
        ),
    ],
    ids=["declared_and_claimed", "no_version", "no_item_id", "claim_not_declared"],
)
async def test_validate_flow_config_with_an_ai_catalog_agent_reference(
    entry, include, expected_error
):
    """Runs the real validator, so an `ai-catalog` entry is checked end to end rather than against a mock."""
    service = DuoWorkflowService()

    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(
            subagents=[dict(entry)], include=[dict(include)]
        ),
    )
    response = await service.ValidateFlowConfig(
        request, MagicMock(spec=grpc.ServicerContext)
    )

    if expected_error is None:
        assert list(response.errors) == []
        assert response.valid is True
    else:
        assert response.valid is False
        assert any(expected_error in err for err in response.errors)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@pytest.mark.parametrize("component_count", [0, 2])
async def test_validate_flow_config_reports_a_broken_chat_partial_rule_as_a_validation_error(
    component_count,
):
    """Runs the real validator: a chat-partial rule is the author's mistake, not an unexpected error."""
    config_struct = struct_pb2.Struct()
    config_struct.update(
        {
            "version": "v1",
            "environment": "chat-partial",
            "components": [
                {"name": f"agent{index}", "type": "AgentComponent"}
                for index in range(component_count)
            ],
        }
    )
    service = DuoWorkflowService()

    with patch("duo_workflow_service.server.log") as mock_log:
        response = await service.ValidateFlowConfig(
            contract_pb2.ValidateFlowConfigRequest(flow_config=config_struct),
            MagicMock(spec=grpc.ServicerContext),
        )

    assert response.valid is False
    assert list(response.errors) == [
        "Value error, Chat-partial environment allows exactly one component, "
        f"but received {component_count}"
    ]
    mock_log.error.assert_not_called()
    mock_log.info.assert_any_call(
        "Flow config validation failed",
        errors=list(response.errors),
        size_bytes=config_struct.ByteSize(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_valid(mock_flow_validator_cls):
    """A valid flow config returns valid=True with no errors."""
    mock_validator = MagicMock()
    mock_validator.validate_dict = MagicMock()
    mock_flow_validator_cls.return_value = mock_validator

    mock_context = MagicMock(spec=grpc.ServicerContext)
    service = DuoWorkflowService()

    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )
    response = await service.ValidateFlowConfig(request, mock_context)

    assert isinstance(response, contract_pb2.ValidateFlowConfigResponse)
    assert response.valid is True
    assert not response.errors
    mock_validator.validate_dict.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_invalid_raises_value_error(mock_flow_validator_cls):
    """A flow config that fails validation returns valid=False with error messages."""
    mock_validator = MagicMock()
    mock_validator.validate_dict = MagicMock(
        side_effect=ValueError("missing input variables: {'goal'}")
    )
    mock_flow_validator_cls.return_value = mock_validator

    mock_context = MagicMock(spec=grpc.ServicerContext)
    service = DuoWorkflowService()

    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(inputs=[]),
    )
    response = await service.ValidateFlowConfig(request, mock_context)

    assert isinstance(response, contract_pb2.ValidateFlowConfigResponse)
    assert response.valid is False
    assert len(response.errors) == 1
    assert "missing input variables" in response.errors[0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
async def test_validate_flow_config_missing_flow_config():
    """A request without flow_config returns valid=False with a descriptive error."""
    mock_context = MagicMock(spec=grpc.ServicerContext)
    service = DuoWorkflowService()

    request = contract_pb2.ValidateFlowConfigRequest()
    response = await service.ValidateFlowConfig(request, mock_context)

    assert response.valid is False
    assert any("flow_config" in err for err in response.errors)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
async def test_validate_flow_config_missing_version_in_config():
    """A config without an embedded `version` field returns the validator's error."""
    mock_context = MagicMock(spec=grpc.ServicerContext)
    service = DuoWorkflowService()

    config_struct = struct_pb2.Struct()
    config_struct.update({"environment": "ambient"})
    request = contract_pb2.ValidateFlowConfigRequest(flow_config=config_struct)
    response = await service.ValidateFlowConfig(request, mock_context)

    assert response.valid is False
    assert any(
        "Missing required field 'version' in flow config" in err
        for err in response.errors
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_unexpected_exception(mock_flow_validator_cls):
    """Unexpected exceptions are caught and returned as validation errors."""
    mock_validator = MagicMock()
    mock_validator.validate_dict = MagicMock(
        side_effect=RuntimeError("Something went very wrong")
    )
    mock_flow_validator_cls.return_value = mock_validator

    mock_context = MagicMock(spec=grpc.ServicerContext)
    service = DuoWorkflowService()

    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )
    response = await service.ValidateFlowConfig(request, mock_context)

    assert response.valid is False
    assert len(response.errors) == 1
    assert "RuntimeError" in response.errors[0]
    assert "Something went very wrong" in response.errors[0]


@contextmanager
def _flow_validation_limits(container, **limits):
    """Temporarily override the ValidateFlowConfig caps on the shared module-scoped container.

    ConfigurationOption has no reset_override(); override() sets the value in place, so restoring the original values
    with a second override() is the only way to undo the change.
    """
    provider = container.config.duo_workflow.flow_validation
    original = dict(provider())
    provider.override({**original, **limits})
    try:
        yield
    finally:
        provider.override(original)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_rejects_oversized_request(
    mock_flow_validator_cls, mock_duo_workflow_service_container
):
    """A flow_config over the byte cap is rejected before the validator is even constructed."""
    service = DuoWorkflowService()
    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )
    size_bytes = request.flow_config.ByteSize()

    with (
        _flow_validation_limits(
            mock_duo_workflow_service_container, max_bytes=size_bytes - 1
        ),
        capture_logs() as cap_logs,
    ):
        response = await service.ValidateFlowConfig(
            request, MagicMock(spec=grpc.ServicerContext)
        )

    assert response.valid is False
    assert list(response.errors) == [
        f"Flow config is {size_bytes} bytes; the maximum is {size_bytes - 1} bytes"
    ]
    mock_flow_validator_cls.assert_not_called()
    assert any(
        entry["log_level"] == "warning"
        and entry["event"] == "Flow config rejected: exceeds size limit"
        for entry in cap_logs
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_at_size_limit_is_validated(
    mock_flow_validator_cls, mock_duo_workflow_service_container
):
    """A flow_config exactly at the byte cap still goes through validation."""
    mock_flow_validator_cls.return_value.validate_dict = MagicMock()
    service = DuoWorkflowService()
    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )

    with _flow_validation_limits(
        mock_duo_workflow_service_container, max_bytes=request.flow_config.ByteSize()
    ):
        response = await service.ValidateFlowConfig(
            request, MagicMock(spec=grpc.ServicerContext)
        )

    assert response.valid is True
    mock_flow_validator_cls.return_value.validate_dict.assert_called_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_passes_component_cap_to_validator(
    mock_flow_validator_cls, mock_duo_workflow_service_container
):
    mock_flow_validator_cls.return_value.validate_dict = MagicMock()
    service = DuoWorkflowService()
    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )

    with _flow_validation_limits(mock_duo_workflow_service_container, max_components=7):
        await service.ValidateFlowConfig(request, MagicMock(spec=grpc.ServicerContext))

    mock_flow_validator_cls.assert_called_once_with(max_components=7)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_duo_workflow_service_container")
@patch("duo_workflow_service.server.FlowValidator")
async def test_validate_flow_config_runs_validation_on_the_dedicated_worker(
    mock_flow_validator_cls,
):
    """validate_dict is CPU-bound, so it runs on the dedicated flow-validation worker with the caller's context.

    run_in_executor does not copy contextvars on its own, so the handler must copy them explicitly; the context var set
    here has to be visible from inside the worker.
    """
    request_marker: contextvars.ContextVar[str] = contextvars.ContextVar(
        "request_marker", default="unset"
    )
    request_marker.set("from-handler-context")
    seen: list[tuple[int, str, str]] = []

    def record(_config):
        seen.append(
            (
                threading.get_ident(),
                threading.current_thread().name,
                request_marker.get(),
            )
        )

    mock_flow_validator_cls.return_value.validate_dict = MagicMock(side_effect=record)
    service = DuoWorkflowService()
    request = contract_pb2.ValidateFlowConfigRequest(
        flow_config=_make_flow_config_struct(),
    )

    response = await service.ValidateFlowConfig(
        request, MagicMock(spec=grpc.ServicerContext)
    )

    assert response.valid is True
    ((thread_id, thread_name, marker),) = seen
    assert thread_id != threading.get_ident()
    assert thread_name.startswith("flow-validation")
    assert marker == "from-handler-context"


@pytest.mark.asyncio
async def test_validate_flow_config_rejects_too_many_components_end_to_end(
    mock_duo_workflow_service_container,
):
    """Runs the real validator: the component cap configured on the container reaches it."""
    service = DuoWorkflowService()
    config_dict = MessageToDict(_make_flow_config_struct())
    second = dict(config_dict["components"][0], name="second")
    config_dict["components"].append(second)
    config_dict["routers"] = [
        {"from": "comp", "to": "second"},
        {"from": "second", "to": "end"},
    ]
    struct = struct_pb2.Struct()
    struct.update(config_dict)

    with (
        _flow_validation_limits(mock_duo_workflow_service_container, max_components=1),
        capture_logs() as cap_logs,
    ):
        response = await service.ValidateFlowConfig(
            contract_pb2.ValidateFlowConfigRequest(flow_config=struct),
            MagicMock(spec=grpc.ServicerContext),
        )

    assert response.valid is False
    assert list(response.errors) == ["Flow config has 2 components; the maximum is 1"]
    assert any(
        entry["log_level"] == "warning"
        and entry["event"] == "Flow config rejected: exceeds component limit"
        for entry in cap_logs
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.interceptors.route.usage_quota.current_monitoring_context")
async def test_monitoring_context_workflow_never_started_set_for_empty_workflow_id(
    mock_current_monitoring_context,
    mock_context,
    servicer,
):
    """Empty workflowID sets workflow_no_start_reason on the monitoring context.

    The check happens in the usage_quota interceptor before server.py is entered, so no abort is issued and the
    monitoring context carries the reason.
    """
    monitoring_context = MonitoringContext()
    mock_current_monitoring_context.get.return_value = monitoring_context

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="",
                workflowDefinition="duo_planner/v1",
                goal="test",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    items = [item async for item in result]

    assert items == []
    mock_context.abort.assert_not_called()
    assert monitoring_context.workflow_no_start_reason == "EMPTY_START_REQUEST"


@pytest.mark.asyncio
@patch("duo_workflow_service.interceptors.route.usage_quota.current_monitoring_context")
async def test_flow_versioning_identity_not_stamped_on_empty_workflow_id(
    mock_current_monitoring_context,
    mock_context,
    servicer,
):
    """Flow versioning identity is stamped only after a flow is resolved.

    A request with an empty workflowID is dropped before server.py runs, so flow_id / flow_version / schema_version must
    remain unset.
    """
    monitoring_context = MonitoringContext()
    mock_current_monitoring_context.get.return_value = monitoring_context

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="",
                workflowDefinition="duo_planner/v1",
                goal="test",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    items = [item async for item in result]

    assert items == []
    mock_context.abort.assert_not_called()
    assert monitoring_context.flow_id is None
    assert monitoring_context.flow_version is None
    assert monitoring_context.schema_version is None


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.resolve_flow")
async def test_flow_versioning_identity_not_stamped_when_resolution_fails(
    mock_resolve_flow,
    mock_current_monitoring_context,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Identity is not stamped when resolve_flow raises.

    ``set_flow_identity`` runs only after a successful resolution; if ``resolve_flow``
    raises (e.g. unknown flow), ``context.abort()`` fires first and the flow versioning
    fields stay unset.
    """
    monitoring_context = MonitoringContext()
    mock_current_monitoring_context.get.return_value = monitoring_context
    mock_resolve_flow.side_effect = ValueError("Unknown flow: bad/v1")

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises((StopAsyncIteration, grpc.RpcError)):
        await anext(result)

    mock_context.abort.assert_called_with(
        grpc.StatusCode.INVALID_ARGUMENT, "Unknown flow: bad/v1"
    )
    assert monitoring_context.flow_id is None
    assert monitoring_context.flow_version is None
    assert monitoring_context.schema_version is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["claude_sonnet_5_vertex", None])
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_records_model_identifier(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    model_name,
    start_request_iterator,
    mock_context,
    servicer,
):
    """ExecuteWorkflow records the model from the request metadata before the workflow runs."""
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.successful_execution = MagicMock(return_value=True)
    mock_workflow.last_error = None
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)
    monitoring_context = MonitoringContext()
    mock_current_monitoring_context.get.return_value = monitoring_context
    model_metadata = (
        _gitlab_model(model_name, ModelSelectionConfig.instance().get_model(model_name))
        if model_name
        else None
    )
    token = current_model_metadata_context.set(model_metadata)

    try:
        result = servicer.ExecuteWorkflow(
            start_request_iterator,
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )

        with pytest.raises(StopAsyncIteration):
            await anext(result)
    finally:
        current_model_metadata_context.reset(token)

    assert monitoring_context.model_identifier == model_name


@pytest.mark.asyncio
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.normalize_flow_request")
async def test_execute_workflow_records_model_identifier_when_aborted_at_start(
    mock_normalize_flow_request,
    mock_current_monitoring_context,
    start_request_iterator,
    mock_context,
    servicer,
):
    """A request that aborts before the flat-rate check is logged with the requested model."""
    mock_normalize_flow_request.side_effect = ValueError("bad request")
    monitoring_context = MonitoringContext()
    mock_current_monitoring_context.get.return_value = monitoring_context
    model_name = "claude_sonnet_5_vertex"
    token = current_model_metadata_context.set(
        _gitlab_model(model_name, ModelSelectionConfig.instance().get_model(model_name))
    )

    try:
        result = servicer.ExecuteWorkflow(
            start_request_iterator,
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )

        with pytest.raises(grpc.RpcError):
            await anext(result)
    finally:
        current_model_metadata_context.reset(token)

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.INVALID_ARGUMENT, "bad request"
    )
    assert monitoring_context.model_identifier == model_name


@pytest.mark.parametrize(
    "message,expected",
    [
        pytest.param(
            (
                "Vertex_aiException BadRequestError - b'"
                '{"type":"error","error":{"type":"invalid_request_error",'
                '"message":"max_tokens: 99999999 > 128000, which is the maximum'
                ' allowed number of output tokens for claude-sonnet-4-6"}}'
                "'"
            ),
            "max_tokens: too large",
            id="parses_body_and_normalizes_max_tokens",
        ),
        pytest.param(
            "Vertex_aiException BadRequestError - b'{not valid json}'",
            None,  # non-empty fallback; checked separately below
            id="invalid_json_falls_back_to_non_empty_string",
        ),
        pytest.param(
            (
                "litellm.BadRequestError: BedrockException - "
                '{"message":"1 validation error detected: Value at '
                "'messages.2.member.content.1.member.toolUse.name' failed to satisfy "
                "constraint: Member must satisfy regular expression pattern: "
                '[a-zA-Z0-9_-]+"}'
            ),
            "BedrockException",
            id="bedrock_validation_error_collapses_to_stable_label",
        ),
        pytest.param(
            (
                "litellm.BadRequestError: Fireworks_aiException - "
                '{"error":{"object":"error","type":"invalid_request_error",'
                '"code":"invalid_request_error","message":"2 request validation '
                "errors: Input should be a valid string, field: "
                "'messages[2].content.str', value: [{'text': 'Hi', 'type': 'text', "
                "'index': 0}]; Extra inputs are not permitted, field: "
                "'messages[2].content.list[ChatMessageContent][0].index', "
                'value: 0"}}'
            ),
            "Fireworks_aiException - validation error",
            id="fireworks_validation_errors_collapse_to_stable_label",
        ),
        pytest.param(
            (
                "litellm.BadRequestError: Fireworks_aiException - "
                '{"error":{"object":"error","type":"invalid_request_error",'
                '"code":"invalid_request_error","message":"1 request validation '
                "error: Input should be a valid string, field: "
                "'messages[1].content.str', value: []\"}}"
            ),
            "Fireworks_aiException - validation error",
            id="fireworks_single_validation_error_collapses_to_stable_label",
        ),
    ],
)
def test_extract_error_message_litellm_bad_request(message, expected):
    error = LiteLLMBadRequestError(
        message=message,
        model="claude-sonnet-4-6",
        llm_provider="vertex_ai",
    )
    result = _extract_error_message(error)
    if expected is None:
        assert isinstance(result, str) and result
    else:
        assert result == expected


def test_extract_error_message_context_window_exceeded_error_is_collapsed():
    # The provider wrappers and JSON payload vary per provider/model, so the
    # details are collapsed to a stable "Context window exceeded" message.
    error = LiteLLMContextWindowExceededError(
        message=(
            "litellm.ContextWindowExceededError: litellm.BadRequestError: "
            'BedrockException: Context Window Error - {"message":"The model '
            'returned the following errors: Input is too long for requested model."}'
        ),
        model="claude-sonnet-4-6",
        llm_provider="bedrock",
    )
    assert _extract_error_message(error) == "Context window exceeded"

    # ContextWindowExceededError is a subclass of BadRequestError; a plain
    # BadRequestError must still go through the BadRequestError branch.
    bad_request_error = LiteLLMBadRequestError(
        message="some bad request",
        model="claude-sonnet-4-6",
        llm_provider="vertex_ai",
    )
    assert _extract_error_message(bad_request_error) == "some bad request"


@pytest.mark.parametrize(
    "message,body,status_code,expected",
    [
        pytest.param(
            "ignored",
            {
                "type": "error",
                "error": {"type": "overloaded_error", "message": "Overloaded"},
            },
            529,
            "Overloaded",
            id="parses_nested_error_message",
        ),
        pytest.param(
            "Overloaded",
            {"type": "error", "error": "overloaded_error"},
            529,
            None,  # falls back to str(error); checked as non-empty string
            id="non_dict_error_field_falls_back_to_str",
        ),
        pytest.param(
            "ignored",
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: 205531 tokens > 200000 maximum",
                },
            },
            400,
            "prompt is too long: <N> tokens > 200000 maximum",
            id="normalizes_token_count",
        ),
    ],
)
def test_extract_error_message_anthropic_api_status_error(
    message, body, status_code, expected
):
    mock_response = MagicMock()
    mock_response.status_code = status_code
    error = APIStatusError(message, response=mock_response, body=body)
    result = _extract_error_message(error)
    if expected is None:
        assert isinstance(result, str) and result
    else:
        assert result == expected


def test_extract_error_message_generic_error_falls_back_to_str():
    error = ValueError("something went wrong")
    assert _extract_error_message(error) == "something went wrong"


@pytest.mark.parametrize(
    "raw,error_type,status_code,expected",
    [
        pytest.param(
            "prompt is too long: 205531 tokens > 200000 maximum",
            ModelErrorType.REQUEST_TOO_LARGE,
            413,
            "prompt is too long: <N> tokens > 200000 maximum",
            id="normalizes_token_count",
        ),
        pytest.param(
            "Error code: 200 - {'type': 'error', 'error': {'details': None, "
            "'type': 'api_error', 'message': 'Internal server error'}, "
            "'request_id': 'req_011CcLLGhf9uyDMumz3CovMG'}",
            ModelErrorType.API_ERROR,
            200,
            "Internal server error",
            id="parses_embedded_dict",
        ),
        pytest.param(
            "Error code: 400 - {'type': 'error', 'error': {'message': \"can't process request\"}, "
            "'request_id': 'req_abc'}",
            ModelErrorType.API_ERROR,
            400,
            "can't process request",
            id="message_with_single_quote",
        ),
        pytest.param(
            "Error code: 500 - {invalid python dict",
            ModelErrorType.API_ERROR,
            500,
            "Error code: 500 - {invalid python dict",
            id="invalid_dict_falls_back_to_raw",
        ),
        pytest.param(
            "Error code: 500 - {key: value with no quotes}",
            ModelErrorType.API_ERROR,
            500,
            "Error code: 500 - {key: value with no quotes}",
            id="unparseable_braces_falls_back_to_raw",
        ),
    ],
)
def test_extract_error_message_model_error(raw, error_type, status_code, expected):
    error = ModelError(
        error_type=error_type,
        status_code=status_code,
        message=raw,
    )
    assert _extract_error_message(error) == expected


def test_extract_error_message_security_exception_returns_generic_message():
    error = SecurityException("Flow config prompt contains dangerous content.")
    assert (
        _extract_error_message(error) == "Flow configuration failed security validation"
    )


@pytest.mark.parametrize(
    "status_event,error_body",
    [
        (
            WorkflowStatusEventEnum.RETRY,
            {"message": "Can not retry workflow that has status finished"},
        ),
        (
            WorkflowStatusEventEnum.REQUIRE_INPUT,
            {"message": "Can not require_input workflow that has status stopped"},
        ),
    ],
)
def test_extract_error_message_bad_status_event_is_collapsed(status_event, error_body):
    # The rejected status event and the Rails error body vary per request, so only the
    # stable prefix should be surfaced.
    error = BadStatusEvent(status_event, error_body)
    assert (
        _extract_error_message(error)
        == "Session status cannot be updated due to bad status event"
    )


def test_extract_error_message_checkpoint_save_error_is_collapsed():
    # The Rails error body (PG error, SQL fragment, offending JSON) varies per request,
    # so it is collapsed to a stable, generic message.
    error = CheckpointSaveError(
        "Failed to save checkpoint: {'message': '400 Bad request - "
        "PG::UntranslatableCharacter: ERROR: unsupported Unicode escape sequence'}"
    )
    assert _extract_error_message(error) == "Failed to save checkpoint"


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            "Archived workflow can not be executed. Please create a new workflow.",
            id="archived",
        ),
    ],
)
def test_extract_error_message_unsupported_status_event_is_preserved(message):
    # UnsupportedStatusEvent messages that aren't status-event rejections are already
    # low cardinality and must keep their full text.
    assert _extract_error_message(UnsupportedStatusEvent(message)) == message


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            "Failed to create flow from FlowConfig protobuf: 1 validation error for "
            "FlowConfig\nprompts.0.unit_primitives.0\n  Input should be 'duo_chat' "
            "[type=enum, input_value='read_issue', input_type=str]\n"
            "For further information visit https://errors.pydantic.dev/2.13/v/enum",
            id="single_validation_error",
        ),
        pytest.param(
            "Failed to create flow from FlowConfig protobuf: 2 validation errors for "
            "FlowConfig\nprompts.0.unit_primitives.0\n  Input should be 'duo_chat' "
            "[type=enum, input_value='read_issue', input_type=str]\n"
            "prompts.0.unit_primitives.1\n  Input should be 'duo_chat' "
            "[type=enum, input_value='update_issue', input_type=str]\n"
            "For further information visit https://errors.pydantic.dev/2.13/v/enum",
            id="multiple_validation_errors",
        ),
    ],
)
def test_extract_error_message_flow_config_validation_error(message):
    error = ValueError(message)
    assert (
        _extract_error_message(error)
        == "Failed to create flow from FlowConfig protobuf: validation error"
    )


def test_extract_error_message_flow_config_non_validation_error_preserved():
    # A FlowConfig failure that isn't a Pydantic validation error keeps its full message.
    error = ValueError("Failed to create flow from FlowConfig protobuf: boom")
    assert (
        _extract_error_message(error)
        == "Failed to create flow from FlowConfig protobuf: boom"
    )


def test_extract_error_message_additional_context_schema_error_is_collapsed():
    # jsonschema.ValidationError str() embeds the full schema and instance; only the
    # "input '<category>' does not match specified schema" prefix should be surfaced.
    error = ValueError(
        "input 'agent_platform_standard_context' does not match specified schema: "
        "Additional properties are not allowed ('service_account_name' was unexpected)"
        "\n\nFailed validating 'additionalProperties' in schema:\n"
        "{'$schema': 'https://json-schema.org/draft/2020-12/schema#', ...}\n\n"
        "On instance:\n{'service_account_name': 'some-account-name-...'}"
    )
    assert (
        _extract_error_message(error)
        == "input 'agent_platform_standard_context' does not match specified schema"
    )


@pytest.mark.parametrize(
    "target,subkeys,key",
    [
        pytest.param("context", "issue_iid", "issue_iid", id="context_input"),
        pytest.param(
            "context",
            "inputs.prep_probe_alpha.field_one",
            "prep_probe_alpha",
            id="nested_context_input",
        ),
        pytest.param(
            "conversation_history", "after_gate", "after_gate", id="history_input"
        ),
    ],
)
def test_extract_error_message_missing_required_input_is_collapsed(
    target, subkeys, key
):
    # The input path and missing key vary per flow and fragment error grouping, so
    # only a stable message should be surfaced.
    error = KeyError(
        f"Missing required input '{target}:{subkeys}': '{key}' not found in state. "
        "If this is populated from a flow's additional_context, confirm "
        "the caller supplied that category, or mark this input "
        "'optional: true' if it may legitimately be absent."
    )
    assert _extract_error_message(error) == "Missing required input not found in state"


@pytest.mark.parametrize(
    "message,expected",
    [
        pytest.param(
            "GraphQL errors: [{'message': 'Variable $workflowId of type "
            "AiDuoWorkflowsWorkflowID! was provided invalid value', "
            "'locations': [{'line': 2, 'column': 5}]}]",
            "GraphQL errors",
            id="plain_graphql_errors",
        ),
        pytest.param(
            "Invalid workflow ID: GraphQL errors: [{'message': 'Workflow not found', "
            "'locations': [{'line': 2, 'column': 5}], 'path': ['duoWorkflowWorkflows'], "
            "'extensions': {'code': 'WORKFLOW_NOT_FOUND'}}]",
            "Invalid workflow ID: GraphQL errors",
            id="prefixed_graphql_errors",
        ),
        pytest.param(
            "GraphQL errors: [{'message': 'Variable $workflowId\n"
            "was provided invalid value'}]",
            "GraphQL errors",
            id="multiline_graphql_errors",
        ),
    ],
)
def test_extract_error_message_graphql_errors_collapse(message, expected):
    # GraphQL failures embed a per-request payload (variable names, locations, codes)
    # that fragments SLO grouping; only the stable "GraphQL errors" label (with any
    # leading prefix preserved) should be surfaced.
    assert _extract_error_message(Exception(message)) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        pytest.param(
            "An error occurred while processing your request. You can retry your "
            "request, or contact us through our help center at help.openai.com if the "
            "error persists. Please include the request ID "
            "req_some_id in your message.",
            "An error occurred while processing your request.",
            id="plain_openai_api_error",
        ),
        pytest.param(
            "litellm.APIError: OpenAIException - An error occurred while processing "
            "your request. You can retry your request, or contact us through our help "
            "center at help.openai.com if the error persists. Please include the "
            "request ID req_some_id in your message.",
            "litellm.APIError: OpenAIException - An error occurred while processing "
            "your request.",
            id="prefixed_openai_api_error",
        ),
    ],
)
def test_extract_error_message_openai_api_error_collapse(message, expected):
    # OpenAI APIError messages append retry guidance and a per-request ID that
    # fragments SLO grouping; only the stable leading sentence (with any leading
    # prefix preserved) should be surfaced.
    assert _extract_error_message(Exception(message)) == expected


class _ComponentLike(BaseModel):
    """Stand-in for a component model whose validator rejects the config."""

    name: str
    tool_name: str

    @model_validator(mode="before")
    @classmethod
    def _validate(cls, data):
        if not data.get("toolset"):
            raise ValueError("toolset is required")
        return data


def test_extract_error_message_pydantic_validation_error_drops_offending_input():
    # str(ValidationError) embeds the whole input dict, including object reprs with
    # memory addresses, so only the model title and message may be surfaced.
    with pytest.raises(PydanticValidationError) as exc_info:
        _ComponentLike(name="git_unshallow", tool_name="run_command", toolset={})

    result = _extract_error_message(exc_info.value)

    assert result == "_ComponentLike: toolset is required"
    assert "input_value" not in result


def test_extract_error_message_pydantic_validation_error_includes_field_location():
    with pytest.raises(PydanticValidationError) as exc_info:
        _ComponentLike(name="git_unshallow", toolset={"run_command": object()})

    assert (
        _extract_error_message(exc_info.value)
        == "_ComponentLike: tool_name: Field required"
    )


def test_extract_error_message_pydantic_validation_error_caps_error_count():
    class _ManyFields(BaseModel):
        a: int
        b: int
        c: int
        d: int
        e: int

    with pytest.raises(PydanticValidationError) as exc_info:
        _ManyFields()

    assert _extract_error_message(exc_info.value) == (
        "_ManyFields: a: Field required; b: Field required; c: Field required; "
        "(+2 more)"
    )


def test_extract_error_message_bedrock_api_connection_error_collapses_to_stable_prefix():
    # Bedrock authorization errors embed a per-request ARN/action/resource in the JSON
    # payload, causing each occurrence to fragment into its own SLO row.  The function
    # must strip the variable "BedrockException - {...}" tail so that all Bedrock auth
    # failures group under the stable "litellm.APIConnectionError" label.
    bedrock_msg = (
        "litellm.APIConnectionError: BedrockException - "
        '{"Message":"User: arn:aws:iam::123456789012:role/MyRole is not authorized to perform: '
        "bedrock:InvokeModelWithResponseStream on resource "
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0 "
        'because no resource-based policy allows the bedrock:InvokeModelWithResponseStream action"}'
    )
    error = LiteLLMAPIConnectionError(
        message=bedrock_msg,
        llm_provider="bedrock",
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
    )
    assert _extract_error_message(error) == "litellm.APIConnectionError"


def test_extract_error_message_non_bedrock_api_connection_error_is_left_untouched():
    # Non-Bedrock APIConnectionErrors have no "BedrockException - {...}" payload, so
    # the function must fall back gracefully and preserve the original message.
    error = LiteLLMAPIConnectionError(
        message="litellm.APIConnectionError: Connection refused",
        llm_provider="openai",
        model="gpt-4",
    )
    result = _extract_error_message(error)
    assert "Connection refused" in result


def test_extract_error_message_api_connection_error_token_normalization_still_applies():
    # The trailing token-count normalization must still fire for APIConnectionError
    # messages that contain a token count (edge case: non-Bedrock error with token info).
    error = LiteLLMAPIConnectionError(
        message="litellm.APIConnectionError: prompt is too long: 205531 tokens > 200000 maximum",
        llm_provider="openai",
        model="gpt-4",
    )
    result = _extract_error_message(error)
    assert "<N> tokens" in result
    assert "205531" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason,expected_cancel_msg",
    [
        (
            "WORKHORSE_SERVER_SHUTDOWN",
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
        ),
        (
            "WORKHORSE_WEBSOCKET_PING_FAILED",
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
        ),
        (
            "WORKHORSE_WEBSOCKET_PONG_TIMEOUT",
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
        ),
        (
            "WORKHORSE_RUN_LIMIT",
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
        ),
        (
            "WORKHORSE_WEBSOCKET_CLOSE_1000",
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
        ),
        (
            "user_requested",
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
        ),
    ],
)
@patch("duo_workflow_service.server.current_monitoring_context")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_stop_workflow_event_cancels_with_correct_message(
    mock_resolve_flow,
    mock_abstract_workflow_class,
    mock_current_monitoring_context,
    stop_reason,
    expected_cancel_msg,
    mock_context,
    servicer,
):
    """Test that stopWorkflow events cancel the workflow task with the correct message.

    Infrastructure-initiated stops (INFRA_STOP_REASONS) must use AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST so that
    __aexit__ skips the Rails status update.  User-initiated stops use AIO_CANCEL_STOP_WORKFLOW_REQUEST.
    """
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"

    # The workflow task will be cancelled; simulate it raising CancelledError
    # with the expected message so the outer handler sees it.
    mock_workflow.get_from_outbox = AsyncMock(
        side_effect=asyncio.CancelledError(expected_cancel_msg)
    )

    mock_monitoring_context = MagicMock()
    mock_current_monitoring_context.get.return_value = mock_monitoring_context

    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    # Use a mock task for the workflow task so we can assert cancel() is called with
    # the correct message.  The second create_task call (receive_events) must use the
    # real asyncio.create_task so the event-processing coroutine actually runs.
    #
    # Synchronisation strategy:
    # - mock_workflow_task is a MagicMock whose cancel() records calls and sets an
    #   asyncio.Event so get_from_outbox can unblock and raise CancelledError.
    # - mock_workflow_task.done() returns True so abort_workflow skips the await.
    # - get_from_outbox waits for the event, then raises CancelledError with the
    #   expected message, simulating the workflow task being cancelled.
    cancel_called_event = asyncio.Event()
    cancel_calls: list[str] = []

    mock_workflow_task = MagicMock()
    mock_workflow_task.done.return_value = True

    def record_cancel(msg: str = "") -> bool:
        cancel_calls.append(msg)
        cancel_called_event.set()
        return True

    mock_workflow_task.cancel = record_cancel

    async def get_from_outbox_waiting():
        await cancel_called_event.wait()
        raise asyncio.CancelledError(expected_cancel_msg)

    mock_workflow.get_from_outbox = get_from_outbox_waiting

    original_create_task = asyncio.create_task
    call_count = 0

    def mock_create_task(coro, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First call: workflow task — return the mock so cancel() can be asserted.
            # Close the coroutine to avoid a ResourceWarning.
            coro.close()
            return mock_workflow_task
        # Subsequent calls (receive_events task, etc.) use the real implementation.
        return original_create_task(coro, **kwargs)

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                workflowDefinition="software_development",
                goal="test",
            )
        )
        # Send the stopWorkflow event after the start
        yield contract_pb2.ClientEvent(
            stopWorkflow=contract_pb2.StopWorkflowRequest(reason=stop_reason)
        )

    with patch("asyncio.create_task", side_effect=mock_create_task):
        result = servicer.ExecuteWorkflow(
            mock_request_iterator(),
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )

        with pytest.raises(asyncio.CancelledError):
            await anext(result)

    # Verify the monitoring context recorded the stop reason
    assert mock_monitoring_context.workflow_stop_reason == stop_reason
    # Verify the workflow task was cancelled with the correct message.
    # The first cancel() call comes from receive_events processing the stopWorkflow
    # event; subsequent calls (e.g. "Client-side streaming has been closed.") are
    # irrelevant to this assertion.
    assert cancel_calls[0] == expected_cancel_msg, (
        f"Expected first cancel({expected_cancel_msg!r}), got {cancel_calls}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "err_str,should_log",
    [
        (AIO_CANCEL_STOP_WORKFLOW_REQUEST, False),
        (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST, False),
        ("some unexpected error", True),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.log_exception")
async def test_execute_workflow_base_exception_logging(
    mock_log_exception,
    mock_resolve_flow,
    mock_abstract_workflow_class,
    err_str,
    should_log,
    start_request_iterator,
    mock_context,
    servicer,
):
    """Test that BaseException handler only logs when the error is not a stop-workflow signal.

    AIO_CANCEL_STOP_WORKFLOW_REQUEST and AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST in the error string must suppress
    log_exception; any other error must trigger it.
    """
    mock_workflow = mock_abstract_workflow_class.return_value
    mock_workflow.is_done = False
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.last_gitlab_status = "running"
    # Raise a non-CancelledError BaseException so the BaseException branch is hit
    mock_workflow.get_from_outbox = AsyncMock(side_effect=RuntimeError(err_str))
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_abstract_workflow_class)

    result = servicer.ExecuteWorkflow(
        start_request_iterator,
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    with pytest.raises(StopAsyncIteration):
        await anext(result)

    mock_context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)

    if should_log:
        # log_exception called once from the BaseException handler
        assert any(
            isinstance(c[0][0], RuntimeError) for c in mock_log_exception.call_args_list
        )
    else:
        # log_exception must NOT be called from the BaseException handler
        # (it may still be called from abort_workflow's inner wait_for, but
        # the RuntimeError itself must not be logged)
        for c in mock_log_exception.call_args_list:
            assert not isinstance(c[0][0], RuntimeError)


@pytest.fixture(name="flow_enabled")
def flow_enabled_fixture():
    """For restricted-model tests whose callers are neither GitLab.com nor on the flow allowlist."""
    with (
        patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": "true"}),
        patch("duo_workflow_service.server.is_flow_enabled", return_value=True),
    ):
        yield


GITLAB_COM_INSTANCE_UID = "0f8f7c6e-2b1a-4c3d-9e8f-1a2b3c4d5e6f"
RESTRICTED_MODEL_ENV = {
    "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
    "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": "https://gitlab.com",
    "DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS": GITLAB_COM_INSTANCE_UID,
}


def _instance_user(
    issuer: str = "https://gitlab.com",
    realm: str = "saas",
    subject: str = GITLAB_COM_INSTANCE_UID,
    extra: dict | None = None,
) -> CloudConnectorUser:
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            gitlab_realm=realm,
            subject=subject,
            extra=extra or {},
        ),
    )


@pytest.fixture(name="clear_instance_uid_cache")
def clear_instance_uid_cache_fixture():
    _restricted_flow_instance_uids.cache_clear()
    yield
    _restricted_flow_instance_uids.cache_clear()


@pytest.mark.usefixtures("clear_instance_uid_cache")
@pytest.mark.parametrize(
    ("allowlist", "subject", "expected"),
    [
        pytest.param(GITLAB_COM_INSTANCE_UID.upper(), None, True, id="upper-allowlist"),
        pytest.param(None, GITLAB_COM_INSTANCE_UID.upper(), True, id="upper-subject"),
        pytest.param(
            f" other, {GITLAB_COM_INSTANCE_UID}\t,", None, True, id="whitespace"
        ),
        pytest.param("not-a-uuid", "not-a-uuid", False, id="invalid-entry"),
        pytest.param(",  ,", None, False, id="only-separators"),
    ],
)
def test_is_gitlab_com_instance_token_normalises_uids(allowlist, subject, expected):
    env = {**RESTRICTED_MODEL_ENV}
    if allowlist is not None:
        env["DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS"] = allowlist
    user = _instance_user(subject=subject or GITLAB_COM_INSTANCE_UID)
    with patch.dict(os.environ, env):
        assert _is_gitlab_com_instance_token(user) is expected


@pytest.mark.usefixtures("clear_instance_uid_cache")
def test_invalid_instance_uid_warning_omits_value():
    with capture_logs() as cap_logs:
        uids = _restricted_flow_instance_uids(f"secret-ish,{GITLAB_COM_INSTANCE_UID}")

    assert uids == {GITLAB_COM_INSTANCE_UID}
    assert [log["dropped"] for log in cap_logs] == [1]
    assert "secret-ish" not in str(cap_logs)


@pytest.mark.usefixtures("clear_instance_uid_cache")
@pytest.mark.parametrize(
    ("restricted", "allowlist", "should_warn"),
    [
        pytest.param(True, "", True, id="restricted-unset"),
        pytest.param(True, "not-a-uuid", True, id="restricted-invalid-only"),
        pytest.param(True, GITLAB_COM_INSTANCE_UID, False, id="restricted-set"),
        pytest.param(False, "", False, id="unrestricted"),
    ],
)
def test_warn_if_restricted_flows_lack_instance_uids(
    restricted, allowlist, should_warn
):
    flows = frozenset({"bl_security"} if restricted else ())
    env = {"DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS": allowlist}
    with (
        patch.dict(os.environ, env),
        patch("duo_workflow_service.server.ModelSelectionConfig") as mock_config,
        capture_logs() as cap_logs,
    ):
        mock_config.instance.return_value.all_restricted_flows.return_value = flows
        warn_if_restricted_flows_lack_instance_uids()

    warnings = [
        log
        for log in cap_logs
        if log["event"].startswith("Restricted models are configured")
    ]
    if should_warn:
        assert warnings == [
            {
                "event": "Restricted models are configured but the instance UUID allowlist is empty",
                "log_level": "warning",
                "env_var": "DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS",
                "restricted_flows": ["bl_security"],
            }
        ]
    else:
        assert not warnings
    assert GITLAB_COM_INSTANCE_UID not in str(cap_logs)


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_binds_restricted_flow_for_gitlab_com(
    mock_token_authority, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user())

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["flow_config_id"] == "bl_security"
    assert extra_claims["restricted_flow_verified"] is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_does_not_verify_unrestricted_flow_with_saas_header(
    mock_token_authority, mock_context
):
    """A header-chosen SaaS realm on an unrestricted flow never yields the verified claim."""
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user(subject="other-uid"))
    mock_context.invocation_metadata.return_value = [("x-gitlab-realm", "saas")]

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="developer"), mock_context
    )

    assert mock_token_authority.return_value.encode.call_args.args[1] == "saas"
    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert "restricted_flow_verified" not in extra_claims


BILLING_SUBJECT_CLAIMS = {
    "gitlab_billing_subject_id": 88,
    "gitlab_billing_subject_global_user_id": "global-88",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected_copied"),
    [
        pytest.param(
            _instance_user(extra=BILLING_SUBJECT_CLAIMS), True, id="gitlab-com"
        ),
        pytest.param(
            _instance_user(
                issuer="https://customers.gitlab.com",
                realm="self-managed",
                extra=BILLING_SUBJECT_CLAIMS,
            ),
            False,
            id="customers-dot",
        ),
        pytest.param(
            _instance_user(
                issuer="https://self-managed.example.com",
                extra=BILLING_SUBJECT_CLAIMS,
            ),
            False,
            id="other-issuer-with-saas-realm",
        ),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
async def test_generate_token_copies_billing_subject_claims_only_for_gitlab_com(
    mock_token_authority, mock_context, caller, expected_copied
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(caller)
    mock_context.invocation_metadata.return_value = [("x-gitlab-realm", "saas")]

    with patch.dict(os.environ, RESTRICTED_MODEL_ENV):
        await DuoWorkflowService().GenerateToken(
            contract_pb2.GenerateTokenRequest(), mock_context
        )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    for claim, value in BILLING_SUBJECT_CLAIMS.items():
        assert extra_claims.get(claim) == (value if expected_copied else None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@pytest.mark.usefixtures("fake_restricted_model")
@pytest.mark.parametrize(
    ("caller", "env"),
    [
        pytest.param(
            _instance_user(issuer="https://customers.gitlab.com"),
            {},
            id="customers-dot-issuer",
        ),
        pytest.param(
            _instance_user(issuer="https://self-managed.example.com"),
            {},
            id="other-issuer",
        ),
        pytest.param(_instance_user(realm="self-managed"), {}, id="self-managed"),
        pytest.param(_instance_user(realm=""), {}, id="missing-realm-claim"),
        pytest.param(_instance_user(subject="other-uid"), {}, id="other-instance"),
        pytest.param(
            _instance_user(),
            {"DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS": ""},
            id="empty-allowlist",
        ),
        pytest.param(
            CloudConnectorUser(authenticated=True, is_debug=True), {}, id="debug"
        ),
        pytest.param(
            CloudConnectorUser(
                authenticated=True, is_debug=True, claims=_instance_user().claims
            ),
            {},
            id="debug-with-gitlab-com-claims",
        ),
    ],
)
@pytest.mark.parametrize("header_realm", ["saas", "self-managed"])
@patch("duo_workflow_service.server.TokenAuthority")
async def test_generate_token_binds_restricted_flow_unverified_for_other_callers(
    mock_token_authority, mock_context, caller, env, header_realm
):
    """Self-managed, Dedicated and every other caller get a flow token that unlocks no restricted model.

    The realm comes from the header as for any other flow, so a forged SaaS header yields a SaaS-realm token, still
    without the restricted_flow_verified claim.
    """
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(caller)
    mock_context.invocation_metadata.return_value = [("x-gitlab-realm", header_realm)]

    with patch.dict(os.environ, {**RESTRICTED_MODEL_ENV, **env}):
        await DuoWorkflowService().GenerateToken(
            contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"),
            mock_context,
        )

    mock_context.abort.assert_not_called()
    encode = mock_token_authority.return_value.encode.call_args
    assert encode.args[1] == header_realm
    assert encode.kwargs["extra_claims"]["flow_config_id"] == "bl_security"
    assert "restricted_flow_verified" not in encode.kwargs["extra_claims"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_instance_user(), id="gitlab-com"),
        pytest.param(
            _instance_user(issuer="https://customers.gitlab.com"),
            id="customers-dot-issuer",
        ),
        pytest.param(_instance_user(realm="self-managed"), id="self-managed"),
        pytest.param(_instance_user(subject="other-uid"), id="other-instance"),
        pytest.param(CloudConnectorUser(authenticated=True, is_debug=True), id="debug"),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_keeps_binding_unrestricted_flows_for_any_caller(
    mock_token_authority, mock_context, caller
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(caller)

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="developer"), mock_context
    )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["flow_config_id"] == "developer"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_refuses_restricted_flow_for_token_bound_to_other_flow(
    mock_token_authority, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user(extra={"flow_config_id": "developer"}))

    with pytest.raises(grpc.RpcError):
        await DuoWorkflowService().GenerateToken(
            contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"),
            mock_context,
        )

    mock_context.abort.assert_called_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Caller token is not authorized for flow 'bl_security'",
    )
    mock_token_authority.return_value.encode.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_binds_restricted_flow_for_token_bound_to_same_flow(
    mock_token_authority, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user(extra={"flow_config_id": "bl_security"}))

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    mock_context.abort.assert_not_called()
    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["flow_config_id"] == "bl_security"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@pytest.mark.parametrize(
    ("flow_config_id", "header_realm", "expected_realm"),
    [
        pytest.param("bl_security", "self-managed", "saas", id="restricted-flow"),
        pytest.param("developer", "self-managed", "self-managed", id="other-flow"),
        pytest.param("", "self-managed", "self-managed", id="no-flow"),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_generate_token_takes_realm_from_claim_only_for_restricted_flows(
    mock_token_authority, mock_context, flow_config_id, header_realm, expected_realm
):
    """Restricted flows bind the verified SaaS realm claim; other flows keep the header realm."""
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user())
    mock_context.invocation_metadata.return_value = [("x-gitlab-realm", header_realm)]

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id=flow_config_id), mock_context
    )

    assert mock_token_authority.return_value.encode.call_args.args[1] == (
        expected_realm
    )


@pytest.fixture(name="restricted_model_metadata")
def restricted_model_metadata_fixture(fake_restricted_model):
    metadata = ModelMetadata(
        provider="gitlab",
        name=fake_restricted_model.gitlab_identifier,
        llm_definition=fake_restricted_model,
    )
    by_tag_token = current_model_metadata_with_size_context.set(
        ModelMetadataByTag(default=metadata)
    )
    default_token = current_model_metadata_context.set(metadata)
    yield metadata
    current_model_metadata_context.reset(default_token)
    current_model_metadata_with_size_context.reset(by_tag_token)


# Signed claims whose flow_config_id is absent or not a usable flow id.
MALFORMED_FLOW_CLAIMS = [
    ("flow-claim-missing", {"workflow_id": "123"}),
    ("flow-claim-empty", {"flow_config_id": ""}),
    ("flow-claim-not-a-string", {"flow_config_id": ["bl_security"]}),
]


def _workflow_token_user(
    flow_config_id: str | None = "bl_security",
    realm: str = "saas",
    is_debug: bool = False,
    issuer: str = "gitlab-duo-workflow-service",
    extra: dict | None = None,
    subject: str = "",
    restricted_flow_verified: bool = True,
) -> CloudConnectorUser:
    if extra is None:
        extra = {"flow_config_id": flow_config_id} if flow_config_id else {}
        if flow_config_id and restricted_flow_verified:
            extra["restricted_flow_verified"] = True
    return CloudConnectorUser(
        authenticated=True,
        is_debug=is_debug,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            gitlab_realm=realm,
            subject=subject,
            extra=extra,
        ),
    )


async def _execute_registry_flow(
    flow_config_id: str,
    mock_context,
    mock_resolve_flow,
    mock_workflow_class,
    on_build=None,
    **start_request_fields,
) -> list:
    """Run ExecuteWorkflow for a registry flow and return the restricted access seen by the workflow."""
    seen: list = []
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    mock_workflow = MagicMock()
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )

    def build_workflow(**_kwargs):
        seen.append(restricted_access_ctx.get())
        if on_build:
            on_build()
        return mock_workflow

    mock_workflow_class.side_effect = build_workflow
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_workflow_class)

    async def request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                flowConfigId=flow_config_id,
                flowConfigSchemaVersion="v1",
                flowVersion="1.0.0",
                goal="test goal",
                **start_request_fields,
            )
        )

    result = DuoWorkflowService().ExecuteWorkflow(
        request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)
    return seen


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_allows_restricted_model_for_authorized_flow(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    current_user.set(_workflow_token_user())

    seen = await _execute_registry_flow(
        "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
    )

    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@pytest.mark.usefixtures("restricted_model_metadata")
@pytest.mark.parametrize(
    ("user", "flow_config_id"),
    [
        pytest.param(
            _workflow_token_user(flow_config_id=None), "bl_security", id="no-claim"
        ),
        pytest.param(
            _workflow_token_user(flow_config_id="developer"),
            "developer",
            id="other-flow",
        ),
        pytest.param(
            _workflow_token_user(realm="self-managed"),
            "bl_security",
            id="self-managed",
        ),
        pytest.param(
            _workflow_token_user(realm=""), "bl_security", id="missing-realm-claim"
        ),
        pytest.param(
            _workflow_token_user(is_debug=True), "bl_security", id="debug-user"
        ),
        pytest.param(
            CloudConnectorUser(authenticated=True, is_debug=True),
            "bl_security",
            id="debug-user-without-claims",
        ),
        pytest.param(
            _workflow_token_user(issuer="https://gitlab.com"),
            "bl_security",
            id="not-issued-by-dws",
        ),
        pytest.param(
            _workflow_token_user(flow_config_id=None, subject=GITLAB_COM_INSTANCE_UID),
            "bl_security",
            id="dws-token-with-gitlab-com-subject-no-claim",
        ),
        pytest.param(
            _workflow_token_user(restricted_flow_verified=False),
            "bl_security",
            id="dws-token-without-verified-claim",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_restricted_model(
    mock_resolve_flow, mock_context, user, flow_config_id
):
    current_user.set(user)

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            flow_config_id, mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_replayed_restricted_model_header(
    mock_resolve_flow, mock_context
):
    """A stickiness replay header naming a restricted model is gated like any other request."""
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps({"provider": "gitlab", "name": "fake_restricted_model"}),
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)
    assert (
        current_model_metadata_context.get().llm_definition.gitlab_identifier
        == "fake_restricted_model"
    )

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "developer", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled", "cloud_gateway")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_logs_the_client_feature_of_the_flow(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps(
                {
                    "provider": "gitlab",
                    "identifier": "claude_sonnet_5_5_vertex",
                    "feature_setting": "duo_agent_platform_agentic_chat",
                }
            ),
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)

    with capture_logs() as logs:
        await _execute_registry_flow(
            "developer", mock_context, mock_resolve_flow, mock_workflow_class
        )

    [entry] = [entry for entry in logs if entry["event"] == "Flow model feature"]
    assert entry["client_feature_setting"] == "duo_agent_platform_agentic_chat"
    assert entry["served_identifier"] == "claude_sonnet_5_5_vertex"
    assert entry["flow"] == "developer/v1"
    assert entry["client_flow"] is False
    assert entry["flow_features"] == [
        "duo_developer",
        "duo_agent_platform_agentic_chat",
        "duo_agent_platform",
    ]
    assert entry["flow_check"] == "unchanged"


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloud_gateway")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_logs_an_inline_flow_as_a_client_flow(
    mock_resolve_flow, mock_workflow_class, mock_context, simple_flow_config
):
    """An inline flow can have any name, so it gets the client flow features, not the entry of its name."""
    flow_config = struct_pb2.Struct()
    flow_config.update(simple_flow_config)
    current_user.set(
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["duo_agent_platform"],
                extra={"flow_config_digest": _flow_config_digest(flow_config)},
            ),
        )
    )
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps({"provider": "gitlab", "feature_setting": "duo_developer"}),
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)

    mock_workflow = mock_workflow_class.return_value
    mock_workflow.is_done = True
    mock_workflow.run = AsyncMock()
    mock_workflow.cleanup = AsyncMock()
    mock_workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(factory=mock_workflow_class)

    async def request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123",
                # The name of a shipped flow, which an inline flow must not get the entry of.
                workflowDefinition="developer/v1",
                flowConfig=simple_flow_config,
                flowConfigSchemaVersion="v1",
            )
        )

    with capture_logs() as logs:
        result = DuoWorkflowService().ExecuteWorkflow(
            request_iterator(),
            mock_context,
            internal_event_client=create_mock_internal_event_client(),
        )
        with pytest.raises(StopAsyncIteration):
            await anext(result)

    [entry] = [entry for entry in logs if entry["event"] == "Flow model feature"]
    assert entry["flow"] == "developer/v1"
    assert entry["client_flow"] is True
    assert entry["flow_features"] == list(CLIENT_FLOW_FEATURES)
    assert entry["flow_check"] == "feature_default"


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_checkpoint_resume_on_restricted_model(
    mock_resolve_flow, mock_context, fake_restricted_model
):
    """Resuming from a checkpoint saved on a restricted model is gated like a new run.

    The model metadata is the exact JSON the checkpointer persists, replayed through the real interceptor.
    """
    http_client = AsyncMock()
    http_client.apost.return_value = GitLabHttpResponse(status_code=200, body={})
    http_client.apatch.return_value = GitLabHttpResponse(status_code=200, body={})
    checkpointer = GitLabWorkflow(
        http_client,
        "123",
        MagicMock(),
        {
            "incremental_checkpoints_enabled": False,
            "archived": False,
            "workflow_status": "created",
            "first_checkpoint": None,
        },
        internal_event_client=MagicMock(),
        billing_event_service=MagicMock(),
    )
    # The run that saved the checkpoint was admitted, as `AbstractWorkflow` admits it before the graph runs.
    await checkpointer.__aenter__()
    await checkpointer.admit()
    token = current_model_metadata_context.set(
        ModelMetadata(
            provider="gitlab",
            name=fake_restricted_model.gitlab_identifier,
            llm_definition=fake_restricted_model,
        )
    )
    try:
        await checkpointer.aput(
            {"configurable": {}}, empty_checkpoint(), CheckpointMetadata(), {}
        )
    finally:
        current_model_metadata_context.reset(token)
    saved = json.loads(http_client.apost.call_args.kwargs["body"])

    current_user.set(_workflow_token_user(flow_config_id=None))
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            saved["model_metadata_json"],
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)
    assert (
        current_model_metadata_context.get().llm_definition.gitlab_identifier
        == fake_restricted_model.gitlab_identifier
    )

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "bl_security",
            mock_context,
            mock_resolve_flow,
            MagicMock(),
            resume_checkpoint_ts="checkpoint-1",
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )
    mock_resolve_flow.assert_not_called()


async def _run_registry_flow_with_model_header(
    flow_config_id: str, raw: dict, mock_context, mock_resolve_flow, mock_workflow_class
) -> list[str]:
    """Run a registry flow for a direct caller that sends `raw` as model metadata, and return the models it gets."""
    current_user.set(_workflow_token_user(flow_config_id=None))
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps(raw),
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)
    served: list[str] = []

    def record_model() -> None:
        metadata = current_model_metadata_context.get()
        assert metadata is not None
        served.append(metadata.llm_definition.gitlab_identifier)

    await _execute_registry_flow(
        flow_config_id,
        mock_context,
        mock_resolve_flow,
        mock_workflow_class,
        on_build=record_model,
    )

    return served


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_runs_a_flat_rate_flow_on_its_feature_models(
    mock_resolve_flow, mock_workflow_class, mock_context, monkeypatch
):
    """A direct caller cannot run a model at the flat Code Review rate that the review feature does not allow."""
    monkeypatch.setattr(get_config().custom_models, "enabled", False)

    served = await _run_registry_flow_with_model_header(
        "code_review",
        {"provider": "gitlab", "identifier": "claude_fable_5"},
        mock_context,
        mock_resolve_flow,
        mock_workflow_class,
    )

    mock_context.abort.assert_not_called()
    review = ModelSelectionConfig.instance().get_unit_primitive_config_map()[
        "review_merge_request_dap"
    ]
    assert len(served) == 1
    assert served[0] in review.default_model_identifiers


@pytest.mark.asyncio
@patch("duo_workflow_service.server.log")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_records_the_model_of_a_flat_rate_flow_that_runs(
    mock_resolve_flow, mock_workflow_class, mock_log, mock_context, monkeypatch
):
    """The monitoring context gets the model that runs after the flat-rate check, not the requested model.

    The "Starting workflow" line gets it too.
    """
    monkeypatch.setattr(get_config().custom_models, "enabled", False)
    current_user.set(_workflow_token_user(flow_config_id=None))
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps({"provider": "gitlab", "identifier": "claude_fable_5"}),
        )
    ]
    await ModelMetadataInterceptor().intercept_service(AsyncMock(), details)
    seen: list[tuple[str, Optional[str]]] = []
    logged_at_start: list[Optional[str]] = []

    def record_start_log(message: str, *_args, **_kwargs) -> None:
        if message.startswith("Starting workflow"):
            logged_at_start.append(current_monitoring_context.get().model_identifier)

    mock_log.info.side_effect = record_start_log

    def record_model() -> None:
        metadata = current_model_metadata_context.get()
        assert metadata is not None
        seen.append(
            (
                metadata.llm_definition.gitlab_identifier,
                current_monitoring_context.get().model_identifier,
            )
        )

    await _execute_registry_flow(
        "code_review",
        mock_context,
        mock_resolve_flow,
        mock_workflow_class,
        on_build=record_model,
    )

    [(served, recorded)] = seen
    assert served != "claude_fable_5"
    assert recorded == served
    assert logged_at_start == [served]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_a_flat_rate_flow_whose_models_the_boundary_blocks_is_refused_before_it_runs(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    """The flat-rate check's refusal fails the run with its sentence and drops the session, like the tag check.

    Uncaught, it ended the call with an error before the run could tell the person why.
    """
    current_user.set(_workflow_token_user(flow_config_id=None))
    flat_rate_refusal = patch(
        "duo_workflow_service.server.scope_flat_rate_flow_models",
        side_effect=SERVER_BOUNDARY_REFUSAL,
    )

    with flat_rate_refusal, capture_logs() as logs:
        await _execute_registry_flow(
            "code_review", mock_context, mock_resolve_flow, mock_workflow_class
        )

    mock_context.abort.assert_not_called()
    assert [
        {key: value for key, value in entry.items() if key != "log_level"}
        for entry in logs
        if entry["event"] == "Model boundary refused the request"
    ] == [
        {
            "event": "Model boundary refused the request",
            **SERVER_BOUNDARY_REFUSAL.log_fields(),
        }
    ]


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_keeps_the_client_model_for_a_flow_billed_per_operation(
    mock_resolve_flow, mock_workflow_class, mock_context, monkeypatch
):
    monkeypatch.setattr(get_config().custom_models, "enabled", False)

    served = await _run_registry_flow_with_model_header(
        "developer",
        {"provider": "gitlab", "identifier": "claude_fable_5"},
        mock_context,
        mock_resolve_flow,
        mock_workflow_class,
    )

    mock_context.abort.assert_not_called()
    assert served == ["claude_fable_5"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_other_flow_runs_without_restricted_access(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    """Requests on ordinary models run unchanged; the claim names a flow no restricted model allows."""
    current_user.set(_workflow_token_user(flow_config_id="developer"))

    seen = await _execute_registry_flow(
        "developer", mock_context, mock_resolve_flow, mock_workflow_class
    )

    mock_context.abort.assert_not_called()
    assert seen == ["developer"]


@pytest.fixture(name="paid_model_metadata")
def paid_model_metadata_fixture():
    llm_definition = ModelSelectionConfig.instance().get_model("claude_opus_5_5")
    metadata = ModelMetadata(
        provider="gitlab",
        name=llm_definition.gitlab_identifier,
        llm_definition=llm_definition,
    )
    by_tag_token = current_model_metadata_with_size_context.set(
        ModelMetadataByTag(default=metadata)
    )
    default_token = current_model_metadata_context.set(metadata)
    yield metadata
    current_model_metadata_context.reset(default_token)
    current_model_metadata_with_size_context.reset(by_tag_token)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled", "paid_model_metadata")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_denies_paid_credit_model_at_start(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    monkeypatch,
):
    monkeypatch.setattr(
        get_config().model_selection, "paid_credit_models_gate_mode", "enforce"
    )
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    token = paid_credit_models_allowed_ctx.set(False)
    try:
        with pytest.raises(grpc.RpcError):
            await _execute_registry_flow(
                "developer", mock_context, mock_resolve_flow, mock_workflow_class
            )
    finally:
        paid_credit_models_allowed_ctx.reset(token)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Model requires purchased GitLab Credits",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled", "paid_model_metadata")
@pytest.mark.parametrize(
    ("claim", "mode"),
    [
        pytest.param(False, "log", id="trial-log"),
        pytest.param(True, "enforce", id="paid-credits"),
        pytest.param(None, "enforce", id="no-claim"),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_allows_paid_credit_model_at_start(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    monkeypatch,
    claim,
    mode,
):
    monkeypatch.setattr(
        get_config().model_selection, "paid_credit_models_gate_mode", mode
    )
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    token = paid_credit_models_allowed_ctx.set(claim)
    try:
        await _execute_registry_flow(
            "developer", mock_context, mock_resolve_flow, mock_workflow_class
        )
    finally:
        paid_credit_models_allowed_ctx.reset(token)

    mock_context.abort.assert_not_called()


async def _mint_flow_token(
    mock_context, issuer: str, realm: str, header_realm: str
) -> None:
    """Mint a bl_security flow token through GenerateToken and make it the current user.

    The caller's instance token has the given issuer and realm claims, and header_realm is the request's realm header.
    Both tokens go through real JWT encode/decode.
    """
    provider = CompositeProvider(
        [LocalAuthProvider(structlog, TEST_PRIVATE_KEY, TEST_PUBLIC_KEY)], structlog
    )
    incoming_token = _token_issued_by(
        issuer,
        GITLAB_COM_INSTANCE_UID,
        realm,
        CloudConnectorUser(authenticated=True, claims=UserClaims()),
        "1234",
        ["duo_agent_platform"],
    )
    current_user.set(provider.authenticate(incoming_token))
    mock_context.invocation_metadata.return_value = [
        ("x-gitlab-global-user-id", "user-1"),
        ("x-gitlab-realm", header_realm),
    ]
    response = await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )
    mock_context.abort.assert_not_called()
    current_user.set(provider.authenticate(response.token))
    mock_context.invocation_metadata.return_value = []


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@pytest.mark.usefixtures("restricted_model_metadata")
@pytest.mark.parametrize(
    ("incoming_issuer", "incoming_realm", "allowed"),
    [
        ("https://gitlab.com", "saas", True),
        ("https://gitlab.com", "self-managed", False),
        ("https://customers.gitlab.com", "saas", False),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(
    os.environ,
    {
        **RESTRICTED_MODEL_ENV,
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_restricted_model_end_to_end_through_minted_token(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    incoming_issuer,
    incoming_realm,
    allowed,
):
    """GenerateToken mints the token ExecuteWorkflow authorizes, via real JWT encode/decode."""
    await _mint_flow_token(mock_context, incoming_issuer, incoming_realm, "saas")

    if not allowed:
        with pytest.raises(grpc.RpcError):
            await _execute_registry_flow(
                "bl_security", mock_context, mock_resolve_flow, MagicMock()
            )
        mock_context.abort.assert_awaited_once_with(
            grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
        )
        mock_resolve_flow.assert_not_called()
        return

    seen = await _execute_registry_flow(
        "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
    )
    assert seen == ["bl_security"]


# Callers whose minted bl_security token lacks the restricted_flow_verified claim.
UNVERIFIED_CALLERS = pytest.mark.parametrize(
    ("incoming_issuer", "incoming_realm", "header_realm"),
    [
        pytest.param(
            "https://gitlab.com", "self-managed", "self-managed", id="self-managed"
        ),
        pytest.param(
            "https://gitlab.com", "self-managed", "saas", id="forged-saas-header"
        ),
        pytest.param("https://customers.gitlab.com", "saas", "saas", id="dedicated"),
    ],
)


@contextmanager
def _models_in_context(default: ModelMetadata, by_tag: dict[str, TypeModelMetadata]):
    """Set the request's default model and tagged models for the duration of the block."""
    by_tag_token = current_model_metadata_with_size_context.set(
        ModelMetadataByTag(default=default, by_tag=by_tag)
    )
    default_token = current_model_metadata_context.set(default)
    try:
        yield
    finally:
        current_model_metadata_context.reset(default_token)
        current_model_metadata_with_size_context.reset(by_tag_token)


def _gitlab_model(name: str, llm_definition: LLMDefinition) -> ModelMetadata:
    return ModelMetadata(provider="gitlab", name=name, llm_definition=llm_definition)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@UNVERIFIED_CALLERS
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(
    os.environ,
    {
        **RESTRICTED_MODEL_ENV,
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_unverified_restricted_flow_token_runs_only_unrestricted_models(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    fake_restricted_model,
    llm_definition,
    model_factory,
    incoming_issuer,
    incoming_realm,
    header_realm,
):
    """A non-GitLab.com caller runs the restricted flow when all its models are unrestricted.

    The token is minted by GenerateToken and authenticated through real JWT encode/decode. Prompt construction still
    denies the restricted model to this token.
    """
    await _mint_flow_token(mock_context, incoming_issuer, incoming_realm, header_realm)
    restricted = _gitlab_model(
        fake_restricted_model.gitlab_identifier, fake_restricted_model
    )
    built: dict = {}

    def build_prompts():
        for key, metadata in (
            ("default", get_model_metadata()),
            ("large", get_model_metadata("large")),
            ("restricted", restricted),
        ):
            config = PromptConfig(
                name="test_prompt",
                model=ModelConfig(params=BaseModelParams(model=None)),
                unit_primitive=GitLabUnitPrimitive.DUO_AGENT_PLATFORM,
                prompt_template={"system": "Hi", "user": "{{content}}"},
            )
            try:
                built[key] = Prompt(
                    ModelClassProvider.LITE_LLM, model_factory, config, metadata
                )
            except RestrictedModelAccessError as e:
                built[key] = e

    with _models_in_context(
        _gitlab_model("default_model", llm_definition),
        {"large": _gitlab_model("large_model", llm_definition)},
    ):
        seen = await _execute_registry_flow(
            "bl_security",
            mock_context,
            mock_resolve_flow,
            mock_workflow_class,
            on_build=build_prompts,
        )

    mock_context.abort.assert_not_called()
    assert seen == [None]
    assert isinstance(built["default"], Prompt)
    assert isinstance(built["large"], Prompt)
    assert isinstance(built["restricted"], RestrictedModelAccessError)


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@UNVERIFIED_CALLERS
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(
    os.environ,
    {
        **RESTRICTED_MODEL_ENV,
        "DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY": TEST_PRIVATE_KEY,
    },
)
async def test_unverified_restricted_flow_token_tagged_restricted_model_falls_back_to_default(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    fake_restricted_model,
    llm_definition,
    incoming_issuer,
    incoming_realm,
    header_realm,
):
    """A restricted model behind a tag is replaced by the default model for that tag, and the run starts."""
    await _mint_flow_token(mock_context, incoming_issuer, incoming_realm, header_realm)
    default = _gitlab_model("default_model", llm_definition)
    resolved: dict = {}

    with _models_in_context(
        default,
        {
            "large": _gitlab_model(
                fake_restricted_model.gitlab_identifier, fake_restricted_model
            )
        },
    ):
        with capture_logs() as cap_logs:
            seen = await _execute_registry_flow(
                "bl_security",
                mock_context,
                mock_resolve_flow,
                mock_workflow_class,
                on_build=lambda: resolved.update(large=get_model_metadata("large")),
            )

    mock_context.abort.assert_not_called()
    assert seen == [None]
    assert resolved["large"] is default
    fallback = next(
        e
        for e in cap_logs
        if e["event"] == "Restricted tagged model falls back to the default model"
    )
    assert fallback["log_level"] == "warning"
    assert fallback["flow_config_id"] is None
    assert fallback["tag"] == "large"
    assert fallback["model"] == fake_restricted_model.gitlab_identifier
    assert "feature_setting" in fallback


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_restricted_default_denied_even_when_tags_fall_back(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    fake_restricted_model,
):
    """Tag fallback never applies to the default model: a restricted default still refuses the run.

    A refused run logs no tag fallback.
    """
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    restricted = _gitlab_model(
        fake_restricted_model.gitlab_identifier, fake_restricted_model
    )

    with _models_in_context(restricted, {"large": restricted}):
        with capture_logs() as cap_logs, pytest.raises(grpc.RpcError):
            await _execute_registry_flow(
                "developer", mock_context, mock_resolve_flow, mock_workflow_class
            )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )
    mock_resolve_flow.assert_not_called()
    mock_workflow_class.assert_not_called()
    events = [e["event"] for e in cap_logs]
    assert "Restricted model denied at workflow start" in events
    assert "Restricted tagged model falls back to the default model" not in events


@pytest.mark.asyncio
@patch(
    "duo_workflow_service.server._restricted_access_flow", return_value="bl_security"
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_start_check_uses_authorized_flow_for_tagged_models(
    mock_resolve_flow,
    mock_workflow_class,
    mock_restricted_access_flow,
    mock_context,
    fake_restricted_model,
    llm_definition,
):
    """The start check allows a tagged restricted model for the flow ExecuteWorkflow authorized.

    The token has no restricted_flow_verified claim, so only the authorized flow can allow the model, not the claims.
    """
    current_user.set(_workflow_token_user(restricted_flow_verified=False))
    restricted = _gitlab_model(
        fake_restricted_model.gitlab_identifier, fake_restricted_model
    )
    resolved: dict = {}

    with _models_in_context(
        _gitlab_model("default_model", llm_definition), {"large": restricted}
    ):
        seen = await _execute_registry_flow(
            "bl_security",
            mock_context,
            mock_resolve_flow,
            mock_workflow_class,
            on_build=lambda: resolved.update(large=get_model_metadata("large")),
        )

    mock_restricted_access_flow.assert_called_once()
    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]
    assert resolved["large"] is restricted


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@pytest.mark.parametrize(
    "extra",
    [extra for _, extra in MALFORMED_FLOW_CLAIMS],
    ids=[i for i, _ in MALFORMED_FLOW_CLAIMS],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_restricted_model_on_malformed_flow_claim(
    mock_resolve_flow, mock_context, extra
):
    """A missing, empty or non-string flow claim never reaches a restricted model.

    The missing claim is denied by the restricted model check; an empty or non-string claim is already refused by the
    flow binding check.
    """
    current_user.set(_workflow_token_user(extra=extra))

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once()
    assert mock_context.abort.await_args.args[0] == grpc.StatusCode.PERMISSION_DENIED
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_restricted_model_denial_logs_string_verified_claim_as_false(
    mock_resolve_flow, mock_context
):
    """The denial log reads the verified claim like access does: only the boolean True counts."""
    extra = {"flow_config_id": "bl_security", "restricted_flow_verified": "true"}
    current_user.set(_workflow_token_user(extra=extra))

    with pytest.raises(grpc.RpcError), capture_logs() as cap_logs:
        await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, MagicMock()
        )

    denied = next(
        e for e in cap_logs if e["event"] == "Restricted model denied at workflow start"
    )
    assert denied["restricted_flow_verified"] is False


@pytest.mark.parametrize(
    "extra",
    [extra for _, extra in MALFORMED_FLOW_CLAIMS],
    ids=[i for i, _ in MALFORMED_FLOW_CLAIMS],
)
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
def test_restricted_access_flow_ignores_malformed_flow_claim(extra):
    assert _restricted_access_flow(_workflow_token_user(extra=extra)) is None


@pytest.mark.parametrize(
    "verified", [None, False, "true"], ids=["missing", "false", "not-a-bool"]
)
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
def test_restricted_access_flow_requires_verified_claim_on_dws_token(verified):
    """A DWS-minted SaaS-realm flow token without restricted_flow_verified is True grants nothing."""
    extra = {"flow_config_id": "bl_security"}
    if verified is not None:
        extra["restricted_flow_verified"] = verified
    assert _restricted_access_flow(_workflow_token_user(extra=extra)) is None


BL_SECURITY_CLAIM = {"flow_config_id": "bl_security"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_allows_restricted_model_for_instance_token_flow_claim(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    """GitLab.com's instance token carrying a flow claim (Workhorse path) is authorized."""
    current_user.set(_instance_user(extra=BL_SECURITY_CLAIM))

    seen = await _execute_registry_flow(
        "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
    )

    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("flow_enabled")
@pytest.mark.usefixtures("restricted_model_metadata")
@pytest.mark.parametrize(
    "user",
    [
        pytest.param(
            _instance_user(subject="other-instance-uid", extra=BL_SECURITY_CLAIM),
            id="subject-not-allowlisted",
        ),
        pytest.param(
            _instance_user(realm="self-managed", extra=BL_SECURITY_CLAIM),
            id="self-managed",
        ),
        pytest.param(
            _instance_user(issuer="https://other.example.com", extra=BL_SECURITY_CLAIM),
            id="other-issuer",
        ),
        pytest.param(_instance_user(), id="no-flow-claim"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_restricted_model_for_instance_token(
    mock_resolve_flow, mock_context, user
):
    current_user.set(user)

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(
    os.environ,
    {
        **RESTRICTED_MODEL_ENV,
        "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": "true",
    },
)
async def test_execute_workflow_open_flow_keeps_restricted_models_denied(
    mock_resolve_flow, mock_context
):
    """Running a listed open flow does not open its restricted models."""
    gitlab_version.set("19.6.0")
    current_user.set(_instance_user(realm="self-managed", extra=BL_SECURITY_CLAIM))

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize("version", ["19.5.6", None, "not-a-version"])
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_open_gated_flow_refused_below_minimum_version(
    mock_resolve_flow, mock_workflow_class, mock_context, version, enforce
):
    """A listed open flow is refused to a Self-Managed instance reporting an old, missing or malformed GitLab
    version."""
    gitlab_version.set(version)
    current_user.set(_instance_user(realm="self-managed"))

    with patch.dict(
        os.environ,
        {
            **RESTRICTED_MODEL_ENV,
            "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": enforce,
        },
    ):
        with pytest.raises(grpc.RpcError):
            await _execute_registry_flow(
                "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
            )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Flow 'bl_security' is not enabled for this instance",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_denies_other_flow_for_instance_token_flow_claim(
    mock_resolve_flow, mock_context
):
    """The instance token's flow claim binds the requested flow, as for minted tokens."""
    current_user.set(_instance_user(extra=BL_SECURITY_CLAIM))

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "developer", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED,
        "Workflow token is not authorized for the requested flow",
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [extra for _, extra in MALFORMED_FLOW_CLAIMS],
    ids=[i for i, _ in MALFORMED_FLOW_CLAIMS],
)
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
def test_restricted_access_flow_ignores_malformed_instance_token_flow_claim(extra):
    assert _restricted_access_flow(_instance_user(extra=extra)) is None


@pytest.mark.asyncio
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, RESTRICTED_MODEL_ENV)
async def test_execute_workflow_restricted_tag_model_falls_back_for_another_flow(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    fake_restricted_model,
    llm_definition,
):
    """A restricted model reachable only through a tag is replaced by the default model for another flow."""
    current_user.set(_workflow_token_user(flow_config_id="developer"))
    default = _gitlab_model("default_model", llm_definition)
    resolved: dict = {}

    with _models_in_context(
        default,
        {
            "large": _gitlab_model(
                fake_restricted_model.gitlab_identifier, fake_restricted_model
            ),
            "small": default,
        },
    ):
        with capture_logs() as cap_logs:
            seen = await _execute_registry_flow(
                "developer",
                mock_context,
                mock_resolve_flow,
                mock_workflow_class,
                on_build=lambda: resolved.update(
                    large=get_model_metadata("large"),
                    tags=set(current_model_metadata_with_size_context.get().by_tag),
                ),
            )

    mock_context.abort.assert_not_called()
    assert seen == ["developer"]
    assert resolved["large"] is default
    assert resolved["tags"] == {"small"}
    fallback = next(
        e
        for e in cap_logs
        if e["event"] == "Restricted tagged model falls back to the default model"
    )
    assert fallback["log_level"] == "warning"
    assert fallback["flow_config_id"] == "developer"


# Restricted-flow proofs from trusted restricted-flow issuers (named GitLab Dedicated instances).

TENANT_ISSUER = "https://tenant-a.gitlab-dedicated.com"
TENANT_UID = "aaaaaaaa-1111-4111-8111-111111111111"
TENANT_FLOWS_ENV = "DUO_WORKFLOW_AUTH__TRUSTED_RESTRICTED_ISSUERS"
TRUSTED_ISSUER_ENV = {
    **RESTRICTED_MODEL_ENV,
    TENANT_FLOWS_ENV: json.dumps(
        {TENANT_ISSUER: {"uid": TENANT_UID, "flows": ["bl_security"]}}
    ),
}
TENANT_JWK = {
    **jwk.RSAKey(algorithm="RS256", key=TEST_PRIVATE_KEY).public_key().to_dict(),
    "kid": "kid-a",
}


class _TenantKeys:
    """The tenant's key cache, holding one key."""

    def __init__(self, _keys_url):
        pass

    def key_for(self, kid):
        return TENANT_JWK if kid == "kid-a" else None


def _restricted_flow_proof(iss: str = TENANT_ISSUER, **overrides) -> str:
    now = int(datetime.now(timezone.utc).timestamp())
    claims = {
        "iss": iss,
        "sub": TENANT_UID,
        "aud": "gitlab-duo-workflow-service",
        "typ": "restricted_flow_proof",
        "flow_config_id": "bl_security",
        "workflow_id": "123",
        "iat": now,
        "nbf": now,
        "exp": now + 3600,
        "jti": "proof-1",
        **overrides,
    }
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(
        claims, TEST_PRIVATE_KEY, algorithm="RS256", headers={"kid": "kid-a"}
    )


def _dedicated_user(
    is_debug: bool = False,
    issuer: str = "gitlab-duo-workflow-service",
    instance_uid: Optional[str] = TENANT_UID,
    subject: Optional[str] = None,
) -> CloudConnectorUser:
    """The usual token of a Dedicated instance: by default a workflow token GenerateToken minted without verification.

    Its signed instance ID (lib.jwt.trusted_instance_id) is `instance_uid`, or `subject` for a self-signed token.
    """
    return CloudConnectorUser(
        authenticated=True,
        is_debug=is_debug,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            subject=subject,
            gitlab_realm="self-managed",
            gitlab_instance_uid=instance_uid,
            extra={"flow_config_id": "bl_security", "workflow_id": "123"},
        ),
    )


@pytest.fixture(name="proof_verifier")
def proof_verifier_fixture():
    verifier = TrustedRestrictedIssuerVerifier(_TenantKeys)
    with patch(
        "duo_workflow_service.server._restricted_flow_proof_verifier",
        return_value=verifier,
    ):
        yield verifier


def _with_proof(mock_context, proof, instance_id=TENANT_UID):
    metadata = [("x-gitlab-instance-id", instance_id)]
    if proof is not None:
        metadata.append(("x-gitlab-restricted-flow-proof", proof))
    mock_context.invocation_metadata.return_value = metadata


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata", "proof_verifier")
@pytest.mark.usefixtures("flow_enabled")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
@pytest.mark.parametrize(
    ("user", "instance_id_header"),
    [
        pytest.param(_dedicated_user(), TENANT_UID, id="signed-gitlab-instance-uid"),
        pytest.param(
            _dedicated_user(
                issuer=TENANT_ISSUER, instance_uid=None, subject=TENANT_UID
            ),
            TENANT_UID,
            id="self-signed-sub",
        ),
        pytest.param(
            _dedicated_user(),
            "bbbbbbbb-2222-4222-8222-222222222222",
            id="instance-id-header-not-used",
        ),
    ],
)
async def test_execute_workflow_allows_restricted_model_with_trusted_issuer_proof(
    mock_resolve_flow, mock_workflow_class, mock_context, user, instance_id_header
):
    current_user.set(user)
    _with_proof(mock_context, _restricted_flow_proof(), instance_id_header)

    seen = await _execute_registry_flow(
        "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
    )

    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("proof_verifier")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
async def test_execute_workflow_allows_restricted_tag_model_with_trusted_issuer_proof(
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    fake_restricted_model,
    llm_definition,
):
    """A valid proof grants the restricted model reachable only through a tag, as it does the default model."""
    current_user.set(_dedicated_user())
    _with_proof(mock_context, _restricted_flow_proof())
    resolved: dict = {}

    with _models_in_context(
        _gitlab_model("default_model", llm_definition),
        {
            "large": _gitlab_model(
                fake_restricted_model.gitlab_identifier, fake_restricted_model
            )
        },
    ):
        seen = await _execute_registry_flow(
            "bl_security",
            mock_context,
            mock_resolve_flow,
            mock_workflow_class,
            on_build=lambda: resolved.update(
                tags=set(current_model_metadata_with_size_context.get().by_tag)
            ),
        )

    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]
    assert resolved["tags"] == {"large"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata", "proof_verifier")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
async def test_execute_workflow_denies_restricted_model_with_ignored_proof(
    mock_resolve_flow, mock_context
):
    """An ignored proof leaves the restricted model denied, as without a proof."""
    current_user.set(_dedicated_user())
    _with_proof(mock_context, _restricted_flow_proof(workflow_id="456"))

    with pytest.raises(grpc.RpcError):
        await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, MagicMock()
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, "Model not available for this flow"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model", "proof_verifier")
@pytest.mark.parametrize(
    ("env", "proof", "instance_id", "is_debug"),
    [
        pytest.param({}, None, TENANT_UID, False, id="no-proof"),
        pytest.param(
            {},
            _restricted_flow_proof(iss="https://gitlab.com"),
            TENANT_UID,
            False,
            id="tenant-key-spoofing-gitlab-com",
        ),
        pytest.param(
            {},
            _restricted_flow_proof(iss="https://other.gitlab-dedicated.com"),
            TENANT_UID,
            False,
            id="untrusted-issuer",
        ),
        pytest.param(
            {},
            _restricted_flow_proof(aud="gitlab-ai-gateway"),
            TENANT_UID,
            False,
            id="wrong-aud",
        ),
        pytest.param(
            {},
            _restricted_flow_proof(typ="access_token"),
            TENANT_UID,
            False,
            id="wrong-typ",
        ),
        pytest.param(
            {
                TENANT_FLOWS_ENV: json.dumps(
                    {TENANT_ISSUER: {"uid": TENANT_UID, "flows": ["other_flow"]}}
                )
            },
            _restricted_flow_proof(),
            TENANT_UID,
            False,
            id="flow-not-in-issuer-list",
        ),
        pytest.param(
            {
                TENANT_FLOWS_ENV: json.dumps(
                    {
                        TENANT_ISSUER: {
                            "uid": TENANT_UID,
                            "flows": ["bl_security", "other_flow"],
                        }
                    }
                )
            },
            _restricted_flow_proof(flow_config_id="other_flow"),
            TENANT_UID,
            False,
            id="proof-for-other-flow",
        ),
        pytest.param(
            {},
            _restricted_flow_proof(workflow_id=None),
            TENANT_UID,
            False,
            id="no-workflow-id",
        ),
        pytest.param(
            {},
            _restricted_flow_proof(workflow_id="456"),
            TENANT_UID,
            False,
            id="other-workflow-id",
        ),
        pytest.param(
            {TENANT_FLOWS_ENV: ""},
            _restricted_flow_proof(),
            TENANT_UID,
            False,
            id="issuer-removed",
        ),
        pytest.param({}, _restricted_flow_proof(), TENANT_UID, True, id="debug"),
        pytest.param({}, "not-a-jwt", TENANT_UID, False, id="garbage"),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_ignores_proof_and_runs_without_restricted_access(  # pylint: disable=too-many-arguments
    mock_resolve_flow,
    mock_workflow_class,
    mock_context,
    env,
    proof,
    instance_id,
    is_debug,
):
    """A missing or unusable proof never fails the request: the flow runs on its unrestricted models."""
    current_user.set(_dedicated_user(is_debug=is_debug))
    _with_proof(mock_context, proof, instance_id)

    with patch.dict(os.environ, {**TRUSTED_ISSUER_ENV, **env}):
        seen = await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
        )

    mock_context.abort.assert_not_called()
    assert seen == [None]


OTHER_UID = "bbbbbbbb-2222-4222-8222-222222222222"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_restricted_model", "proof_verifier")
@pytest.mark.parametrize(
    "user",
    [
        pytest.param(
            _dedicated_user(instance_uid=OTHER_UID),
            id="header-matches-signed-instance-id-does-not",
        ),
        pytest.param(
            _dedicated_user(instance_uid=None, subject=TENANT_UID),
            id="dws-issued-token-sub-is-a-user",
        ),
    ],
)
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
async def test_execute_workflow_ignores_proof_not_bound_to_signed_instance_id(
    mock_resolve_flow, mock_workflow_class, mock_context, user
):
    """The proof's issuer must be the instance the signed main token vouches for; the header does not count."""
    current_user.set(user)
    _with_proof(mock_context, _restricted_flow_proof(), TENANT_UID)

    seen = await _execute_registry_flow(
        "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
    )

    mock_context.abort.assert_not_called()
    assert seen == [None]


@pytest.mark.asyncio
@pytest.mark.usefixtures("proof_verifier")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
async def test_proof_grants_nothing_for_non_registry_request(mock_context):
    _with_proof(mock_context, _restricted_flow_proof())
    registry = RegistryFlowRequest(
        config_id="bl_security", schema_version="v1", version="1.0.0"
    )
    legacy = LegacyWorkflowRequest(workflow_definition="software_development")

    assert (
        await _restricted_access_flow_from_proof(
            mock_context, _dedicated_user(), registry, "123"
        )
        == "bl_security"
    )
    assert (
        await _restricted_access_flow_from_proof(
            mock_context, _dedicated_user(), legacy, "123"
        )
        is None
    )


@pytest.mark.asyncio
async def test_proof_is_verified_off_the_event_loop(mock_context, proof_verifier):
    _with_proof(mock_context, "a-proof")
    with patch(
        "duo_workflow_service.server.asyncio.to_thread", AsyncMock(return_value=None)
    ) as to_thread:
        assert not await _restricted_access_flow_from_proof(
            mock_context, _dedicated_user(), None, "123"
        )
    to_thread.assert_awaited_once_with(proof_verifier.verify_proof, "a-proof")


def test_restricted_flow_proof_verifier_is_a_cached_trusted_issuer_verifier():
    _restricted_flow_proof_verifier.cache_clear()
    try:
        verifier = _restricted_flow_proof_verifier()
        assert isinstance(verifier, TrustedRestrictedIssuerVerifier)
        assert _restricted_flow_proof_verifier() is verifier
    finally:
        _restricted_flow_proof_verifier.cache_clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("restricted_model_metadata")
@patch("duo_workflow_service.server.AbstractWorkflow")
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, TRUSTED_ISSUER_ENV)
async def test_execute_workflow_for_gitlab_com_unchanged_with_trusted_issuers(
    mock_resolve_flow, mock_workflow_class, mock_context
):
    """GitLab.com's instance token is authorized as before; a proof header is not even read."""
    verifier = MagicMock()
    current_user.set(_instance_user(extra=BL_SECURITY_CLAIM))
    _with_proof(mock_context, "not-a-jwt")

    with patch(
        "duo_workflow_service.server._restricted_flow_proof_verifier",
        return_value=verifier,
    ):
        seen = await _execute_registry_flow(
            "bl_security", mock_context, mock_resolve_flow, mock_workflow_class
        )

    mock_context.abort.assert_not_called()
    assert seen == ["bl_security"]
    verifier.verify_proof.assert_not_called()


ALLOWED_INSTANCE_UID = "11111111-1111-4111-8111-111111111111"
OTHER_INSTANCE_UID = "22222222-2222-4222-8222-222222222222"
GATED_FLOW = "gated_flow"
FLOW_ENABLEMENT_ENV = {
    "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
    "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": "https://gitlab.com",
    "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL": "https://customers.gitlab.com",
    "DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS": "",
    "DUO_WORKFLOW_AUTH__ENABLED_FLOW_INSTANCE_UIDS": json.dumps(
        {
            "bl_security": [ALLOWED_INSTANCE_UID],
            GATED_FLOW: [ALLOWED_INSTANCE_UID],
        }
    ),
    "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": "true",
}
NOT_ENABLED = f"Flow '{GATED_FLOW}' is not enabled for this instance"
LISTED_NOT_ENABLED = "Flow 'bl_security' is not enabled for this instance"


@pytest.fixture(name="gated_flow")
def gated_flow_fixture():
    with (
        patch("lib.flow_enablement.GATED_FLOWS", frozenset({GATED_FLOW})),
        patch("duo_workflow_service.server.GATED_FLOWS", frozenset({GATED_FLOW})),
    ):
        yield


def _customers_dot_user(
    instance_uid: str = OTHER_INSTANCE_UID,
    realm: str = "self-managed",
    subject: str = "",
    issuer: str = "https://customers.gitlab.com/",
) -> CloudConnectorUser:
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            subject=subject,
            gitlab_realm=realm,
            gitlab_instance_uid=instance_uid,
            extra={},
        ),
    )


def _dws_token_user(claims: dict) -> CloudConnectorUser:
    """A token this service minted, split into claims as the auth provider does."""
    extra = dict(claims)
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer="gitlab-duo-workflow-service",
            gitlab_realm="saas",
            gitlab_instance_uid=extra.pop("gitlab_instance_uid", "") or "",
            extra=extra,
        ),
    )


async def _start(mock_context, mock_resolve_flow, **start_request_fields) -> None:
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    workflow = MagicMock(is_done=True, run=AsyncMock(), cleanup=AsyncMock())
    workflow.get_from_outbox = AsyncMock(
        return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
    )
    mock_resolve_flow.return_value = ResolvedFlow(
        factory=MagicMock(return_value=workflow)
    )

    async def request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID="123", goal="test goal", **start_request_fields
            )
        )

    result = DuoWorkflowService().ExecuteWorkflow(
        request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )
    with pytest.raises(StopAsyncIteration):
        await anext(result)


_INLINE_FLOW_CONFIG = struct_pb2.Struct()
_INLINE_FLOW_CONFIG.update({"version": "v1"})
_REGISTRY_BL_SECURITY = {
    "flowConfigId": "bl_security",
    "flowConfigSchemaVersion": "v1",
    "flowVersion": "1.0.0",
}
_REGISTRY_GATED_FLOW = {**_REGISTRY_BL_SECURITY, "flowConfigId": GATED_FLOW}


@pytest.mark.asyncio
@pytest.mark.usefixtures("gated_flow")
@pytest.mark.parametrize(
    "start_fields",
    [
        pytest.param(_REGISTRY_GATED_FLOW, id="flow-config-id"),
        pytest.param({"workflowDefinition": f"{GATED_FLOW}/v1"}, id="legacy"),
    ],
)
@pytest.mark.parametrize(
    "user",
    [
        pytest.param(_customers_dot_user(), id="customers-dot"),
        pytest.param(_customers_dot_user(realm="saas"), id="customers-dot-saas"),
        pytest.param(
            _customers_dot_user("", subject=ALLOWED_INSTANCE_UID),
            id="customers-dot-allowlisted-subject",
        ),
        pytest.param(
            _customers_dot_user(
                "",
                subject=ALLOWED_INSTANCE_UID,
                issuer="https://customers.gitlab.com",
            ),
            id="customers-dot-allowlisted-subject-no-slash",
        ),
        pytest.param(_instance_user(realm="self-managed"), id="gitlab-com-signer"),
        pytest.param(
            _dws_token_user({"gitlab_instance_uid": OTHER_INSTANCE_UID}),
            id="dws-token-saas-header",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_execute_workflow_refuses_flow_not_enabled_for_instance(
    mock_resolve_flow, mock_context, user, start_fields
):
    current_user.set(user)

    with pytest.raises(grpc.RpcError):
        await _start(mock_context, mock_resolve_flow, **start_fields)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, NOT_ENABLED
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("gated_flow")
@pytest.mark.parametrize(
    ("user", "start_fields", "version"),
    [
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID),
            _REGISTRY_BL_SECURITY,
            None,
            id="allowlisted",
        ),
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID),
            _REGISTRY_BL_SECURITY,
            "19.5.6",
            id="allowlisted-below-minimum-version",
        ),
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID),
            _REGISTRY_GATED_FLOW,
            None,
            id="gated-allowlisted",
        ),
        pytest.param(_instance_user(), _REGISTRY_BL_SECURITY, None, id="gitlab-com"),
        pytest.param(
            _instance_user(),
            {"workflowDefinition": "bl_security/v1"},
            None,
            id="legacy",
        ),
        pytest.param(
            _dws_token_user({"gitlab_com_verified": True}),
            _REGISTRY_BL_SECURITY,
            None,
            id="dws-token-for-gitlab-com",
        ),
        pytest.param(
            _dws_token_user({"flow_config_id": "bl_security"}),
            _REGISTRY_BL_SECURITY,
            None,
            id="dws-token-bound-to-flow",
        ),
        pytest.param(
            _customers_dot_user(),
            {**_REGISTRY_BL_SECURITY, "flowConfigId": "developer"},
            None,
            id="other-flow",
        ),
        pytest.param(
            _customers_dot_user(),
            {
                "flowConfig": _INLINE_FLOW_CONFIG,
                "flowConfigSchemaVersion": "v1",
                "workflowDefinition": "bl_security/v1",
            },
            None,
            id="inline-flow",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_execute_workflow_runs_enabled_flows(
    mock_resolve_flow, mock_context, user, start_fields, version
):
    # Without a reported version, bl_security rows run on the allowlist, GitLab.com or a token bound to the flow.
    gitlab_version.set(version)
    current_user.set(user)

    await _start(mock_context, mock_resolve_flow, **start_fields)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("gated_flow")
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(), id="customers-dot"),
        pytest.param(
            _customers_dot_user("", subject=ALLOWED_INSTANCE_UID),
            id="customers-dot-allowlisted-subject",
        ),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_generate_token_refuses_flow_not_enabled_for_instance(
    mock_token_authority, mock_context, caller
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    current_user.set(caller)

    with pytest.raises(grpc.RpcError):
        await DuoWorkflowService().GenerateToken(
            contract_pb2.GenerateTokenRequest(flow_config_id=GATED_FLOW),
            mock_context,
        )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, NOT_ENABLED
    )
    mock_token_authority.return_value.encode.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "gitlab_com"),
    [
        pytest.param(_instance_user(), True, id="gitlab-com"),
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID), False, id="allowlisted"
        ),
        pytest.param(_customers_dot_user(), False, id="self-managed-minimum-version"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_flow_enablement_through_minted_token(
    mock_token_authority, mock_resolve_flow, mock_context, caller, gitlab_com
):
    """A caller that passes GenerateToken can run bl_security with its minted token, which carries no GitLab version."""
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    gitlab_version.set("19.6.0")
    current_user.set(caller)
    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )
    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert ("gitlab_com_verified" in extra_claims) is gitlab_com
    if not gitlab_com:
        assert "restricted_flow_verified" not in extra_claims

    gitlab_version.set(None)
    current_user.set(_dws_token_user(extra_claims))
    await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_customers_dot_subject_is_not_propagated_to_minted_token(
    mock_token_authority, mock_resolve_flow, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_customers_dot_user("", subject=ALLOWED_INSTANCE_UID))
    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(), mock_context
    )
    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["gitlab_instance_uid"] is None

    gitlab_version.set(None)
    current_user.set(_dws_token_user(extra_claims))
    with pytest.raises(grpc.RpcError):
        await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, LISTED_NOT_ENABLED
    )
    mock_resolve_flow.assert_not_called()


FLOW_ENABLEMENT_OFF_ENV = {
    **FLOW_ENABLEMENT_ENV,
    "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": "",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(realm="saas"), id="dedicated"),
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID, realm="saas"),
            id="dedicated-allowlisted",
        ),
        pytest.param(_instance_user(realm="self-managed"), id="gitlab-com-signer"),
        pytest.param(
            _instance_user(
                issuer="https://gitlab.example.com",
                realm="self-managed",
                subject=OTHER_INSTANCE_UID,
            ),
            id="self-managed",
        ),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_OFF_ENV)
async def test_generate_token_without_enforcement_allows_bl_security_off_gitlab_com(
    mock_token_authority, mock_context, caller
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    gitlab_version.set("19.6.0")
    current_user.set(caller)

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"),
        mock_context,
    )

    mock_context.abort.assert_not_called()
    encode = mock_token_authority.return_value.encode
    encode.assert_called_once()
    extra_claims = encode.call_args.kwargs["extra_claims"]
    assert extra_claims["flow_config_id"] == "bl_security"
    assert "restricted_flow_verified" not in extra_claims


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize("version", ["19.5.6", None, "not-a-version"])
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(), id="self-managed"),
        pytest.param(_customers_dot_user(realm="saas"), id="dedicated"),
        pytest.param(_instance_user(realm="self-managed"), id="gitlab-com-signer"),
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
async def test_generate_token_refuses_bl_security_below_minimum_version(
    mock_token_authority, mock_context, caller, version, enforce
):
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
    gitlab_version.set(version)
    current_user.set(caller)

    with patch.dict(
        os.environ,
        {**FLOW_ENABLEMENT_ENV, "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": enforce},
    ):
        with pytest.raises(grpc.RpcError):
            await DuoWorkflowService().GenerateToken(
                contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"),
                mock_context,
            )

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, LISTED_NOT_ENABLED
    )
    mock_token_authority.return_value.encode.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["19.5.6", None])
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_generate_token_allows_allowlisted_instance_below_minimum_version(
    mock_token_authority, mock_context, version
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    gitlab_version.set(version)
    current_user.set(_customers_dot_user(ALLOWED_INSTANCE_UID))

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    mock_context.abort.assert_not_called()
    mock_token_authority.return_value.encode.assert_called_once()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_generate_token_allows_gitlab_com_below_minimum_version(
    mock_token_authority, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    gitlab_version.set("19.5.6")
    current_user.set(_instance_user())

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    mock_context.abort.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_OFF_ENV)
async def test_generate_token_without_enforcement_allows_gitlab_com(
    mock_token_authority, mock_context
):
    """GitLab.com is recognised without the restricted-flow instance UID env."""
    os.environ.pop("DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS", None)
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(_instance_user())

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    assert extra_claims["gitlab_com_verified"] is True
    mock_context.abort.assert_not_called()


@pytest.mark.asyncio
@patch("duo_workflow_service.server.TokenAuthority")
@patch.dict(os.environ, FLOW_ENABLEMENT_OFF_ENV)
async def test_generate_token_without_enforcement_allows_debug_user(
    mock_token_authority, mock_context
):
    mock_token_authority.return_value.encode.return_value = ("token", 0)
    current_user.set(CloudConnectorUser(authenticated=True, is_debug=True))

    await DuoWorkflowService().GenerateToken(
        contract_pb2.GenerateTokenRequest(flow_config_id="bl_security"), mock_context
    )

    mock_context.abort.assert_not_called()
    mock_token_authority.return_value.encode.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_fields",
    [
        pytest.param(_REGISTRY_BL_SECURITY, id="flow-config-id"),
        pytest.param({"workflowDefinition": "bl_security/v1"}, id="legacy"),
    ],
)
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(), id="self-managed"),
        pytest.param(_customers_dot_user(realm="saas"), id="dedicated"),
        pytest.param(
            _customers_dot_user(ALLOWED_INSTANCE_UID, realm="saas"),
            id="dedicated-allowlisted",
        ),
        pytest.param(
            _instance_user(
                issuer="https://gitlab.example.com",
                realm="self-managed",
                subject=OTHER_INSTANCE_UID,
            ),
            id="self-managed-issuer",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, FLOW_ENABLEMENT_OFF_ENV)
async def test_execute_workflow_without_enforcement_allows_own_token_off_gitlab_com(
    mock_resolve_flow, mock_context, caller, start_fields
):
    gitlab_version.set("19.6.0")
    current_user.set(caller)

    await _start(mock_context, mock_resolve_flow, **start_fields)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize("version", ["19.5.6", None, "not-a-version"])
@pytest.mark.parametrize(
    "start_fields",
    [
        pytest.param(_REGISTRY_BL_SECURITY, id="flow-config-id"),
        pytest.param({"workflowDefinition": "bl_security/v1"}, id="legacy"),
    ],
)
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(), id="self-managed"),
        pytest.param(_customers_dot_user(realm="saas"), id="dedicated"),
        pytest.param(
            _instance_user(
                issuer="https://gitlab.example.com",
                realm="self-managed",
                subject=OTHER_INSTANCE_UID,
            ),
            id="self-managed-issuer",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_refuses_own_token_below_minimum_version(
    mock_resolve_flow, mock_context, caller, start_fields, version, enforce
):
    gitlab_version.set(version)
    current_user.set(caller)

    with patch.dict(
        os.environ,
        {**FLOW_ENABLEMENT_ENV, "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": enforce},
    ):
        with pytest.raises(grpc.RpcError):
            await _start(mock_context, mock_resolve_flow, **start_fields)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, LISTED_NOT_ENABLED
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize("version", ["19.5.6", None, "19.6.0"])
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_instance_user(), id="gitlab-com"),
        pytest.param(
            _dws_token_user(
                {
                    "gitlab_instance_uid": OTHER_INSTANCE_UID,
                    "flow_config_id": "bl_security",
                }
            ),
            id="minted-for-this-flow",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_runs_gitlab_com_and_minted_tokens_at_any_version(
    mock_resolve_flow, mock_context, caller, version, enforce
):
    gitlab_version.set(version)
    current_user.set(caller)

    with patch.dict(
        os.environ,
        {**FLOW_ENABLEMENT_ENV, "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": enforce},
    ):
        await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize(
    "claims",
    [
        pytest.param({}, id="no-claim"),
        pytest.param({"flow_config_id": "developer"}, id="claim-for-other-flow"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_refuses_minted_token_not_bound_to_the_flow(
    mock_resolve_flow, mock_context, claims, enforce
):
    """A token minted for a version-less, non-allowlisted caller cannot run bl_security unless bound to it."""
    gitlab_version.set(None)
    current_user.set(
        _dws_token_user({"gitlab_instance_uid": OTHER_INSTANCE_UID, **claims})
    )

    with patch.dict(
        os.environ,
        {**FLOW_ENABLEMENT_ENV, "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT": enforce},
    ):
        with pytest.raises(grpc.RpcError):
            await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_awaited_once_with(
        grpc.StatusCode.PERMISSION_DENIED, LISTED_NOT_ENABLED
    )
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_customers_dot_user(), id="self-managed"),
        pytest.param(_customers_dot_user(realm="saas"), id="dedicated"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, FLOW_ENABLEMENT_ENV)
async def test_execute_workflow_runs_own_token_at_minimum_version(
    mock_resolve_flow, mock_context, caller
):
    gitlab_version.set("19.6.0")
    current_user.set(caller)

    await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(_instance_user(), id="gitlab-com"),
        pytest.param(
            _dws_token_user({"flow_config_id": "bl_security"}),
            id="dws-minted-for-this-flow",
        ),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
@patch.dict(os.environ, FLOW_ENABLEMENT_OFF_ENV)
async def test_execute_workflow_without_enforcement_runs_gitlab_com_and_minted_tokens(
    mock_resolve_flow, mock_context, caller
):
    os.environ.pop("DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS", None)
    current_user.set(caller)

    await _start(mock_context, mock_resolve_flow, **_REGISTRY_BL_SECURITY)

    mock_context.abort.assert_not_called()
    mock_resolve_flow.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {"feature_enablement_type": "duo_pro"},
        {"feature_enablement_type": ""},
        {},  # no feature_enablement_type
        None,  # no extra claims
    ],
)
@patch("duo_workflow_service.server.TokenAuthority")
@patch("contract.contract_pb2.GenerateTokenResponse")
@patch.dict(os.environ, {"CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service"})
async def test_generate_token_propagates_feature_enablement_type(
    _mock_generate_token_response,
    mock_token_authority,
    mock_context,
    servicer,
    claims_extra,
):
    one_hour_later = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    mock_token_authority.return_value.encode = MagicMock(
        return_value=("token", one_hour_later)
    )

    await servicer.GenerateToken(contract_pb2.GenerateTokenRequest(), mock_context)

    extra_claims = mock_token_authority.return_value.encode.call_args.kwargs[
        "extra_claims"
    ]
    if claims_extra and "feature_enablement_type" in claims_extra:
        assert (
            extra_claims["feature_enablement_type"]
            == claims_extra["feature_enablement_type"]
        )
    else:
        assert "feature_enablement_type" not in extra_claims


def _set_billing_validation(
    monkeypatch, mode, enabled=True, enforced_feature_qualified_names=()
):
    billing_config = get_config().billing_event
    monkeypatch.setattr(billing_config, "enabled", enabled)
    monkeypatch.setattr(billing_config, "validation_mode_dws", mode)
    monkeypatch.setattr(
        "lib.billing_events.validation._ENFORCED_FEATURE_QUALIFIED_NAMES",
        frozenset(enforced_feature_qualified_names),
    )


_BILLING_ABORT = call(
    grpc.StatusCode.INVALID_ARGUMENT,
    "Missing mandatory billing fields: ultimate_parent_namespace_id",
)


@pytest.mark.asyncio
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_rejects_enforced_feature_with_missing_billing_fields(
    mock_resolve_flow, monkeypatch, mock_context, servicer
):
    """A rejected request is aborted before the flow is resolved, so no workflow or LLM call runs."""
    _set_billing_validation(monkeypatch, "enforce", True, {"software_development"})
    current_event_context.set(EventContext(realm="saas"))

    with patch("lib.billing_events.validation.log") as mock_log:
        await _execute_workflow_with_id(servicer, mock_context, "42")

    assert _BILLING_ABORT in mock_context.abort.await_args_list
    mock_resolve_flow.assert_not_called()
    mock_log.error.assert_called_once()
    assert (
        mock_log.error.call_args.kwargs["feature_qualified_name"]
        == "software_development"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "enforced_feature_qualified_names"),
    [
        pytest.param("enforce", {"fix_pipeline"}, id="feature_not_enforced"),
        pytest.param("log", {"software_development"}, id="log_mode"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_logs_missing_billing_fields_without_rejecting(
    mock_resolve_flow,
    monkeypatch,
    mock_context,
    servicer,
    mode,
    enforced_feature_qualified_names,
):
    _set_billing_validation(monkeypatch, mode, True, enforced_feature_qualified_names)
    current_event_context.set(EventContext(realm="saas"))

    with patch("lib.billing_events.validation.log") as mock_log:
        await _execute_workflow_with_id(servicer, mock_context, "42")

    assert _BILLING_ABORT not in mock_context.abort.await_args_list
    mock_resolve_flow.assert_called_once()
    mock_log.error.assert_not_called()
    mock_log.warning.assert_called_once()
    assert mock_log.warning.call_args.kwargs["enforced"] is False


FETCHED_FLOW_BINDING_ABORT = (
    grpc.StatusCode.PERMISSION_DENIED,
    FETCHED_FLOW_BINDING_DETAILS,
)


async def _execute_fetched_flow(servicer, mock_context, workflow_id):
    """Run ExecuteWorkflow with fetch_flow_config set, far enough to pass or trip the token checks."""
    mock_context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))

    async def mock_request_iterator() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID=workflow_id,
                workflowDefinition="catalog-flow",
                flowConfigSchemaVersion="v1",
                fetch_flow_config=True,
                goal="test goal",
            )
        )

    result = servicer.ExecuteWorkflow(
        mock_request_iterator(),
        mock_context,
        internal_event_client=create_mock_internal_event_client(),
    )

    try:
        await anext(result)
    except Exception:  # pylint: disable=broad-except
        pass


def _aborted_with(mock_context) -> list[tuple]:
    return [c.args for c in mock_context.abort.await_args_list]


FETCHED_DIGEST = "a" * 64
FETCHED_CLAIMS = {"workflow_id": "44", "flow_config_digest": FETCHED_DIGEST}
DIGEST_ABORT = (
    grpc.StatusCode.PERMISSION_DENIED,
    "Workflow token is not authorized for the supplied flow config",
)


def _factory_kwargs(mock_resolve_flow) -> dict:
    return mock_resolve_flow.return_value.factory.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [FETCHED_CLAIMS])
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_passes_the_digest_to_the_flow(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """There is no inline flow to compare yet, so the flow compares the digest after the fetch."""
    await _execute_fetched_flow(servicer, mock_context, "44")

    assert _aborted_with(mock_context) == []
    mock_resolve_flow.assert_called_once_with(
        FetchedFlowRequest(workflow_definition="catalog-flow")
    )
    assert (
        _factory_kwargs(mock_resolve_flow)["authorized_flow_config_digest"]
        == FETCHED_DIGEST
    )
    assert _recorded_token_rejection(mock_resolve_flow) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "event_context"),
    [
        pytest.param(
            True,
            EventContext(realm="saas", ultimate_parent_namespace_id=1),
            id="fields_present",
        ),
        pytest.param(False, EventContext(realm="saas"), id="billing_disabled"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_skips_billing_log_and_rejection(
    mock_resolve_flow, monkeypatch, mock_context, servicer, enabled, event_context
):
    _set_billing_validation(monkeypatch, "enforce", enabled, {"software_development"})
    current_event_context.set(event_context)

    with patch("lib.billing_events.validation.log") as mock_log:
        await _execute_workflow_with_id(servicer, mock_context, "42")

    assert _BILLING_ABORT not in mock_context.abort.await_args_list
    mock_resolve_flow.assert_called_once()
    mock_log.error.assert_not_called()
    mock_log.warning.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        None,
        {},
        {"workflow_id": "44"},
        {"workflow_id": "44", "flow_config_digest": ""},
        {"workflow_id": "44", "flow_config_digest": None},
        {"workflow_id": "44", "flow_config_digest": 123},
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_requires_the_digest_claim(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    await _execute_fetched_flow(servicer, mock_context, "44")

    assert _aborted_with(mock_context) == [DIGEST_ABORT]
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra",
    [
        {"flow_config_digest": FETCHED_DIGEST},
        {"flow_config_digest": FETCHED_DIGEST, "binds_workflow": True},
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_requires_a_workflow_bound_token(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    await _execute_fetched_flow(servicer, mock_context, "44")

    assert _aborted_with(mock_context) == [FETCHED_FLOW_BINDING_ABORT]
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra,workflow_id",
    [
        (FETCHED_CLAIMS, "#44"),
        (FETCHED_CLAIMS, "gid://gitlab/Ai::DuoWorkflows::Workflow/44"),
        (FETCHED_CLAIMS, "044"),
    ],
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_requires_a_plain_workflow_id(
    mock_resolve_flow,
    mock_context,
    servicer,
    workflow_id,
):
    """The ID goes into the fetch path, where a `#` or a global ID would not name the workflow."""
    await _execute_fetched_flow(servicer, mock_context, workflow_id)

    assert _aborted_with(mock_context) == [FETCHED_FLOW_BINDING_ABORT]
    mock_resolve_flow.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims_extra", [{"workflow_id": "42", "flow_config_digest": FETCHED_DIGEST}]
)
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_rejects_a_token_for_another_workflow(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    """A mismatch is rejected the same way as for every other request, before the run can fetch anything."""
    await _execute_fetched_flow(servicer, mock_context, "44")

    rejection = _recorded_token_rejection(mock_resolve_flow)
    assert isinstance(rejection, WorkflowTokenRejectedError)
    assert rejection.details == WORKFLOW_BINDING_ABORT[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("user_is_debug,claims_extra", [(True, None)])
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_allows_a_debug_user_without_binding(
    mock_resolve_flow,
    mock_context,
    servicer,
):
    await _execute_fetched_flow(servicer, mock_context, "44")

    assert _aborted_with(mock_context) == []
    mock_resolve_flow.assert_called_once()
    assert _factory_kwargs(mock_resolve_flow)["authorized_flow_config_digest"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("claims_extra", [FETCHED_CLAIMS])
@patch("duo_workflow_service.server.GLReportingEventContext.from_workflow_definition")
@patch("duo_workflow_service.server.resolve_flow")
async def test_execute_workflow_fetched_flow_is_tracked_as_a_catalog_item(
    mock_resolve_flow,
    mock_from_workflow_definition,
    mock_context,
    servicer,
):
    await _execute_fetched_flow(servicer, mock_context, "44")

    # Once in the usage quota check and once in the handler.
    assert mock_from_workflow_definition.call_args_list == [
        call(ANY, is_ai_catalog_item=True),
        call(ANY, True),
    ]


GRPC_METHOD = "/boundary.Proof/Execute"


GRPC_APPLIED = "x-gitlab-model-boundary-applied"


async def _grpc_start(handler):
    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "boundary.Proof",
                {"Execute": grpc.stream_stream_rpc_method_handler(handler)},
            ),
        )
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    return server, port


def _grpc_custom(metadata):
    return {key: value for key, value in (metadata or ()) if key.startswith("x-")}


class TestGrpcAioInitialMetadata:
    """What Workhorse's stream-open boundary check relies on in grpc aio, shown on a real in-process server on loopback.

    When a call carries a boundary, ExecuteWorkflow sends its initial metadata first, before it reads the start request.
    Workhorse then reads the response headers before the first action. That only works if grpc aio puts the headers on the
    wire as soon as ``send_initial_metadata`` is awaited.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sent", "expected"),
        [
            pytest.param(
                ((GRPC_APPLIED, "v1:3,5"),), {GRPC_APPLIED: "v1:3,5"}, id="confirmation"
            ),
        ],
    )
    async def test_initial_metadata_reaches_the_client_before_any_message(
        self, sent, expected
    ):
        release = asyncio.Event()
        messages_sent = 0

        async def handler(_request_iterator, context):
            nonlocal messages_sent
            await context.send_initial_metadata(sent)
            await release.wait()
            messages_sent += 1
            yield b"action"

        server, port = await _grpc_start(handler)
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                call = channel.stream_stream(GRPC_METHOD)()

                # The server is still holding its first message back, so the headers can only have come on their own.
                metadata = await asyncio.wait_for(call.initial_metadata(), timeout=5)

                assert messages_sent == 0
                assert _grpc_custom(metadata) == expected

                release.set()
                assert await call.read() == b"action"
                await call.done_writing()
                assert await call.code() == grpc.StatusCode.OK
        finally:
            await server.stop(None)

    @pytest.mark.asyncio
    async def test_without_send_initial_metadata_the_headers_wait_for_the_first_message(
        self,
    ):
        # The behaviour of a call without a boundary, and an older DWS's: nothing reaches the client before the first
        # message, so the test above would fail without the explicit send.
        release = asyncio.Event()

        async def handler(_request_iterator, _context):
            await release.wait()
            yield b"action"

        server, port = await _grpc_start(handler)
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                call = channel.stream_stream(GRPC_METHOD)()
                # Opens the stream; the server handler is now running and holding back.
                await call.done_writing()

                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(call.initial_metadata()), timeout=0.5
                    )

                release.set()
                assert await call.read() == b"action"
                assert _grpc_custom(await call.initial_metadata()) == {}
        finally:
            await server.stop(None)


SERVER_BOUNDARY_GITLAB = "https://gitlab.example.com"


SERVER_BOUNDARY_CUSTOMERS_DOT = "https://customers.gitlab.com"


SERVER_BOUNDARY_CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [
        {
            "set_by": "acme",
            "policy_version": 7,
            "models": ["claude_haiku_5_5"],
            "reasons": {"claude_haiku_5_5": "cost"},
        }
    ],
}


SERVER_BOUNDARY_HEADER = json.dumps(
    {"gitlab_model_boundary": SERVER_BOUNDARY_CLAIM}, separators=(",", ":")
)


SERVER_BOUNDARY_REFUSAL = ModelBoundaryRefusal(
    "boundary.model",
    "acme",
    7,
    "claude_haiku_5_5",
    "acme doesn't allow Claude Haiku 5.5 because of its cost. Choose another model, or ask whoever manages Model governance for acme to allow it.",
)


SERVER_BOUNDARY_ENV = {
    "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
    "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": SERVER_BOUNDARY_GITLAB,
}


def _server_boundary_chained_refusal():
    error = RuntimeError("prompt build failed")
    error.__cause__ = SERVER_BOUNDARY_REFUSAL
    return error


def _server_boundary_caller(issuer, extra=None):
    current_user.set(
        CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["duo_agent_platform"],
                issuer=issuer,
                subject="instance-uuid",
                gitlab_realm="self-managed",
                extra=extra,
            ),
        )
    )


async def _server_boundary_mint(context, header=None):
    if header is not None:
        context.invocation_metadata.return_value = [("x-gitlab-model-boundary", header)]
    with patch("duo_workflow_service.server.TokenAuthority") as authority:
        authority.return_value.encode.return_value = ("token", 0)
        await DuoWorkflowService().GenerateToken(
            contract_pb2.GenerateTokenRequest(), context
        )
    return authority.return_value.encode.call_args.kwargs["extra_claims"]


async def _server_boundary_execute(context, workflow_id="42"):
    start = contract_pb2.StartWorkflowRequest(
        workflowDefinition="chat", workflowID=workflow_id, goal="hi"
    )

    async def requests() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(startRequest=start)

    result = DuoWorkflowService().ExecuteWorkflow(
        requests(), context, internal_event_client=MagicMock()
    )
    try:
        await anext(result)
    except Exception:  # pylint: disable=broad-except
        pass


class TestServerModelBoundary:
    """The model boundary in the Duo Workflow Service server: GenerateToken's mint and ExecuteWorkflow's refusal."""

    @pytest.fixture(autouse=True)
    def mock_usage_quota_service(self, mock_duo_workflow_service_container):
        service = MagicMock()
        service.execute = AsyncMock()
        service.aclose = AsyncMock()
        mock_duo_workflow_service_container.usage_quota.service.override(service)
        yield service
        mock_duo_workflow_service_container.usage_quota.service.reset_override()

    @pytest.fixture(name="context")
    def context_fixture(self):
        context = MagicMock(spec=grpc.ServicerContext)
        context.invocation_metadata.return_value = []
        context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
        context.send_initial_metadata = AsyncMock()
        return context

    @pytest.mark.asyncio
    @patch.dict(os.environ, SERVER_BOUNDARY_ENV)
    class TestGenerateToken:
        async def test_copies_the_claim_from_an_instance_signed_caller(self, context):
            _server_boundary_caller(
                SERVER_BOUNDARY_GITLAB, {"gitlab_model_boundary": SERVER_BOUNDARY_CLAIM}
            )

            assert (await _server_boundary_mint(context))[
                "gitlab_model_boundary"
            ] == SERVER_BOUNDARY_CLAIM

        async def test_ignores_the_header_beside_an_instance_signed_caller(
            self, context
        ):
            _server_boundary_caller(SERVER_BOUNDARY_GITLAB)

            assert "gitlab_model_boundary" not in await _server_boundary_mint(
                context, SERVER_BOUNDARY_HEADER
            )

        async def test_signs_the_header_in_for_a_customers_dot_caller(self, context):
            _server_boundary_caller(SERVER_BOUNDARY_CUSTOMERS_DOT)

            assert (await _server_boundary_mint(context, SERVER_BOUNDARY_HEADER))[
                "gitlab_model_boundary"
            ] == SERVER_BOUNDARY_CLAIM

        async def test_a_customers_dot_caller_without_the_header_gets_no_boundary(
            self, context
        ):
            _server_boundary_caller(SERVER_BOUNDARY_CUSTOMERS_DOT)

            assert "gitlab_model_boundary" not in await _server_boundary_mint(context)

        @pytest.mark.parametrize(
            "header",
            [
                pytest.param("not json", id="malformed"),
                pytest.param(
                    json.dumps({"gitlab_model_boundary": {"v": 1}}), id="bad-shape"
                ),
                pytest.param(
                    json.dumps(
                        {
                            "gitlab_model_boundary": {
                                **SERVER_BOUNDARY_CLAIM,
                                "levels": [
                                    {
                                        "set_by": "acme",
                                        "policy_version": 1,
                                        "models": ["m" * 4000],
                                    }
                                ],
                            }
                        }
                    ),
                    id="oversize",
                ),
            ],
        )
        async def test_refuses_to_mint_on_a_header_it_cannot_read(
            self, context, header
        ):
            _server_boundary_caller(SERVER_BOUNDARY_CUSTOMERS_DOT)

            with pytest.raises(grpc.RpcError):
                await _server_boundary_mint(context, header)

            context.abort.assert_awaited_once_with(
                grpc.StatusCode.PERMISSION_DENIED,
                "The model boundary for this request can't be read, so no token was created",
            )

        async def test_logs_a_header_it_cannot_read_without_the_header(self, context):
            _server_boundary_caller(SERVER_BOUNDARY_CUSTOMERS_DOT)

            with capture_logs() as logs, pytest.raises(grpc.RpcError):
                await _server_boundary_mint(context, "not json")

            [entry] = [
                e for e in logs if e["event"] == "Model boundary header unreadable"
            ]
            assert entry["reason"] == "boundary_unreadable"
            assert "not json" not in str(entry)

        async def test_an_issuer_that_is_both_keeps_its_claim_and_ignores_the_header(
            self, context
        ):
            other = {
                **SERVER_BOUNDARY_CLAIM,
                "levels": [{"set_by": "acme", "policy_version": 9}],
            }
            _server_boundary_caller(
                SERVER_BOUNDARY_GITLAB, {"gitlab_model_boundary": other}
            )

            with patch.dict(
                os.environ,
                {"DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL": SERVER_BOUNDARY_GITLAB},
            ):
                extra = await _server_boundary_mint(context, SERVER_BOUNDARY_HEADER)

            assert extra["gitlab_model_boundary"] == other

        async def test_an_issuer_that_is_both_without_a_claim_signs_the_header_in(
            self, context
        ):
            _server_boundary_caller(SERVER_BOUNDARY_GITLAB)

            with patch.dict(
                os.environ,
                {"DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL": SERVER_BOUNDARY_GITLAB},
            ):
                extra = await _server_boundary_mint(context, SERVER_BOUNDARY_HEADER)

            assert extra["gitlab_model_boundary"] == SERVER_BOUNDARY_CLAIM

        async def test_the_minted_token_carries_the_claim(self, context, monkeypatch):
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            private_pem = key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode()
            public_pem = (
                key.public_key()
                .public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                )
                .decode()
            )
            monkeypatch.setenv("DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY", private_pem)
            context.invocation_metadata.return_value = [
                ("x-gitlab-global-user-id", "user-1"),
                ("x-gitlab-realm", "self-managed"),
                ("x-gitlab-instance-id", "instance-uuid"),
            ]
            _server_boundary_caller(
                SERVER_BOUNDARY_GITLAB, {"gitlab_model_boundary": SERVER_BOUNDARY_CLAIM}
            )

            response = await DuoWorkflowService().GenerateToken(
                contract_pb2.GenerateTokenRequest(), context
            )

            claims = jwt.decode(
                response.token,
                public_pem,
                audience="gitlab-duo-workflow-service",
                algorithms=[TokenAuthority.ALGORITHM],
            )
            assert claims["gitlab_model_boundary"] == SERVER_BOUNDARY_CLAIM

    @pytest.mark.asyncio
    @patch.dict(os.environ, SERVER_BOUNDARY_ENV)
    @patch("duo_workflow_service.server.resolve_flow")
    class TestExecuteWorkflow:
        @pytest.fixture(autouse=True)
        def caller(self):
            _server_boundary_caller(
                SERVER_BOUNDARY_GITLAB, {"gitlab_model_boundary": SERVER_BOUNDARY_CLAIM}
            )
            token = model_boundary_refusal_ctx.set(None)
            with patch.object(CloudConnectorUser, "can", return_value=True):
                yield
            model_boundary_refusal_ctx.reset(token)

        async def test_a_refusal_fails_the_run_with_its_sentence_and_json(
            self, resolve_flow, context
        ):
            model_boundary_refusal_ctx.set(SERVER_BOUNDARY_REFUSAL)

            await _server_boundary_execute(context)

            rejection = resolve_flow.return_value.factory.return_value.token_rejection
            assert isinstance(rejection, ModelBoundaryRejectedError)
            assert rejection.user_message == SERVER_BOUNDARY_REFUSAL.message
            assert json.loads(rejection.details) == SERVER_BOUNDARY_REFUSAL.body()
            assert rejection.drop_reason == "api_reported"
            assert context.abort.await_args_list == []

        async def test_without_a_refusal_the_run_is_not_rejected(
            self, resolve_flow, context
        ):
            await _server_boundary_execute(context)

            assert (
                resolve_flow.return_value.factory.return_value.token_rejection is None
            )

        async def test_a_refusal_for_an_id_it_cannot_drop_aborts_with_the_json(
            self, resolve_flow, context
        ):
            model_boundary_refusal_ctx.set(SERVER_BOUNDARY_REFUSAL)

            await _server_boundary_execute(context, workflow_id="#42")

            code, details = context.abort.await_args.args
            assert code == grpc.StatusCode.PERMISSION_DENIED
            assert json.loads(details) == SERVER_BOUNDARY_REFUSAL.body()
            resolve_flow.assert_not_called()

        @staticmethod
        async def _end_with(
            resolve_flow, context, last_error, graph_ended=True, routed=False
        ):
            workflow = MagicMock()
            workflow.run = AsyncMock()
            workflow.cleanup = AsyncMock()
            workflow.successful_execution.return_value = False
            workflow.last_error = last_error
            workflow.graph_ended = graph_ended
            workflow.routing_replaced_default = routed
            workflow.get_from_outbox = AsyncMock(
                return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
            )
            resolve_flow.return_value = ResolvedFlow(
                factory=MagicMock(return_value=workflow)
            )
            with capture_logs() as logs:
                await _server_boundary_execute(context)
            return [
                entry
                for entry in logs
                if entry["event"] == "Model boundary refused the request"
            ]

        async def test_a_run_refused_before_it_starts_ends_permission_denied_with_the_json(
            self, resolve_flow, context
        ):
            refused = await self._end_with(
                resolve_flow,
                context,
                ModelBoundaryRejectedError(SERVER_BOUNDARY_REFUSAL),
            )

            context.set_code.assert_called_once_with(grpc.StatusCode.PERMISSION_DENIED)
            assert (
                json.loads(context.set_details.call_args.args[0])
                == SERVER_BOUNDARY_REFUSAL.body()
            )
            # Logged where it is refused, not again here.
            assert refused == []

        @pytest.mark.parametrize(
            "last_error",
            [
                pytest.param(SERVER_BOUNDARY_REFUSAL, id="during-the-run"),
                pytest.param(_server_boundary_chained_refusal(), id="chained"),
            ],
        )
        async def test_a_refusal_during_the_run_ends_permission_denied_and_is_logged(
            self, resolve_flow, context, last_error
        ):
            refused = await self._end_with(resolve_flow, context, last_error)

            context.set_code.assert_called_once_with(grpc.StatusCode.PERMISSION_DENIED)
            assert (
                json.loads(context.set_details.call_args.args[0])
                == SERVER_BOUNDARY_REFUSAL.body()
            )
            assert refused == [
                {
                    "event": "Model boundary refused the request",
                    "log_level": "info",
                    **SERVER_BOUNDARY_REFUSAL.log_fields(),
                    "phase": "during_run",
                }
            ]

        SERVED = [("x-gitlab-model", "claude_haiku_5_5")]

        @pytest.mark.parametrize(
            ("last_error", "graph_ended", "trailers"),
            [
                pytest.param(None, True, tuple(SERVED), id="ran"),
                pytest.param(
                    SERVER_BOUNDARY_REFUSAL, True, (), id="refused-during-the-run"
                ),
                pytest.param(
                    asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED),
                    True,
                    (),
                    id="token-expired",
                ),
                pytest.param(
                    WorkflowTokenRejectedError(
                        "Workflow token is not authorized for the requested workflow"
                    ),
                    True,
                    (),
                    id="token-rejected-during-the-run",
                ),
                pytest.param(
                    WorkflowAlreadyFinishedException("Workflow already finished"),
                    False,
                    (),
                    id="already-finished",
                ),
                pytest.param(
                    SessionAlreadyStopped(WorkflowStatusEventEnum.RETRY, {}),
                    False,
                    (),
                    id="already-stopped",
                ),
            ],
        )
        async def test_a_run_that_ran_no_model_or_ended_refused_withdraws_what_ran(
            self, resolve_flow, context, last_error, graph_ended, trailers
        ):
            with patch(
                "duo_workflow_service.server._served_model_metadata",
                return_value=self.SERVED,
            ):
                await self._end_with(resolve_flow, context, last_error, graph_ended)

            assert context.set_trailing_metadata.call_args.args[0] == trailers

        @pytest.mark.parametrize(
            ("routed", "trailers"),
            [
                pytest.param(False, tuple(SERVED), id="kept-the-default"),
                pytest.param(True, (), id="routing-replaced-the-default"),
            ],
        )
        async def test_a_run_whose_default_routing_replaced_withdraws_what_ran(
            self, resolve_flow, context, routed, trailers
        ):
            # The trailers name the default settled before routing, so a routed run would name a model that didn't run.
            with patch(
                "duo_workflow_service.server._served_model_metadata",
                return_value=self.SERVED,
            ):
                await self._end_with(resolve_flow, context, None, routed=routed)

            assert context.set_trailing_metadata.call_args.args[0] == trailers

        async def test_a_token_expiry_cancel_withdraws_what_ran(
            self, resolve_flow, context
        ):
            # The expiry cancel reaches the handler as the task's own cancellation, with no refusal in last_error.
            workflow = MagicMock()
            workflow.run = AsyncMock(
                side_effect=asyncio.CancelledError(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED)
            )
            workflow.cleanup = AsyncMock()
            workflow.last_error = None
            workflow.graph_ended = True
            workflow.routing_replaced_default = False
            workflow.get_from_outbox = AsyncMock(
                return_value=OutboxSignal.NO_MORE_OUTBOUND_REQUESTS
            )
            resolve_flow.return_value = ResolvedFlow(
                factory=MagicMock(return_value=workflow)
            )

            with (
                patch(
                    "duo_workflow_service.server._served_model_metadata",
                    return_value=self.SERVED,
                ),
                pytest.raises(asyncio.CancelledError),
            ):
                await _server_boundary_execute(context)

            assert context.set_trailing_metadata.call_args.args[0] == ()


HEADER_GITLAB = "https://gitlab.example.com"


HEADER_CUSTOMERS_DOT = "https://customers.gitlab.com"


HEADER_CHAT = "duo_agent_platform_agentic_chat"


HEADER_ENV = {
    "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
    "DUO_WORKFLOW_AUTH__ENABLED": "true",
    "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": HEADER_GITLAB,
}


HEADER_ACME = {"set_by": "acme", "policy_version": 7}


def _header_ran(versions):
    """What runs, sent in the trailers when the run is allowed."""
    return (
        ("x-gitlab-model", "claude_haiku_5_5"),
        ("x-gitlab-model-provider", "Anthropic"),
        ("x-gitlab-policy-version", versions),
    )


def _header_claim(*levels):
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": list(levels),
    }


def _header_header(claim):
    return json.dumps({"gitlab_model_boundary": claim}, separators=(",", ":"))


def _header_user(issuer, extra=None):
    return CloudConnectorUser(
        True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            subject="instance-uuid",
            gitlab_realm="self-managed",
            extra=extra,
        ),
    )


def _header_carried(source, claim):
    """The verified user and the stream metadata that carry ``claim`` the way ``source`` says."""
    if source == "claim":
        return _header_user(HEADER_GITLAB, {"gitlab_model_boundary": claim}), ()
    return _header_user(HEADER_CUSTOMERS_DOT), (
        ("x-gitlab-model-boundary", _header_header(claim)),
    )


async def _header_run(
    mock_config,
    context,
    user,
    boundary_metadata,
    model_metadata,
    model_tags=(),
    workflow_id="42",
    start_fields=None,
):
    """Start a chat run as Workhorse opens it, and return the rejection the flow was given (None if none).

    ``model_tags`` are the tags the resolved flow asks for; ``start_fields`` replace the chat definition.
    """
    details = MagicMock()
    details.method = "/DuoWorkflow/ExecuteWorkflow"
    details.invocation_metadata = (
        ("authorization", "bearer test-token"),
        ("x-gitlab-agent-platform-model-metadata", json.dumps(model_metadata)),
    ) + boundary_metadata

    async def requests() -> AsyncIterable[contract_pb2.ClientEvent]:
        yield contract_pb2.ClientEvent(
            startRequest=contract_pb2.StartWorkflowRequest(
                workflowID=workflow_id,
                goal="hi",
                **(start_fields or {"workflowDefinition": "chat"}),
            )
        )

    seen = {}

    async def execute(_):
        with patch("duo_workflow_service.server.resolve_flow") as resolve_flow:
            resolve_flow.return_value.model_tags = frozenset(model_tags)
            result = DuoWorkflowService().ExecuteWorkflow(
                requests(), context, internal_event_client=MagicMock()
            )
            try:
                await anext(result)
            except Exception:  # pylint: disable=broad-except
                pass
            seen["rejection"] = (
                resolve_flow.return_value.factory.return_value.token_rejection
            )

    async def after_auth(call_details):
        return await ModelMetadataInterceptor().intercept_service(execute, call_details)

    with _header_authenticated_as(user):
        await AuthenticationInterceptor(mock_config).intercept_service(
            after_auth, details
        )
    return seen["rejection"]


def _header_trailers(context):
    """The trailing metadata the run set last (gRPC sends the last one when the call ends), or None."""
    if not context.set_trailing_metadata.called:
        return None
    return context.set_trailing_metadata.call_args.args[0]


@contextmanager
def _header_authenticated_as(user):
    with (
        patch.dict(os.environ, HEADER_ENV),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
            return_value=True,
        ),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
            return_value=(user, None),
        ),
        patch.object(CloudConnectorUser, "can", return_value=True),
    ):
        yield


HEADER_SOURCES = [
    pytest.param("claim", id="claim"),
    pytest.param("header", id="header"),
]


# Workhorse's channel retries an UNAVAILABLE ExecuteWorkflow (client.go), and grpc only retries while the response is
# trailers-only. Headers sent early give that up, so only a call with a boundary to confirm sends them.
HEADER_WORKHORSE_SERVICE_CONFIG = json.dumps(
    {
        "methodConfig": [
            {
                "name": [{"service": "DuoWorkflow"}],
                "retryPolicy": {
                    "maxAttempts": 4,
                    "initialBackoff": "0.01s",
                    "maxBackoff": "0.01s",
                    "backoffMultiplier": 1,
                    "retryableStatusCodes": ["UNAVAILABLE"],
                },
            }
        ]
    }
)


class _HeaderRunFixtures:
    """The usage quota, context variables and gRPC context a run through the real interceptors needs."""

    @pytest.fixture(autouse=True)
    def mock_usage_quota_service(self, mock_duo_workflow_service_container):
        service = MagicMock()
        service.execute = AsyncMock()
        service.aclose = AsyncMock()
        mock_duo_workflow_service_container.usage_quota.service.override(service)
        yield service
        mock_duo_workflow_service_container.usage_quota.service.reset_override()

    @pytest.fixture(autouse=True)
    def reset_context(self):
        tokens = [
            (var, var.set(None))
            for var in (
                model_boundary_ctx,
                model_boundary_refusal_ctx,
                model_boundary_reroute_ctx,
                model_boundary_default_swap_ctx,
                model_boundary_note_ctx,
            )
        ]
        yield
        for var, token in tokens:
            var.reset(token)

    @pytest.fixture(name="context")
    def context_fixture(self):
        context = MagicMock(spec=grpc.ServicerContext)
        context.invocation_metadata.return_value = []
        context.abort = AsyncMock(side_effect=grpc.RpcError("Aborted"))
        context.send_initial_metadata = AsyncMock()
        return context


class TestServerModelBoundaryHeader(_HeaderRunFixtures):
    """A run on ExecuteWorkflow through the real authentication and model metadata interceptors, with the boundary in
    the token's claim or, beside a CustomersDot token, in the x-gitlab-model-boundary header Rails writes."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    @pytest.mark.parametrize(
        ("blocked", "model_metadata", "model_tags", "requested", "names"),
        [
            pytest.param(
                "claude_haiku_5_5",
                {
                    "provider": "gitlab",
                    "identifier": "claude_haiku_5_5",
                    "feature_setting": HEADER_CHAT,
                },
                (),
                "claude_haiku_5_5",
                ("acme", "Claude Haiku 5.5"),
                id="pick",
            ),
            pytest.param(
                "claude_haiku_4_5",
                {
                    "provider": "gitlab",
                    "identifier": "claude_sonnet_5_5",
                    "feature_setting": HEADER_CHAT,
                },
                ("small",),
                "claude_haiku_4_5_20251001_vertex",
                ("acme", "Claude Haiku 4.5", "Agentic Chat"),
                id="tag-model",
            ),
            pytest.param(
                "claude_sonnet_5_5",
                {"provider": "gitlab", "name": "claude_sonnet_5_5"},
                (),
                "claude_sonnet_5_5",
                ("acme", "Claude Sonnet 5.5"),
                id="default",
            ),
        ],
    )
    async def test_a_blocked_model_refuses_the_run_with_the_refusal_json(
        self,
        mock_config,
        context,
        source,
        blocked,
        model_metadata,
        model_tags,
        requested,
        names,
    ):
        claim = _header_claim(
            {**HEADER_ACME, "models": [blocked], "reasons": {blocked: "cost"}}
        )
        user, boundary_metadata = _header_carried(source, claim)

        rejection = await _header_run(
            mock_config, context, user, boundary_metadata, model_metadata, model_tags
        )

        assert isinstance(rejection, ModelBoundaryRejectedError)
        # The refusal applies the boundary too, so Workhorse gets the confirmation and lets the sentence through. A
        # refused run, tag model included, says nothing ran.
        context.send_initial_metadata.assert_awaited_once_with(
            (("x-gitlab-model-boundary-applied", "v1:7"),)
        )
        assert _header_trailers(context) is None
        for name in names:
            assert name in rejection.user_message
        assert json.loads(rejection.details) == {
            "error": "model_not_allowed",
            "rule": "boundary.model",
            "set_by": "acme",
            "policy_version": 7,
            "requested_model": requested,
            "message": rejection.user_message,
        }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    async def test_a_flow_that_asks_for_no_tag_runs_with_its_tag_model_blocked(
        self, mock_config, context, source
    ):
        # Agentic Chat maps its small tag to Claude Haiku 4.5 but never asks for a tag.
        claim = _header_claim({**HEADER_ACME, "models": ["claude_haiku_4_5"]})
        user, boundary_metadata = _header_carried(source, claim)

        rejection = await _header_run(
            mock_config,
            context,
            user,
            boundary_metadata,
            {
                "provider": "gitlab",
                "identifier": "claude_sonnet_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    async def test_a_refused_tag_model_aborts_a_run_with_no_session_to_drop(
        self, mock_config, context, source
    ):
        claim = _header_claim({**HEADER_ACME, "models": ["claude_haiku_4_5"]})
        user, boundary_metadata = _header_carried(source, claim)

        await _header_run(
            mock_config,
            context,
            user,
            boundary_metadata,
            {
                "provider": "gitlab",
                "identifier": "claude_sonnet_5_5",
                "feature_setting": HEADER_CHAT,
            },
            ("small",),
            workflow_id="#42",
        )

        context.abort.assert_awaited_once()
        code, details = context.abort.await_args.args
        assert code == grpc.StatusCode.PERMISSION_DENIED
        assert json.loads(details)["requested_model"] == (
            "claude_haiku_4_5_20251001_vertex"
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    async def test_an_allowed_model_runs_and_confirms_every_level(
        self, mock_config, context, source
    ):
        claim = _header_claim(
            {"set_by": "instance", "policy_version": 3},
            {**HEADER_ACME, "models": ["gpt_6_astra"]},
        )
        user, boundary_metadata = _header_carried(source, claim)

        rejection = await _header_run(
            mock_config,
            context,
            user,
            boundary_metadata,
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None
        context.send_initial_metadata.assert_awaited_once_with(
            (("x-gitlab-model-boundary-applied", "v1:3,7"),)
        )
        assert _header_trailers(context) == _header_ran("3,7")

    # Where models run switches live outside the boundary rows, so a claim can have no levels and still refuse. The pair of
    # "sends the switch in the header and an expectation that is never empty" in gitlab
    # ee/spec/services/ai/duo_workflows/connection_config_service_model_boundary_header_spec.rb.
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    @pytest.mark.parametrize(
        ("switch", "refused", "ran"),
        [
            pytest.param(
                "gitlab_hosted_models_allowed", True, None, id="gitlab-hosted-off"
            ),
            pytest.param(
                "self_hosted_models_allowed",
                False,
                _header_ran("0"),
                id="self-hosted-off",
            ),
        ],
    )
    async def test_no_saved_level_with_a_switch_off_still_confirms_what_rails_expects(
        self, mock_config, context, source, switch, refused, ran
    ):
        user, boundary_metadata = _header_carried(
            source, {**_header_claim(), switch: False}
        )

        rejection = await _header_run(
            mock_config,
            context,
            user,
            boundary_metadata,
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert isinstance(rejection, ModelBoundaryRejectedError) is refused
        context.send_initial_metadata.assert_awaited_once_with(
            (("x-gitlab-model-boundary-applied", "v1:"),)
        )
        assert _header_trailers(context) == ran

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_a_customers_dot_token_without_the_header_runs_as_today(
        self, mock_config, context
    ):
        rejection = await _header_run(
            mock_config,
            context,
            _header_user(HEADER_CUSTOMERS_DOT),
            (),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None
        assert model_boundary_ctx.get() is None
        # Nothing to confirm, so the headers wait for the first action, as before the boundary.
        context.send_initial_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize(
        "header",
        [
            pytest.param("not json", id="not-json"),
            pytest.param(
                json.dumps({"boundary": _header_claim(HEADER_ACME)}),
                id="wrong-wrapper-key",
            ),
            pytest.param(_header_header({"v": 1}), id="malformed-claim-inside"),
            pytest.param(
                _header_header({**_header_claim(HEADER_ACME), "v": 2}),
                id="unknown-version",
            ),
            pytest.param(
                _header_header(_header_claim({**HEADER_ACME, "models": ["m" * 3100]})),
                id="over-the-size-limit",
            ),
        ],
    )
    async def test_a_header_that_cannot_be_read_refuses_the_run(
        self, mock_config, context, header
    ):
        rejection = await _header_run(
            mock_config,
            context,
            _header_user(HEADER_CUSTOMERS_DOT),
            (("x-gitlab-model-boundary", header),),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert isinstance(rejection, ModelBoundaryRejectedError)
        assert json.loads(rejection.details)["rule"] == "boundary.malformed"
        # Nothing readable was applied, so nothing is confirmed and Workhorse stops the session.
        context.send_initial_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize(
        "issuer",
        [
            pytest.param(HEADER_GITLAB, id="instance-signed"),
            pytest.param("gitlab-duo-workflow-service", id="dws-issued"),
            pytest.param("gitlab-ai-gateway", id="gateway-issued"),
        ],
    )
    async def test_a_header_beside_any_other_token_changes_nothing(
        self, mock_config, context, issuer
    ):
        blocking = _header_header(
            _header_claim(
                {
                    **HEADER_ACME,
                    "models": ["claude_haiku_5_5"],
                    "reasons": {"claude_haiku_5_5": "cost"},
                }
            )
        )

        rejection = await _header_run(
            mock_config,
            context,
            _header_user(issuer),
            (("x-gitlab-model-boundary", blocking),),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None
        context.send_initial_metadata.assert_not_awaited()

    # Workhorse strips this key; if one ever arrived, it must neither carry a boundary nor stand in for the echo.
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_the_workhorse_expectation_reaching_dws_carries_no_boundary(
        self, mock_config, context
    ):
        rejection = await _header_run(
            mock_config,
            context,
            _header_user(HEADER_CUSTOMERS_DOT),
            (("x-gitlab-model-boundary-expected", "999"),),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None
        assert model_boundary_ctx.get() is None
        context.send_initial_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_the_workhorse_expectation_reaching_dws_does_not_stand_in_for_the_echo(
        self, mock_config, context
    ):
        rejection = await _header_run(
            mock_config,
            context,
            _header_user(
                HEADER_GITLAB, {"gitlab_model_boundary": _header_claim(HEADER_ACME)}
            ),
            (("x-gitlab-model-boundary-expected", "999"),),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        assert rejection is None
        context.send_initial_metadata.assert_awaited_once_with(
            (("x-gitlab-model-boundary-applied", "v1:7"),)
        )
        assert _header_trailers(context) == _header_ran("7")

    # Workhorse reads these headers before it waits for any action, so a call with a boundary sends them as the handler's
    # first step: before it takes the start request the usage-quota decorator read, and before anything else runs. The pair
    # is TestModelBoundaryCheckedWhenTheStreamOpens in Workhorse. A call with nothing to confirm sends nothing early.
    @staticmethod
    async def _sent_before_the_start_request(
        mock_config, context, user, boundary_metadata
    ):
        """What the handler sent as initial metadata before it took the start request off the stream."""
        sent_before_start = None

        # The handler takes the start request with anext(aiter(...)), so this records what was sent before it did. The
        # usage-quota wrapper around the handler has already read that request off the stream, so this is the order in
        # the handler, not before the request arrives.
        def take_start(iterable):
            nonlocal sent_before_start
            if sent_before_start is None:
                sent_before_start = list(context.send_initial_metadata.await_args_list)
            return aiter(iterable)

        with patch(
            "duo_workflow_service.server.aiter", side_effect=take_start, create=True
        ):
            await _header_run(
                mock_config,
                context,
                user,
                boundary_metadata,
                {
                    "provider": "gitlab",
                    "identifier": "claude_haiku_5_5",
                    "feature_setting": HEADER_CHAT,
                },
            )
        return sent_before_start

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize(
        ("user", "boundary_metadata", "sent"),
        [
            pytest.param(
                _header_user(
                    HEADER_GITLAB, {"gitlab_model_boundary": _header_claim(HEADER_ACME)}
                ),
                (),
                (("x-gitlab-model-boundary-applied", "v1:7"),),
                id="readable-claim",
            ),
            pytest.param(
                _header_user(
                    HEADER_GITLAB,
                    {
                        "gitlab_model_boundary": _header_claim(
                            {**HEADER_ACME, "models": ["gpt_6_astra"]}
                        )
                    },
                ),
                (),
                (("x-gitlab-model-boundary-applied", "v1:7"),),
                id="claim-that-refuses-a-model",
            ),
            pytest.param(
                _header_user(HEADER_CUSTOMERS_DOT),
                (
                    (
                        "x-gitlab-model-boundary",
                        _header_header(_header_claim(HEADER_ACME)),
                    ),
                ),
                (("x-gitlab-model-boundary-applied", "v1:7"),),
                id="readable-header",
            ),
        ],
    )
    async def test_initial_metadata_with_a_boundary_is_sent_before_the_handler_takes_the_start_request(
        self, mock_config, context, user, boundary_metadata, sent
    ):
        sent_before_start = await self._sent_before_the_start_request(
            mock_config, context, user, boundary_metadata
        )

        assert sent_before_start == [call(sent)]
        context.send_initial_metadata.assert_awaited_once_with(sent)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize(
        ("user", "boundary_metadata"),
        [
            pytest.param(_header_user(HEADER_CUSTOMERS_DOT), (), id="no-boundary"),
            pytest.param(
                _header_user(HEADER_CUSTOMERS_DOT),
                (("x-gitlab-model-boundary", "not json"),),
                id="malformed-header",
            ),
        ],
    )
    async def test_nothing_is_sent_early_without_a_boundary(
        self, mock_config, context, user, boundary_metadata
    ):
        sent_before_start = await self._sent_before_the_start_request(
            mock_config, context, user, boundary_metadata
        )

        assert sent_before_start == []
        context.send_initial_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize(
        ("extra", "attempts", "headers"),
        [
            pytest.param({}, 4, {}, id="no-boundary-is-retried"),
            pytest.param(
                {
                    "gitlab_model_boundary": _header_claim(
                        {**HEADER_ACME, "models": ["gpt_6_astra"]}
                    )
                },
                1,
                {"x-gitlab-model-boundary-applied": "v1:7"},
                id="boundary-is-confirmed-at-stream-open",
            ),
        ],
    )
    async def test_an_unavailable_before_the_first_action_is_retried_without_a_boundary(
        self, mock_config, extra, attempts, headers
    ):
        handled = 0

        async def unavailable(context, *_args):
            nonlocal handled
            handled += 1
            await context.abort(grpc.StatusCode.UNAVAILABLE, "try again")

        with (
            _header_authenticated_as(_header_user(HEADER_GITLAB, extra)),
            patch(
                "duo_workflow_service.server._require_registry_claim",
                side_effect=unavailable,
            ),
        ):
            server = grpc.aio.server(
                interceptors=[
                    AuthenticationInterceptor(mock_config),
                    ModelMetadataInterceptor(),
                ]
            )
            contract_pb2_grpc.add_DuoWorkflowServicer_to_server(
                DuoWorkflowService(), server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            try:
                async with grpc.aio.insecure_channel(
                    f"127.0.0.1:{port}",
                    options=[("grpc.service_config", HEADER_WORKHORSE_SERVICE_CONFIG)],
                ) as channel:
                    stream = contract_pb2_grpc.DuoWorkflowStub(channel).ExecuteWorkflow(
                        metadata=(
                            ("authorization", "bearer test-token"),
                            (
                                "x-gitlab-agent-platform-model-metadata",
                                json.dumps(
                                    {
                                        "provider": "gitlab",
                                        "identifier": "claude_haiku_5_5",
                                        "feature_setting": HEADER_CHAT,
                                    }
                                ),
                            ),
                        )
                    )
                    await stream.write(
                        contract_pb2.ClientEvent(
                            startRequest=contract_pb2.StartWorkflowRequest(
                                workflowDefinition="chat", workflowID="42", goal="hi"
                            )
                        )
                    )
                    await stream.done_writing()

                    assert await stream.code() == grpc.StatusCode.UNAVAILABLE
                    custom = {
                        key: value
                        for key, value in await stream.initial_metadata() or ()
                        if key.startswith("x-gitlab-model-boundary")
                    }
            finally:
                await server.stop(None)

        assert handled == attempts
        assert custom == headers

    # A malformed boundary sends nothing early, but a run that names a session still has to drop it, and that drop is
    # an HTTP action. Its headers carry no confirmation, so Workhorse stops the session with its own sentence before it
    # reads the action: the person sees "GitLab couldn't confirm that the model boundary was applied", not the
    # malformed-boundary reason. Only a run with no session to drop gets the reason, as a trailers-only refusal.
    @staticmethod
    async def _malformed_boundary_read(mock_config, workflow_id, read):
        """Open an ExecuteWorkflow stream with a malformed boundary header; return what `read` got and the headers."""
        with _header_authenticated_as(_header_user(HEADER_CUSTOMERS_DOT)):
            server = grpc.aio.server(
                interceptors=[
                    AuthenticationInterceptor(mock_config),
                    ModelMetadataInterceptor(),
                ]
            )
            contract_pb2_grpc.add_DuoWorkflowServicer_to_server(
                DuoWorkflowService(), server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            try:
                async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                    stream = contract_pb2_grpc.DuoWorkflowStub(channel).ExecuteWorkflow(
                        metadata=(
                            ("authorization", "bearer test-token"),
                            ("x-gitlab-model-boundary", "not json"),
                            (
                                "x-gitlab-agent-platform-model-metadata",
                                json.dumps(
                                    {
                                        "provider": "gitlab",
                                        "identifier": "claude_haiku_5_5",
                                        "feature_setting": HEADER_CHAT,
                                    }
                                ),
                            ),
                        )
                    )
                    await stream.write(
                        contract_pb2.ClientEvent(
                            startRequest=contract_pb2.StartWorkflowRequest(
                                workflowDefinition="chat",
                                workflowID=workflow_id,
                                goal="hi",
                            )
                        )
                    )

                    metadata = await asyncio.wait_for(
                        stream.initial_metadata(), timeout=10
                    )
                    return await read(stream), metadata
            finally:
                await server.stop(None)

    @staticmethod
    def _boundary_headers(metadata):
        return {
            key: value
            for key, value in metadata or ()
            if key.startswith("x-gitlab-model-boundary")
        }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_a_malformed_boundary_with_a_session_gets_workhorses_sentence(
        self, mock_config
    ):
        async def read(stream):
            action = await asyncio.wait_for(stream.read(), timeout=10)
            stream.cancel()
            return action

        action, metadata = await self._malformed_boundary_read(mock_config, "42", read)

        assert action.WhichOneof("action") == "runHTTPRequest"
        assert action.runHTTPRequest.path.endswith("/workflows/42")
        assert json.loads(action.runHTTPRequest.body)["status_event"] == "drop"
        # A message always comes after headers, so Workhorse got a header set without the confirmation
        # (TestModelBoundaryGrpcHeaderBehaviour in Workhorse), which confirmModelBoundary refuses.
        assert self._boundary_headers(metadata) == {}

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_a_malformed_boundary_without_a_session_gets_the_reason(
        self, mock_config
    ):
        async def read(stream):
            with pytest.raises(grpc.aio.AioRpcError) as refused:
                await stream.read()
            return refused

        refused, metadata = await self._malformed_boundary_read(
            mock_config, "#42", read
        )

        assert refused.value.code() == grpc.StatusCode.PERMISSION_DENIED
        assert json.loads(refused.value.details())["rule"] == "boundary.malformed"
        # The run ended with no message, trailers-only, which Workhorse leaves to Recv.
        assert self._boundary_headers(metadata) == {}


HEADER_TWO_LEVELS = (
    {"set_by": "instance", "policy_version": 3},
    {"set_by": "acme/platform", "policy_version": 9, "providers": ["Bedrock"]},
)


class TestServerModelBoundaryServed(_HeaderRunFixtures):
    """ExecuteWorkflow's response metadata says what runs, through the real authentication and model metadata
    interceptors: the run's default model after any re-route and the flat-rate check, its catalog provider and every
    level's policy version, sent as trailing metadata when the run ends; the boundary confirmation alone goes with the
    initial metadata. A run with no boundary, and any refused run (pick, default or tag model), gets none of the three.
    """

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.parametrize("source", HEADER_SOURCES)
    class TestServedModelMetadata:
        async def test_a_rerouted_pick_names_the_variant_that_runs(
            self, mock_config, context, source
        ):
            user, boundary_metadata = _header_carried(
                source, _header_claim(*HEADER_TWO_LEVELS)
            )
            ran = first_other_variant(
                "claude_haiku_4_5_20251001_bedrock", HEADER_CHAT, {"Bedrock"}
            )

            rejection = await _header_run(
                mock_config,
                context,
                user,
                boundary_metadata,
                {
                    "provider": "gitlab",
                    "identifier": "claude_haiku_4_5_20251001_bedrock",
                    "feature_setting": HEADER_CHAT,
                },
            )

            assert rejection is None
            context.send_initial_metadata.assert_awaited_once_with(
                (("x-gitlab-model-boundary-applied", "v1:3,9"),)
            )
            assert _header_trailers(context) == (
                ("x-gitlab-model", ran.gitlab_identifier),
                ("x-gitlab-model-provider", ran.provider),
                ("x-gitlab-policy-version", "3,9"),
            )

        async def test_a_flat_rate_flow_names_the_feature_default_it_runs_on(
            self, mock_config, context, source, monkeypatch
        ):
            monkeypatch.setattr(get_config().custom_models, "enabled", False)
            user, boundary_metadata = _header_carried(
                source, _header_claim(HEADER_ACME)
            )

            rejection = await _header_run(
                mock_config,
                context,
                user,
                boundary_metadata,
                {"provider": "gitlab", "identifier": "claude_fable_5"},
                start_fields={
                    "flowConfigId": "code_review",
                    "flowConfigSchemaVersion": "v1",
                    "flowVersion": "1.0.0",
                },
            )

            assert rejection is None
            review = ModelSelectionConfig.instance().get_unit_primitive_config_map()[
                "review_merge_request_dap"
            ]
            trailers = dict(_header_trailers(context))
            assert trailers["x-gitlab-model"] != "claude_fable_5"
            assert trailers["x-gitlab-model"] in review.default_model_identifiers

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_a_model_that_cannot_be_told_leaves_the_run_with_the_confirmation_alone(
        self, mock_config, context
    ):
        user, boundary_metadata = _header_carried("claim", _header_claim(HEADER_ACME))

        with (
            patch(
                "duo_workflow_service.server.served_model_of",
                side_effect=RuntimeError("boom"),
            ),
            capture_logs() as cap_logs,
        ):
            rejection = await _header_run(
                mock_config,
                context,
                user,
                boundary_metadata,
                {
                    "provider": "gitlab",
                    "identifier": "claude_haiku_5_5",
                    "feature_setting": HEADER_CHAT,
                },
            )

        assert rejection is None
        context.send_initial_metadata.assert_awaited_once_with(
            (("x-gitlab-model-boundary-applied", "v1:7"),)
        )
        assert _header_trailers(context) is None
        assert {
            "event": "Could not tell which model runs",
            "error": "boom",
            "log_level": "warning",
        } in cap_logs

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    async def test_no_boundary_names_nothing(self, mock_config, context):
        await _header_run(
            mock_config,
            context,
            _header_user(HEADER_GITLAB),
            (),
            {
                "provider": "gitlab",
                "identifier": "claude_haiku_5_5",
                "feature_setting": HEADER_CHAT,
            },
        )

        context.send_initial_metadata.assert_not_awaited()
        assert _header_trailers(context) is None
