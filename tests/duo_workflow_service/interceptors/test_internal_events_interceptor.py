import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from duo_workflow_service.interceptors import X_GITLAB_SUBJECT_TYPE
from duo_workflow_service.interceptors.authentication_interceptor import current_user
from duo_workflow_service.interceptors.internal_events_interceptor import (
    InternalEventsInterceptor,
)
from lib.context import gitlab_version, language_server_version
from lib.internal_events import current_event_context
from lib.internal_events.context import EventContext
from lib.language_server import LanguageServerVersion


@pytest.fixture(name="mock_continuation")
def mock_continuation_fixture():
    return AsyncMock()


@pytest.fixture(name="interceptor")
def interceptor_fixture():
    return InternalEventsInterceptor()


@pytest.fixture(name="mock_user")
def mock_user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="self-managed",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
        ),
    )


def create_handler_call_details(metadata_dict):
    """Helper function to create handler call details with given metadata."""
    mock_details = MagicMock()
    mock_details.invocation_metadata = tuple(metadata_dict.items())
    return mock_details


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata,expected",
    [
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
                "x-gitlab-organization-id": "1337",
                "x-gitlab-subject-type": "service_account",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "client_name": None,
                "client_type": None,
                "client_version": None,
                "organization_id": 1337,
                "user_type": "service_account",
            },
            id="standard_metadata",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-team-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="standard_metadata",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "",
                "x-gitlab-is-a-gitlab-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": None,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="missing_ultimate_parent_namespace_id",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": None,
                "x-gitlab-is-a-gitlab-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": None,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="none_ultimate_parent_namespace_id",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": None,
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="empty_feature_enabled",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,2,3,1,4,3,5",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3, 4, 5],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="duplicate_namespace_ids_removed",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-is-a-gitlab-member": "false",
                "x-gitlab-root-namespace-id": "3",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": None,
                "feature_enablement_type": "duo_pro",
                "project_id": None,
                "namespace_id": None,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": False,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="empty_project_and_namespace_ids",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
                "x-gitlab-client-name": "gitlab-duo-workflow",
                "x-gitlab-client-type": "node-websocket",
                "x-gitlab-client-version": "1.0.0",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": "gitlab-duo-workflow",
                "client_type": "node-websocket",
                "client_version": "1.0.0",
            },
            id="with_client_headers",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="missing_client_headers",
        ),
        pytest.param(
            {
                "x-gitlab-realm": "test-realm",
                "x-gitlab-instance-id": "test-instance-id",
                "x-gitlab-global-user-id": "test-global-user-id",
                "x-gitlab-host-name": "test-gitlab-host",
                "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
                "x-gitlab-feature-enablement-type": "duo_pro",
                "x-gitlab-project-id": "1",
                "x-gitlab-namespace-id": "2",
                "x-gitlab-root-namespace-id": "3",
                "x-gitlab-is-a-gitlab-member": "true",
                "x-gitlab-client-name": "",
                "x-gitlab-client-type": None,
                "x-gitlab-client-version": "",
            },
            {
                "realm": "test-realm",
                "instance_id": "test-instance-id",
                "unique_instance_id": "00000000-1111-2222-3333-000000000000",
                "global_user_id": "test-global-user-id",
                "host_name": "test-gitlab-host",
                "feature_enabled_by_namespace_ids": [1, 2, 3],
                "feature_enablement_type": "duo_pro",
                "project_id": 1,
                "namespace_id": 2,
                "ultimate_parent_namespace_id": 3,
                "is_gitlab_team_member": True,
                "organization_id": None,
                "client_name": None,
                "client_type": None,
                "client_version": None,
            },
            id="empty_and_none_client_headers",
        ),
    ],
)
async def test_interceptor_metadata_handling(
    interceptor, mock_continuation, mock_user, metadata, expected
):
    """Test that the interceptor correctly processes various metadata configurations."""
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    assert event_context.realm == expected["realm"]
    assert event_context.instance_id == expected["instance_id"]
    assert event_context.global_user_id == expected["global_user_id"]
    assert event_context.host_name == expected["host_name"]
    assert (
        event_context.feature_enabled_by_namespace_ids
        == expected["feature_enabled_by_namespace_ids"]
    )
    assert event_context.feature_enablement_type == expected["feature_enablement_type"]
    assert event_context.project_id == expected["project_id"]
    assert event_context.namespace_id == expected["namespace_id"]
    assert (
        event_context.ultimate_parent_namespace_id
        == expected["ultimate_parent_namespace_id"]
    )
    assert event_context.is_gitlab_team_member == expected["is_gitlab_team_member"]
    assert event_context.unique_instance_id == expected["unique_instance_id"]
    assert event_context.user_type == expected.get("user_type")
    assert event_context.client_name == expected["client_name"]
    assert event_context.client_type == expected["client_type"]
    assert event_context.client_version == expected["client_version"]
    assert event_context.organization_id == expected.get("organization_id")
    # By default, no lsp_version should be in extra
    assert event_context.extra == {}
    # By default, instance_version should be None
    assert event_context.instance_version is None


@pytest.mark.asyncio
async def test_interceptor_with_lsp_version(interceptor, mock_continuation, mock_user):
    """Test that lsp_version is included in extra when language_server_version is set."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Set the language server version in the context
    test_version = LanguageServerVersion.from_string("7.43.0")
    language_server_version.set(test_version)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify lsp_version is in extra
    assert "lsp_version" in event_context.extra
    assert event_context.extra["lsp_version"] == "7.43.0"


@pytest.mark.asyncio
async def test_interceptor_without_lsp_version(
    interceptor, mock_continuation, mock_user
):
    """Test that extra is empty when language_server_version is not set."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Reset the language server version context
    language_server_version.set(None)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify extra is empty
    assert event_context.extra == {}


@pytest.mark.asyncio
async def test_interceptor_with_invalid_lsp_version_object(
    interceptor, mock_continuation, mock_user
):
    """Test that extra is empty when language_server_version has invalid object without version attribute."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Set an invalid object without version attribute
    invalid_object = MagicMock(spec=[])  # Object with no attributes
    language_server_version.set(invalid_object)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify extra is empty (no crash, gracefully handled)
    assert event_context.extra == {}


@pytest.mark.asyncio
async def test_interceptor_with_instance_version(
    interceptor, mock_continuation, mock_user
):
    """Test that instance_version is included when gitlab_version is set."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Set the GitLab instance version in the context
    gitlab_version.set("16.11.0")

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify instance_version is set
    assert event_context.instance_version == "16.11.0"


@pytest.mark.asyncio
async def test_interceptor_without_instance_version(
    interceptor, mock_continuation, mock_user
):
    """Test that instance_version is None when gitlab_version is not set."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Reset the GitLab version context
    gitlab_version.set(None)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify instance_version is None
    assert event_context.instance_version is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subject_type_value,expected",
    [
        ("human", "human"),
        ("service_account", "service_account"),
        ("bot", "bot"),
        (None, None),
    ],
)
async def test_interceptor_propagates_subject_type_header(
    interceptor, mock_continuation, mock_user, subject_type_value, expected
):
    """The x-gitlab-subject-type metadata is validated and propagated to EventContext.user_type."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    if subject_type_value is not None:
        metadata[X_GITLAB_SUBJECT_TYPE] = subject_type_value

    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert current_event_context.get().user_type == expected


def test_x_gitlab_subject_type_constant_is_lowercase():
    """GRPC metadata keys are lowercased by the transport; the constant must match."""
    assert X_GITLAB_SUBJECT_TYPE == X_GITLAB_SUBJECT_TYPE.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims,expected_namespace_id",
    [
        pytest.param({"gitlab_root_namespace_id": 42}, 42, id="claim_integer"),
        pytest.param({"gitlab_root_namespace_id": "77"}, 77, id="claim_string_coerced"),
        pytest.param({"gitlab_root_namespace_id": True}, None, id="claim_bool_ignored"),
        pytest.param(
            {"gitlab_root_namespace_id": 42.9}, None, id="claim_float_ignored"
        ),
        pytest.param(
            {"gitlab_root_namespace_id": "42.9"}, None, id="claim_float_string_ignored"
        ),
        pytest.param(
            {"gitlab_root_namespace_id": "0"}, None, id="claim_zero_string_ignored"
        ),
        pytest.param(
            {"gitlab_root_namespace_id": -1}, None, id="claim_negative_ignored"
        ),
        pytest.param(None, None, id="no_claims_yields_none"),
    ],
)
async def test_interceptor_root_namespace_id_from_jwt(
    interceptor,
    mock_continuation,
    extra_claims,
    expected_namespace_id,
):
    """ultimate_parent_namespace_id comes from JWT extra claims when no header is sent."""
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra=extra_claims,
        ),
    )
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert (
        current_event_context.get().ultimate_parent_namespace_id
        == expected_namespace_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims,header,expected_namespace_id",
    [
        pytest.param({"gitlab_root_namespace_id": 42}, "99", 42, id="claim_wins"),
        pytest.param(None, "99", 99, id="no_claim_falls_back_to_header"),
        pytest.param(
            {"gitlab_root_namespace_id": "not-a-number"},
            "99",
            99,
            id="invalid_claim_falls_back_to_header",
        ),
        pytest.param(None, "not-a-number", None, id="invalid_header_rejected"),
        pytest.param(None, "-1", None, id="negative_header_rejected"),
        pytest.param(None, "0", None, id="zero_header_rejected"),
    ],
)
async def test_interceptor_root_namespace_id_header_fallback(
    interceptor,
    mock_continuation,
    extra_claims,
    header,
    expected_namespace_id,
):
    """The client-supplied header is only used when the JWT claim is unusable."""
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra=extra_claims,
        ),
    )
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
        "x-gitlab-root-namespace-id": header,
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert (
        current_event_context.get().ultimate_parent_namespace_id
        == expected_namespace_id
    )


@pytest.mark.asyncio
async def test_interceptor_with_both_versions(
    interceptor, mock_continuation, mock_user
):
    """Test that both instance_version and lsp_version are included when both are set."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)

    # Set both versions
    gitlab_version.set("16.11.0")
    test_lsp_version = LanguageServerVersion.from_string("7.43.0")
    language_server_version.set(test_lsp_version)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()

    # Verify both versions are set
    assert event_context.instance_version == "16.11.0"
    assert "lsp_version" in event_context.extra
    assert event_context.extra["lsp_version"] == "7.43.0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_value,expected_extra",
    [
        pytest.param(None, {}, id="absent_header"),
        pytest.param(
            '{"distribution": "npm", "execution_environment": "CI"}',
            {"distribution": "npm", "execution_environment": "CI"},
            id="valid_payload_all_keys_forwarded",
        ),
        pytest.param(
            '{"distribution": "glab", "future_key": "value"}',
            {"distribution": "glab", "future_key": "value"},
            id="open_ended_keys_forwarded",
        ),
        pytest.param("not-json", {}, id="malformed_json_dropped"),
        pytest.param('["not", "an", "object"]', {}, id="non_object_dropped"),
        pytest.param('"a string"', {}, id="json_string_dropped"),
        pytest.param("", {}, id="empty_string_dropped"),
    ],
)
async def test_interceptor_parses_tracking_context_into_extra(
    interceptor,
    mock_continuation,
    mock_user,
    header_value,
    expected_extra,
):
    """The x-gitlab-tracking-context header is parsed and merged into extra."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    if header_value is not None:
        metadata["x-gitlab-tracking-context"] = header_value

    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)
    language_server_version.set(None)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert current_event_context.get().extra == expected_extra


@pytest.mark.asyncio
async def test_interceptor_tracking_context_merges_with_lsp_version(
    interceptor, mock_continuation, mock_user
):
    """Tracking context fields are merged alongside the existing lsp_version key."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
        "x-gitlab-tracking-context": '{"execution_environment": "local"}',
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)
    language_server_version.set(LanguageServerVersion.from_string("7.43.0"))

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    extra = current_event_context.get().extra
    assert extra["lsp_version"] == "7.43.0"
    assert extra["execution_environment"] == "local"


@pytest.mark.asyncio
async def test_interceptor_tracking_context_does_not_override_server_keys(
    interceptor, mock_continuation, mock_user
):
    """Client-supplied tracking context must not override server-derived keys.

    Runs the interceptor once to discover the keys the server writes into
    ``extra`` (for example ``lsp_version``), then runs it again with a tracking
    context that attempts to spoof every one of those keys, and asserts each
    server-derived value is preserved.
    """
    base_metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }

    # First pass: no tracking context, capture the server-derived extra.
    # Start from a clean context so discovery cannot inherit keys leaked by a
    # previously-run test (pytest-randomly orders tests arbitrarily).
    current_event_context.set(EventContext())
    current_user.set(mock_user)
    language_server_version.set(LanguageServerVersion.from_string("7.43.0"))
    await interceptor.intercept_service(
        mock_continuation, create_handler_call_details(dict(base_metadata))
    )
    server_extra = dict(current_event_context.get().extra)
    assert server_extra, "expected at least one server-derived extra key to guard"

    # Second pass: tracking context tries to spoof every server-derived key.
    spoofed = {key: f"spoofed-{key}" for key in server_extra}
    metadata = {
        **base_metadata,
        "x-gitlab-tracking-context": json.dumps(spoofed),
    }
    current_user.set(mock_user)
    language_server_version.set(LanguageServerVersion.from_string("7.43.0"))
    await interceptor.intercept_service(
        mock_continuation, create_handler_call_details(metadata)
    )

    extra = current_event_context.get().extra
    for key, value in server_extra.items():
        assert extra[key] == value


@pytest.mark.asyncio
async def test_interceptor_drops_reserved_ai_context_keys_from_tracking_context(
    interceptor, mock_continuation, mock_user
):
    """A tracking-context header carrying a reserved ai_context identity key (e.g. item_version) must not land in
    EventContext.extra: those fields are server-resolved (duo_workflow_service/server.py, from the flow registry), never
    client-supplied."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
        "x-gitlab-tracking-context": json.dumps(
            {
                "item_version": "spoofed-version",
                "flow_name": "spoofed-flow",
                "item_schema_version": "spoofed-schema",
                "workflow_id": "spoofed-workflow",
                "workflow_type": "spoofed-type",
                "agent_name": "spoofed-agent",
                "distribution": "glab",
            }
        ),
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(mock_user)
    language_server_version.set(None)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    extra = current_event_context.get().extra
    assert extra == {"distribution": "glab"}


@pytest.mark.asyncio
async def test_interceptor_logs_per_field_warning_when_required_fields_missing(
    interceptor, mock_continuation, mock_user
):
    """Test that one warning is logged per missing required field."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        # missing global_user_id, host_name, deployment_type
    }
    handler_call_details = create_handler_call_details(metadata)
    handler_call_details.method = "/duo_workflow.v1.DuoWorkflow/Execute"
    current_user.set(mock_user)

    with patch("lib.internal_events.context_validator.log") as mock_log:
        await interceptor.intercept_service(mock_continuation, handler_call_details)

        warning_fields = {
            c[1]["missing_field"] for c in mock_log.warning.call_args_list
        }
        assert {
            "global_user_id",
            "host_name",
            "deployment_type",
        }.issubset(warning_fields)

        for c in mock_log.warning.call_args_list:
            assert c[0][0] == "Internal event context missing required field"
            assert c[1]["field_type"] == "required"
            assert c[1]["grpc_method"] == "/duo_workflow.v1.DuoWorkflow/Execute"
            assert "correlation_id" in c[1]


@pytest.mark.asyncio
async def test_interceptor_logs_per_field_info_when_contextual_fields_missing(
    interceptor, mock_continuation, mock_user
):
    """Test that one info log is emitted per missing contextual field."""
    metadata = {
        "x-gitlab-realm": "test-realm",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-host",
        "x-gitlab-deployment-type": ".com",
        "x-gitlab-project-id": "42",
        "x-gitlab-namespace-id": "7",
        # missing contextual: feature_enabled_by_namespace_ids, is_gitlab_team_member, etc.
    }
    handler_call_details = create_handler_call_details(metadata)
    handler_call_details.method = "/duo_workflow.v1.DuoWorkflow/Execute"
    current_user.set(mock_user)

    with patch("lib.internal_events.context_validator.log") as mock_log:
        await interceptor.intercept_service(mock_continuation, handler_call_details)

        mock_log.warning.assert_not_called()

        info_fields = {c[1]["missing_field"] for c in mock_log.info.call_args_list}
        assert "is_gitlab_team_member" in info_fields
        assert "ultimate_parent_namespace_id" in info_fields

        for c in mock_log.info.call_args_list:
            assert c[0][0] == "Internal event context missing contextual field"
            assert c[1]["field_type"] == "contextual"


@pytest.mark.asyncio
async def test_interceptor_no_logs_when_all_fields_present(
    interceptor, mock_continuation
):
    """Test that no logs are emitted when all fields are present."""
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra={"gitlab_root_namespace_id": 99},
        ),
    )
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-host",
        "x-gitlab-deployment-type": ".com",
        "x-gitlab-feature-enabled-by-namespace-ids": "1,2,3",
        "x-gitlab-is-a-gitlab-member": "true",
        "x-gitlab-project-id": "42",
        "x-gitlab-namespace-id": "7",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(user)

    with patch("lib.internal_events.context_validator.log") as mock_log:
        await interceptor.intercept_service(mock_continuation, handler_call_details)

        mock_log.warning.assert_not_called()
        mock_log.info.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims,header,expected",
    [
        pytest.param(
            {"feature_enablement_type": "duo_pro"},
            "duo_core",
            "duo_pro",
            id="claim_used",
        ),
        pytest.param(
            {"feature_enablement_type": ""},
            "duo_pro",
            "",
            id="empty_claim_used",
        ),
        pytest.param({}, "duo_pro", "duo_pro", id="absent_claim_falls_back_to_header"),
        pytest.param(None, "duo_pro", "duo_pro", id="no_claims_uses_header"),
        pytest.param({}, None, None, id="absent_claim_and_header"),
    ],
)
async def test_interceptor_feature_enablement_type_from_jwt_claim(
    interceptor,
    mock_continuation,
    extra_claims,
    header,
    expected,
):
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra=extra_claims,
        ),
    )
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": "test-global-user-id",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    if header is not None:
        metadata["x-gitlab-feature-enablement-type"] = header

    handler_call_details = create_handler_call_details(metadata)
    current_user.set(user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert current_event_context.get().feature_enablement_type == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims,metadata,expected",
    [
        # A usable JWT claim is authoritative; the client-controlled metadata
        # is ignored entirely, even when it disagrees with the claim.
        pytest.param(
            {
                "gitlab_user_id": 42,
                "gitlab_global_user_id": "4242",
                "gitlab_subject_type": "human",
            },
            {
                "x-gitlab-user-id": "999",
                "x-gitlab-global-user-id": "9999",
                "x-gitlab-subject-type": "service_account",
            },
            {"user_id": "42", "global_user_id": "4242", "user_type": "human"},
            id="claims_win_over_metadata",
        ),
        pytest.param(
            {"gitlab_user_id": "77"},
            {},
            {"user_id": "77", "global_user_id": None, "user_type": None},
            id="claim_string_coerced",
        ),
        pytest.param(
            {"gitlab_user_id": 42.9},
            {},
            {"user_id": None, "global_user_id": None, "user_type": None},
            id="claim_float_rejected",
        ),
        pytest.param(
            {"gitlab_user_id": True},
            {},
            {"user_id": None, "global_user_id": None, "user_type": None},
            id="claim_bool_rejected",
        ),
        # While the claims roll out, requests whose claims are absent or
        # unusable fall back to the validated metadata.
        pytest.param(
            None,
            {
                "x-gitlab-user-id": "888",
                "x-gitlab-global-user-id": "8888",
                "x-gitlab-subject-type": "service_account",
            },
            {
                "user_id": "888",
                "global_user_id": "8888",
                "user_type": "service_account",
            },
            id="no_claims_fall_back_to_metadata",
        ),
        pytest.param(
            {"gitlab_user_id": "not-a-number"},
            {"x-gitlab-user-id": "888"},
            {"user_id": "888", "global_user_id": None, "user_type": None},
            id="invalid_claim_falls_back_to_metadata",
        ),
        pytest.param(
            {"gitlab_subject_type": "human"},
            {"x-gitlab-subject-type": "forged"},
            {"user_id": None, "global_user_id": None, "user_type": "human"},
            id="subject_type_metadata_ignored",
        ),
        pytest.param(
            None,
            {"x-gitlab-user-id": "forged-1"},
            {"user_id": None, "global_user_id": None, "user_type": None},
            id="forged_user_id_metadata_dropped",
        ),
        pytest.param(
            None,
            {"x-gitlab-user-id": "null", "x-gitlab-global-user-id": "undefined"},
            {"user_id": None, "global_user_id": None, "user_type": None},
            id="sentinel_metadata_rejected",
        ),
    ],
)
async def test_interceptor_user_identity_jwt_authoritative(
    interceptor,
    mock_continuation,
    extra_claims,
    metadata,
    expected,
):
    """user_id, global_user_id and user_type come from JWT extra claims when usable."""
    user = CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra=extra_claims,
        ),
    )
    full_metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-host-name": "test-gitlab-host",
        **metadata,
    }
    handler_call_details = create_handler_call_details(full_metadata)
    current_user.set(user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()
    assert event_context.user_id == expected["user_id"]
    assert event_context.global_user_id == expected["global_user_id"]
    assert event_context.user_type == expected["user_type"]


BILLING_SUBJECT_CLAIMS = {
    "gitlab_billing_subject_id": 88,
    "gitlab_billing_subject_global_user_id": "global-88",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "issuer, claims_realm, extra_claims, expected_id, expected_global_id",
    [
        pytest.param(
            "https://gitlab.com",
            "saas",
            BILLING_SUBJECT_CLAIMS,
            "88",
            "global-88",
            id="gitlab_com_signed",
        ),
        pytest.param(
            "gitlab-duo-workflow-service",
            "saas",
            {**BILLING_SUBJECT_CLAIMS, "gitlab_com_verified": True},
            "88",
            "global-88",
            id="dws_minted_for_gitlab_com",
        ),
        pytest.param(
            "gitlab-duo-workflow-service",
            "saas",
            BILLING_SUBJECT_CLAIMS,
            None,
            None,
            id="dws_minted_with_header_realm_ignored",
        ),
        pytest.param(
            "https://gitlab.com",
            "saas",
            {"gitlab_billing_subject_id": 88},
            "88",
            None,
            id="gitlab_com_partial_claims",
        ),
        pytest.param(
            "https://gitlab.com",
            "saas",
            {},
            None,
            None,
            id="gitlab_com_no_claims_metadata_ignored",
        ),
        pytest.param(
            "https://customers.gitlab.com",
            "self-managed",
            BILLING_SUBJECT_CLAIMS,
            None,
            None,
            id="self_managed_claims_with_saas_metadata_ignored",
        ),
        pytest.param(None, None, None, None, None, id="no_claims_metadata_ignored"),
    ],
)
async def test_interceptor_billing_subject_from_gitlab_com_claims_only(
    interceptor,
    mock_continuation,
    monkeypatch,
    issuer,
    claims_realm,
    extra_claims,
    expected_id,
    expected_global_id,
):
    monkeypatch.setenv("CLOUD_CONNECTOR_SERVICE_NAME", "gitlab-duo-workflow-service")
    monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL", "https://gitlab.com")
    claims = (
        UserClaims(
            scopes=[],
            subject="1234",
            issuer=issuer,
            gitlab_realm=claims_realm,
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra=extra_claims,
        )
        if extra_claims is not None
        else None
    )
    current_user.set(CloudConnectorUser(authenticated=True, claims=claims))
    handler_call_details = create_handler_call_details(
        {
            "x-gitlab-realm": "saas",
            "x-gitlab-instance-id": "test-instance-id",
            "x-gitlab-host-name": "test-gitlab-host",
            "x-gitlab-billing-subject-id": "99",
            "x-gitlab-billing-subject-global-user-id": "global-99",
        }
    )

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()
    assert event_context.billing_subject_id == expected_id
    assert event_context.billing_subject_global_user_id == expected_global_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "global_user_id_metadata, expected_global_user_id",
    [
        pytest.param("777", "777", id="valid"),
        pytest.param("null", None, id="null_sentinel"),
        pytest.param("undefined", None, id="undefined_sentinel"),
    ],
)
async def test_interceptor_global_user_id_filters_sentinels_from_authenticated_user(
    interceptor, mock_continuation, global_user_id_metadata, expected_global_user_id
):
    """`authenticate()` copies the raw metadata into `CloudConnectorUser.global_user_id`; sentinel values are still
    dropped."""
    user = CloudConnectorUser(
        authenticated=True,
        global_user_id=global_user_id_metadata,
        claims=UserClaims(
            scopes=[],
            subject="1234",
            gitlab_realm="saas",
            gitlab_instance_uid="00000000-1111-2222-3333-000000000000",
            extra={},
        ),
    )
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-global-user-id": global_user_id_metadata,
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert current_event_context.get().global_user_id == expected_global_user_id


@pytest.mark.asyncio
async def test_interceptor_bypass_auth_identity_falls_back_to_metadata(
    interceptor, mock_continuation
):
    """Auth-bypass paths carry no claims; validated metadata is used as before."""
    bypass_user = CloudConnectorUser(authenticated=True, is_debug=True, claims=None)
    metadata = {
        "x-gitlab-realm": "saas",
        "x-gitlab-instance-id": "test-instance-id",
        "x-gitlab-user-id": "888",
        "x-gitlab-global-user-id": "8888",
        "x-gitlab-subject-type": "human",
        "x-gitlab-host-name": "test-gitlab-host",
    }
    handler_call_details = create_handler_call_details(metadata)
    current_user.set(bypass_user)

    await interceptor.intercept_service(mock_continuation, handler_call_details)

    event_context = current_event_context.get()
    assert event_context.user_id == "888"
    assert event_context.global_user_id == "8888"
    assert event_context.user_type == "human"
