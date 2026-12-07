# pylint: disable=direct-environment-variable-reference
import os
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from duo_workflow_service.interceptors.authentication_interceptor import (
    AuthenticationInterceptor,
    current_user,
)
from lib.context.model import (
    paid_credit_models_allowed_ctx,
)


@pytest.fixture(name="mock_continuation")
def mock_continuation_fixture():
    return AsyncMock()


@pytest.fixture(name="handler_call_details")
def handler_call_details_fixture():
    mock_details = MagicMock()
    mock_details.invocation_metadata = (
        ("authorization", "bearer test-token"),
        ("x-gitlab-authentication-type", "oidc"),
        ("x-gitlab-realm", "test-realm"),
        ("x-gitlab-instance-id", "test-instance-id"),
        ("x-gitlab-global-user-id", "test-global-user-id"),
    )
    return mock_details


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
    return_value=(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm="test-realm")),
        None,
    ),
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.parametrize(
    "method",
    ["/grpc.health.v1.Health/Check", "/grpc.health.v1.Health/Watch"],
)
@pytest.mark.asyncio
async def test_intercept_service_health_check_prefetches_keys_but_bypasses_auth(
    mock_cloud_connector_ready,
    mock_authenticate,
    method,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    interceptor = AuthenticationInterceptor(mock_config)
    handler_call_details.method = method
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    mock_continuation.assert_awaited_once_with(handler_call_details)
    mock_cloud_connector_ready.assert_called_once()
    # Verify authenticate was called with bypass_auth=True for health checks
    mock_authenticate.assert_called_once_with({}, None, bypass_auth=True)


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
    return_value=(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm="test-realm")),
        None,
    ),
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.parametrize(
    "method",
    [
        "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
    ],
)
@pytest.mark.asyncio
async def test_intercept_service_reflection_prefetches_keys_but_bypasses_auth_when_enabled(
    mock_cloud_connector_ready,
    mock_authenticate,
    method,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    interceptor = AuthenticationInterceptor(mock_config, reflection_enabled=True)
    handler_call_details.method = method
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    mock_continuation.assert_awaited_once_with(handler_call_details)
    mock_cloud_connector_ready.assert_called_once()
    # Verify authenticate was called with bypass_auth=True for reflection methods
    mock_authenticate.assert_called_once_with({}, None, bypass_auth=True)


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@pytest.mark.parametrize(
    "method",
    [
        "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
    ],
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
    return_value=(None, MagicMock(error_message="No authorization header presented")),
)
@pytest.mark.asyncio
async def test_intercept_service_reflection_requires_auth_by_default(
    mock_cloud_connector_ready,
    _mock_authenticate,
    method,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    interceptor = AuthenticationInterceptor(mock_config)
    handler_call_details.method = method
    handler_call_details.invocation_metadata = ()
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    mock_continuation.assert_not_awaited()
    mock_cloud_connector_ready.assert_called_once()


@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
    return_value=(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm="test-realm")),
        None,
    ),
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
async def test_intercept_service_auth_enabled_by_default(
    mock_cloud_connector_ready,
    _mock_authenticate,
    monkeypatch,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    """Auth is enabled when DUO_WORKFLOW_AUTH__ENABLED is not set."""
    monkeypatch.delenv("DUO_WORKFLOW_AUTH__ENABLED", raising=False)
    interceptor = AuthenticationInterceptor(mock_config)
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    mock_cloud_connector_ready.assert_called_once()


@pytest.mark.parametrize("auth_enabled_value", ["false", "False", "FALSE"])
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
async def test_intercept_service_auth_disabled(
    mock_cloud_connector_ready,
    auth_enabled_value,
    monkeypatch,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    monkeypatch.setenv("DUO_WORKFLOW_AUTH__ENABLED", auth_enabled_value)
    interceptor = AuthenticationInterceptor(mock_config)
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    user = current_user.get()
    assert user.is_authenticated
    assert user.is_debug
    mock_cloud_connector_ready.assert_not_called()


@patch.dict(
    os.environ,
    {
        "DUO_WORKFLOW_AUTH__ENABLED": "true",
        "CLOUD_CONNECTOR_SERVICE_NAME": "gitlab-duo-workflow-service",
    },
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
    return_value=(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm="test-realm")),
        None,
    ),
)
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
async def test_intercept_service_auth_enabled(
    mock_cloud_connector_ready,
    _mock_authenticate,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    interceptor = AuthenticationInterceptor(mock_config)
    await interceptor.intercept_service(mock_continuation, handler_call_details)
    user = current_user.get()
    assert user.is_authenticated
    mock_cloud_connector_ready.assert_called_once()


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims",
    [
        pytest.param(None, id="no_extra_claims"),
        pytest.param({}, id="empty_extra_claims"),
        pytest.param({"gitlab_root_namespace_id": None}, id="claim_is_none"),
        pytest.param(
            {"gitlab_root_namespace_id": "not-a-number"}, id="claim_is_invalid"
        ),
        pytest.param({"gitlab_root_namespace_id": True}, id="claim_is_bool"),
        pytest.param({"gitlab_root_namespace_id": 0}, id="claim_is_zero"),
        pytest.param({"gitlab_root_namespace_id": -1}, id="claim_is_negative"),
    ],
)
async def test_intercept_service_rejects_saas_without_root_namespace_id(
    _mock_cloud_connector_ready,
    mock_continuation,
    handler_call_details,
    mock_config,
    extra_claims,
):
    with patch(
        "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
        return_value=(
            CloudConnectorUser(
                True, claims=UserClaims(gitlab_realm="saas", extra=extra_claims)
            ),
            None,
        ),
    ):
        interceptor = AuthenticationInterceptor(mock_config)
        handler = await interceptor.intercept_service(
            mock_continuation, handler_call_details
        )

    context = AsyncMock()
    assert handler.unary_unary is not None
    await handler.unary_unary(None, context)

    mock_continuation.assert_not_awaited()
    context.abort.assert_awaited_once_with(
        grpc.StatusCode.UNAUTHENTICATED,
        "SaaS token is missing a valid gitlab_root_namespace_id claim",
    )


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_claims",
    [
        pytest.param({"gitlab_root_namespace_id": 42}, id="claim_integer"),
        pytest.param({"gitlab_root_namespace_id": "77"}, id="claim_string"),
    ],
)
async def test_intercept_service_accepts_saas_with_root_namespace_id(
    _mock_cloud_connector_ready,
    mock_continuation,
    handler_call_details,
    mock_config,
    extra_claims,
):
    with patch(
        "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
        return_value=(
            CloudConnectorUser(
                True, claims=UserClaims(gitlab_realm="saas", extra=extra_claims)
            ),
            None,
        ),
    ):
        interceptor = AuthenticationInterceptor(mock_config)
        await interceptor.intercept_service(mock_continuation, handler_call_details)

    mock_continuation.assert_awaited_once()


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
async def test_intercept_service_accepts_non_saas_without_root_namespace_id(
    _mock_cloud_connector_ready,
    mock_continuation,
    handler_call_details,
    mock_config,
):
    with patch(
        "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
        return_value=(
            CloudConnectorUser(
                True, claims=UserClaims(gitlab_realm="self-managed", extra=None)
            ),
            None,
        ),
    ):
        interceptor = AuthenticationInterceptor(mock_config)
        await interceptor.intercept_service(mock_continuation, handler_call_details)

    mock_continuation.assert_awaited_once()


@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.parametrize(
    ("config_values", "portal_url", "expects_customers_dot"),
    [
        pytest.param({}, None, True, id="saas_default_url"),
        pytest.param({}, "https://cdot.example.com", True, id="saas_explicit"),
        pytest.param(
            {"custom_models": {"enabled": True}},
            None,
            False,
            id="self_hosted_default_url",
        ),
        pytest.param(
            {"custom_models": {"enabled": True}},
            "",
            False,
            id="self_hosted_empty_url",
        ),
        pytest.param(
            {"custom_models": {"enabled": True}},
            "https://cdot.example.com",
            True,
            id="self_hosted_explicit",
        ),
        pytest.param(
            {"custom_models": {"enabled": True}},
            "https://customers.gitlab.com",
            True,
            id="self_hosted_explicit_default_value",
        ),
    ],
)
def test_oidc_customers_dot_provider(
    _mock_cloud_connector_ready,
    monkeypatch,
    mock_config,
    portal_url,
    expects_customers_dot,
):
    monkeypatch.setenv("DUO_WORKFLOW_AUTH__ENABLED", "true")
    monkeypatch.setenv(
        "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL", "https://gitlab.example.com"
    )
    if portal_url is None:
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
    else:
        monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", portal_url)

    interceptor = AuthenticationInterceptor(mock_config)

    expected = {"Gitlab": "https://gitlab.example.com"}
    if expects_customers_dot:
        expected["CustomersDot"] = portal_url or "https://customers.gitlab.com"

    providers = interceptor.oidc_auth_provider.providers
    assert providers[1].oidc_providers == expected


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_claims", "expected"),
    [
        pytest.param({"gitlab_paid_credit_models_allowed": False}, False, id="false"),
        pytest.param({"gitlab_paid_credit_models_allowed": True}, True, id="true"),
        pytest.param({}, None, id="no_claim"),
        pytest.param(None, None, id="no_extra_claims"),
    ],
)
async def test_intercept_service_sets_paid_credit_models_allowed(
    _mock_cloud_connector_ready,
    mock_continuation,
    handler_call_details,
    mock_config,
    extra_claims,
    expected,
):
    seen = []
    mock_continuation.side_effect = lambda _details: seen.append(
        paid_credit_models_allowed_ctx.get()
    )
    with patch(
        "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
        return_value=(
            CloudConnectorUser(
                True, claims=UserClaims(gitlab_realm="self-managed", extra=extra_claims)
            ),
            None,
        ),
    ):
        interceptor = AuthenticationInterceptor(mock_config)
        await interceptor.intercept_service(mock_continuation, handler_call_details)

    assert seen == [expected]
