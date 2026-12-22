# pylint: disable=direct-environment-variable-reference
import base64
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
import structlog
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from duo_workflow_service.interceptors.authentication_interceptor import (
    AuthenticationInterceptor,
    current_user,
)
from lib.context.model import (
    model_boundary_ctx,
    paid_credit_models_allowed_ctx,
    stream_token_expires_at_ctx,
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


AUTH_BOUNDARY_GITLAB = "https://gitlab.example.com"


AUTH_BOUNDARY_CUSTOMERS_DOT = "https://customers.gitlab.com"


AUTH_BOUNDARY_CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [{"set_by": "acme", "policy_version": 7, "models": ["gpt_6_astra"]}],
}


AUTH_BOUNDARY_HEADER = json.dumps(
    {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM}, separators=(",", ":")
)


def _auth_boundary_user(issuer, extra=None, subject="instance-uuid"):
    # A SaaS token without a root namespace claim is refused before the boundary is read.
    return CloudConnectorUser(
        True,
        claims=UserClaims(
            scopes=["duo_agent_platform"],
            issuer=issuer,
            subject=subject,
            gitlab_realm="saas",
            extra={"gitlab_root_namespace_id": 1, **(extra or {})},
        ),
    )


async def _auth_boundary_resolve(
    mock_config,
    user,
    method="/DuoWorkflow/ExecuteWorkflow",
    header=AUTH_BOUNDARY_HEADER,
):
    """The boundary the call sees, with x-gitlab-model-boundary set beside the token unless ``header`` is None."""
    details = MagicMock()
    details.method = method
    details.invocation_metadata = (("authorization", "bearer test-token"),) + (
        () if header is None else (("x-gitlab-model-boundary", header),)
    )
    seen = {}

    async def continuation(_):
        seen["boundary"] = model_boundary_ctx.get()

    model_boundary_ctx.set(None)
    with (
        patch.dict(
            os.environ,
            {
                "DUO_WORKFLOW_AUTH__ENABLED": "true",
                "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": AUTH_BOUNDARY_GITLAB,
            },
        ),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
            return_value=True,
        ),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
            return_value=(user, None),
        ),
    ):
        await AuthenticationInterceptor(mock_config).intercept_service(
            continuation, details
        )
    return seen["boundary"]


class TestAuthenticationInterceptorModelBoundary:
    """The model boundary resolved once in the Duo Workflow Service authentication interceptor."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "user",
        [
            pytest.param(
                _auth_boundary_user(
                    AUTH_BOUNDARY_GITLAB, {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM}
                ),
                id="person",
            ),
            pytest.param(
                _auth_boundary_user(
                    AUTH_BOUNDARY_GITLAB,
                    {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM},
                    subject="service-account",
                ),
                id="service-account",
            ),
            pytest.param(
                _auth_boundary_user(
                    "gitlab-duo-workflow-service",
                    {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM},
                ),
                id="dws-minted-token",
            ),
        ],
    )
    async def test_every_caller_gets_the_claim(self, mock_config, user):
        boundary = await _auth_boundary_resolve(mock_config, user)

        assert not boundary.malformed
        assert [level.set_by for level in boundary.levels] == ["acme"]
        assert boundary.levels[0].models == {"gpt_6_astra"}

    @pytest.mark.asyncio
    async def test_the_header_beside_a_customers_dot_token_is_the_boundary(
        self, mock_config
    ):
        boundary = await _auth_boundary_resolve(
            mock_config, _auth_boundary_user(AUTH_BOUNDARY_CUSTOMERS_DOT)
        )

        assert not boundary.malformed
        assert [(level.set_by, level.policy_version) for level in boundary.levels] == [
            ("acme", 7)
        ]
        assert boundary.levels[0].models == {"gpt_6_astra"}

    @pytest.mark.asyncio
    async def test_a_customers_dot_token_without_the_header_carries_no_boundary(
        self,
        mock_config,
    ):
        assert (
            await _auth_boundary_resolve(
                mock_config,
                _auth_boundary_user(AUTH_BOUNDARY_CUSTOMERS_DOT),
                header=None,
            )
            is None
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "issuer",
        [
            pytest.param(AUTH_BOUNDARY_GITLAB, id="instance-signed"),
            pytest.param("gitlab-duo-workflow-service", id="dws-issued"),
            pytest.param("gitlab-ai-gateway", id="gateway-issued"),
        ],
    )
    async def test_the_header_is_never_read_for_any_other_issuer(
        self, mock_config, issuer
    ):
        assert (
            await _auth_boundary_resolve(mock_config, _auth_boundary_user(issuer))
            is None
        )

        other = {
            **AUTH_BOUNDARY_CLAIM,
            "levels": [{"set_by": "acme", "policy_version": 9}],
        }
        boundary = await _auth_boundary_resolve(
            mock_config, _auth_boundary_user(issuer, {"gitlab_model_boundary": other})
        )

        assert [level.policy_version for level in boundary.levels] == [9]
        assert boundary.levels[0].models == frozenset()

    @pytest.mark.asyncio
    async def test_an_issuer_that_is_both_reads_its_claim_and_otherwise_the_header(
        self,
        mock_config,
    ):
        claim = {
            **AUTH_BOUNDARY_CLAIM,
            "levels": [{"set_by": "acme", "policy_version": 9}],
        }
        with patch.dict(
            os.environ,
            {"DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL": AUTH_BOUNDARY_GITLAB},
        ):
            with_claim = await _auth_boundary_resolve(
                mock_config,
                _auth_boundary_user(
                    AUTH_BOUNDARY_GITLAB, {"gitlab_model_boundary": claim}
                ),
            )
            without_claim = await _auth_boundary_resolve(
                mock_config, _auth_boundary_user(AUTH_BOUNDARY_GITLAB)
            )

        assert [level.policy_version for level in with_claim.levels] == [9]
        assert [level.policy_version for level in without_claim.levels] == [7]
        assert without_claim.levels[0].models == {"gpt_6_astra"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "header",
        [
            pytest.param("not json", id="not-json"),
        ],
    )
    async def test_a_header_that_cannot_be_read_denies_everything(
        self, mock_config, header
    ):
        boundary = await _auth_boundary_resolve(
            mock_config, _auth_boundary_user(AUTH_BOUNDARY_CUSTOMERS_DOT), header=header
        )

        assert boundary.malformed

    @pytest.mark.asyncio
    async def test_a_health_check_carries_no_boundary(self, mock_config):
        boundary = await _auth_boundary_resolve(
            mock_config,
            _auth_boundary_user(
                AUTH_BOUNDARY_GITLAB, {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM}
            ),
            method="/grpc.health.v1.Health/Check",
        )

        assert boundary is None


def _auth_expiry_token(payload):
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"header.{body}.signature"


async def _auth_stream_token_expiry(mock_config, user, token):
    """The token expiry the call sees for a stream opened with ``token``."""
    details = MagicMock()
    details.method = "/DuoWorkflow/ExecuteWorkflow"
    details.invocation_metadata = (("authorization", f"bearer {token}"),)
    seen = {}

    async def continuation(_):
        seen["expires_at"] = stream_token_expires_at_ctx.get()

    stream_token_expires_at_ctx.set(None)
    with (
        patch.dict(
            os.environ,
            {
                "DUO_WORKFLOW_AUTH__ENABLED": "true",
                "DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL": AUTH_BOUNDARY_GITLAB,
            },
        ),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
            return_value=True,
        ),
        patch(
            "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
            return_value=(user, None),
        ),
    ):
        await AuthenticationInterceptor(mock_config).intercept_service(
            continuation, details
        )
    return seen["expires_at"]


class TestAuthenticationInterceptorStreamTokenExpiry:
    """A governed stream records when the token it opened with expires, so ExecuteWorkflow can end it then."""

    GOVERNED = _auth_boundary_user(
        AUTH_BOUNDARY_GITLAB, {"gitlab_model_boundary": AUTH_BOUNDARY_CLAIM}
    )

    @pytest.mark.asyncio
    async def test_governed_stream_records_the_token_expiry(self, mock_config):
        token = _auth_expiry_token({"exp": 1_795_440_000, "iat": 1_795_436_400})

        assert (
            await _auth_stream_token_expiry(mock_config, self.GOVERNED, token)
            == 1_795_440_000
        )

    @pytest.mark.asyncio
    async def test_stream_without_a_boundary_has_no_expiry(self, mock_config):
        user = _auth_boundary_user(AUTH_BOUNDARY_GITLAB, None)
        token = _auth_expiry_token({"exp": 1_795_440_000})

        assert await _auth_stream_token_expiry(mock_config, user, token) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "token",
        [
            pytest.param(_auth_expiry_token({"iat": 1_795_436_400}), id="no-exp"),
            pytest.param(_auth_expiry_token({"exp": "soon"}), id="exp-not-an-int"),
            pytest.param(_auth_expiry_token({"exp": True}), id="exp-a-boolean"),
            pytest.param("not-a-jwt", id="not-a-jwt"),
        ],
    )
    async def test_unreadable_expiry_on_a_governed_stream_counts_as_passed(
        self, mock_config, token
    ):
        assert await _auth_stream_token_expiry(mock_config, self.GOVERNED, token) == 0


ORG_UUID = "5a3c7a4e-0000-4000-8000-000000000001"


@patch.dict(os.environ, {"DUO_WORKFLOW_AUTH__ENABLED": "true"})
@patch(
    "duo_workflow_service.interceptors.authentication_interceptor.cloud_connector_ready",
    return_value=True,
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            UserClaims(
                gitlab_realm="saas",
                gitlab_organization_uuid=ORG_UUID,
                extra={"gitlab_root_namespace_id": "77"},
            ),
            {"gitlab_organization_uuid": ORG_UUID},
            id="saas",
        ),
        pytest.param(
            UserClaims(
                gitlab_realm="self-managed",
                gitlab_instance_uid="uid",
                gitlab_organization_uuid=ORG_UUID,
            ),
            {"gitlab_organization_uuid": ORG_UUID, "gitlab_instance_uid": "uid"},
            id="self_managed_with_instance_uid",
        ),
        pytest.param(
            UserClaims(gitlab_realm="saas", extra={"gitlab_root_namespace_id": "77"}),
            {},
            id="no_claim",
        ),
        pytest.param(
            UserClaims(
                gitlab_realm="self-managed",
                issuer="https://customers.gitlab.com",
                gitlab_organization_uuid=ORG_UUID,
            ),
            {},
            id="self_managed_without_a_trusted_instance_id",
        ),
    ],
)
async def test_intercept_service_binds_the_verified_organization_to_the_log_context(
    _mock_cloud_connector_ready,
    mock_continuation,
    handler_call_details,
    mock_config,
    claims,
    expected,
):
    structlog.contextvars.clear_contextvars()
    seen = []
    mock_continuation.side_effect = lambda _details: seen.append(
        structlog.contextvars.get_contextvars()
    )
    try:
        with patch(
            "duo_workflow_service.interceptors.authentication_interceptor.authenticate",
            return_value=(CloudConnectorUser(True, claims=claims), None),
        ):
            interceptor = AuthenticationInterceptor(mock_config)
            await interceptor.intercept_service(mock_continuation, handler_call_details)
    finally:
        structlog.contextvars.clear_contextvars()

    assert seen == [expected]
