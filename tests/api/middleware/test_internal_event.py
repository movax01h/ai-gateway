import json
from unittest.mock import AsyncMock, patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from starlette.requests import Request
from starlette_context import context, request_cycle_context

from ai_gateway.api.middleware.headers import (
    X_GITLAB_CLIENT_NAME,
    X_GITLAB_CLIENT_TYPE,
    X_GITLAB_CLIENT_VERSION,
    X_GITLAB_DEPLOYMENT_TYPE,
    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER,
    X_GITLAB_FEATURE_ENABLEMENT_TYPE_HEADER,
    X_GITLAB_GLOBAL_USER_ID_HEADER,
    X_GITLAB_HOST_NAME_HEADER,
    X_GITLAB_INSTANCE_ID_HEADER,
    X_GITLAB_INTERFACE,
    X_GITLAB_NAMESPACE_ID,
    X_GITLAB_ORGANIZATION_ID,
    X_GITLAB_PROJECT_ID,
    X_GITLAB_REALM_HEADER,
    X_GITLAB_ROOT_NAMESPACE_ID,
    X_GITLAB_SAAS_DUO_PRO_NAMESPACE_IDS_HEADER,
    X_GITLAB_SUBJECT_TYPE,
    X_GITLAB_TEAM_MEMBER_HEADER,
    X_GITLAB_TRACKING_CONTEXT,
    X_GITLAB_USER_ID_HEADER,
    X_GITLAB_VERSION_HEADER,
)
from ai_gateway.api.middleware.internal_event import InternalEventMiddleware
from ai_gateway.config import get_config
from lib.context import StarletteUser
from lib.internal_events import EventContext


@pytest.fixture(name="internal_event_middleware")
def internal_event_middleware_fixture(mock_app):
    return InternalEventMiddleware(
        mock_app, skip_endpoints=["/health"], environment="test"
    )


@pytest.mark.asyncio
async def test_middleware_non_http_request(internal_event_middleware):
    scope = {"type": "websocket"}
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)
        mock_event_context.set.assert_not_called()

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
async def test_middleware_skip_path(internal_event_middleware):
    request = Request(
        {
            "type": "http",
            "path": "/health",
            "headers": [],
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)
        mock_event_context.set.assert_not_called()

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("jwt_realm", ["saas"], indirect=True)
async def test_middleware_set_context(internal_event_middleware, user):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (b"user-agent", b"TestAgent"),
                (X_GITLAB_REALM_HEADER.lower().encode(), b"saas"),
                (X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"test-instance"),
                (X_GITLAB_HOST_NAME_HEADER.lower().encode(), b"test-host"),
                (X_GITLAB_VERSION_HEADER.lower().encode(), b"test-version"),
                (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"123"),
                (X_GITLAB_TEAM_MEMBER_HEADER.lower().encode(), b"true"),
                (X_GITLAB_FEATURE_ENABLEMENT_TYPE_HEADER.lower().encode(), b"duo_pro"),
                (X_GITLAB_CLIENT_NAME.lower().encode(), b"vscode"),
                (X_GITLAB_CLIENT_TYPE.lower().encode(), b"ide"),
                (X_GITLAB_CLIENT_VERSION.lower().encode(), b"1.97.0"),
                (X_GITLAB_INTERFACE.lower().encode(), b"duo_chat"),
                (X_GITLAB_NAMESPACE_ID.lower().encode(), b""),
                (X_GITLAB_PROJECT_ID.lower().encode(), b"456"),
                (X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(), b""),
                (X_GITLAB_SUBJECT_TYPE.lower().encode(), b"service_account"),
                (X_GITLAB_ORGANIZATION_ID.lower().encode(), b"1337"),
            ],
            "user": user,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
        patch(
            "ai_gateway.api.middleware.internal_event.tracked_internal_events"
        ) as mock_tracked_internal_events,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm="saas",
            instance_id="test-instance",
            unique_instance_id="unique-instance-uid",
            host_name="test-host",
            instance_version="test-version",
            global_user_id="123",
            is_gitlab_team_member="true",
            feature_enablement_type="duo_pro",
            client_name="vscode",
            client_version="1.97.0",
            client_type="ide",
            interface="duo_chat",
            organization_id=1337,
            project_id=456,
            feature_enabled_by_namespace_ids=[],
            user_type="service_account",
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)
        mock_tracked_internal_events.set.assert_called_once_with(set())
        assert context["tracked_internal_events"] == []

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


def test_x_gitlab_subject_type_constant_value():
    """Lock the canonical header name to catch typos in the constant."""
    assert X_GITLAB_SUBJECT_TYPE == "X-Gitlab-Subject-Type"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_value,expected_extra",
    [
        (None, {}),
        (
            b'{"distribution": "npm", "execution_environment": "CI"}',
            {"distribution": "npm", "execution_environment": "CI"},
        ),
        (
            b'{"distribution": "glab", "future_key": "value"}',
            {"distribution": "glab", "future_key": "value"},
        ),
        (b"not-json", {}),
        (b'["not", "an", "object"]', {}),
        (b"", {}),
    ],
)
async def test_middleware_forwards_tracking_context_into_extra(
    internal_event_middleware, user, header_value, expected_extra
):
    """The x-gitlab-tracking-context header is parsed and merged into extra."""
    headers: list[tuple[bytes, bytes]] = [
        (X_GITLAB_REALM_HEADER.lower().encode(), b"test-realm"),
        (X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"test-instance"),
        (X_GITLAB_HOST_NAME_HEADER.lower().encode(), b"test-host"),
        (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"test-user"),
    ]
    if header_value is not None:
        headers.append((X_GITLAB_TRACKING_CONTEXT.lower().encode(), header_value))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": user,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.extra == expected_extra


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_value,expected",
    [
        (b"human", "human"),
        (b"service_account", "service_account"),
        (b"bot", "bot"),
        (b"", None),
        (None, None),
    ],
)
async def test_middleware_propagates_subject_type_header(
    internal_event_middleware, user, header_value, expected
):
    """The x-gitlab-subject-type header is validated and propagated to EventContext.user_type."""
    headers: list[tuple[bytes, bytes]] = [
        (X_GITLAB_REALM_HEADER.lower().encode(), b"test-realm"),
        (X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"test-instance"),
        (X_GITLAB_HOST_NAME_HEADER.lower().encode(), b"test-host"),
        (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"test-user"),
    ]
    if header_value is not None:
        headers.append((X_GITLAB_SUBJECT_TYPE.lower().encode(), header_value))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": user,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.user_type == expected


@pytest.mark.asyncio
async def test_middleware_logs_per_field_warning_when_required_fields_missing(
    internal_event_middleware,
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [],
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.internal_events.context_validator.log") as mock_log,
    ):
        await internal_event_middleware(scope, receive, send)

        # One warning per missing required field
        warning_fields = {
            c[1]["missing_field"] for c in mock_log.warning.call_args_list
        }
        assert {
            "realm",
            "instance_id",
            "global_user_id",
            "host_name",
            "unique_instance_id",
            "deployment_type",
        }.issubset(warning_fields)

        # Each call has the right structure
        for c in mock_log.warning.call_args_list:
            assert c[0][0] == "Internal event context missing required field"
            assert c[1]["field_type"] == "required"
            assert c[1]["endpoint"] == "/api/endpoint"
            assert "correlation_id" in c[1]


@pytest.mark.asyncio
async def test_middleware_logs_per_field_info_when_contextual_fields_missing(
    internal_event_middleware, user
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_REALM_HEADER.lower().encode(), b"saas"),
                (X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"inst-123"),
                (X_GITLAB_HOST_NAME_HEADER.lower().encode(), b"gitlab.com"),
                (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"456"),
                (X_GITLAB_DEPLOYMENT_TYPE.lower().encode(), b".com"),
                (X_GITLAB_PROJECT_ID.lower().encode(), b"42"),
                (X_GITLAB_NAMESPACE_ID.lower().encode(), b"7"),
            ],
            "user": user,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.internal_events.context_validator.log") as mock_log,
    ):
        await internal_event_middleware(scope, receive, send)

        # No warnings — all required fields present
        mock_log.warning.assert_not_called()

        # One info per missing contextual field
        info_fields = {c[1]["missing_field"] for c in mock_log.info.call_args_list}
        # feature_enabled_by_namespace_ids defaults to [] (not None) so it's not missing
        assert "is_gitlab_team_member" in info_fields
        assert "ultimate_parent_namespace_id" in info_fields

        for c in mock_log.info.call_args_list:
            assert c[0][0] == "Internal event context missing contextual field"
            assert c[1]["field_type"] == "contextual"


@pytest.mark.asyncio
async def test_middleware_no_logs_when_all_fields_present(
    internal_event_middleware, user
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_REALM_HEADER.lower().encode(), b"saas"),
                (X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"inst-123"),
                (X_GITLAB_HOST_NAME_HEADER.lower().encode(), b"gitlab.com"),
                (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"456"),
                (X_GITLAB_DEPLOYMENT_TYPE.lower().encode(), b".com"),
                (
                    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER.lower().encode(),
                    b"1,2",
                ),
                (X_GITLAB_TEAM_MEMBER_HEADER.lower().encode(), b"true"),
                (X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(), b"99"),
                (X_GITLAB_PROJECT_ID.lower().encode(), b"42"),
                (X_GITLAB_NAMESPACE_ID.lower().encode(), b"7"),
            ],
            "user": user,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.internal_events.context_validator.log") as mock_log,
    ):
        await internal_event_middleware(scope, receive, send)

        mock_log.warning.assert_not_called()
        mock_log.info.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected",
    [
        (
            [
                (
                    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER.lower().encode(),
                    b"1,2,3",
                )
            ],
            [1, 2, 3],
        ),
        (
            [
                (
                    X_GITLAB_SAAS_DUO_PRO_NAMESPACE_IDS_HEADER.lower().encode(),
                    b"4,5,6",
                )
            ],
            [4, 5, 6],
        ),
        (
            [
                (
                    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER.lower().encode(),
                    b"",
                )
            ],
            [],
        ),
        (
            [
                (
                    X_GITLAB_FEATURE_ENABLED_BY_NAMESPACE_IDS_HEADER.lower().encode(),
                    b"1,2,a",
                )
            ],
            [1, 2],
        ),
    ],
)
async def test_middleware_set_context_feature_enabled_by_namespace_ids(
    internal_event_middleware, headers, expected
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm=None,
            instance_id=None,
            unique_instance_id=None,
            host_name=None,
            instance_version=None,
            global_user_id=None,
            is_gitlab_team_member=None,
            feature_enablement_type=None,
            feature_enabled_by_namespace_ids=expected,
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected",
    [
        (
            [
                (
                    X_GITLAB_NAMESPACE_ID.lower().encode(),
                    b"",
                )
            ],
            None,
        ),
        (
            [
                (
                    X_GITLAB_NAMESPACE_ID.lower().encode(),
                    b"123",
                )
            ],
            123,
        ),
        (
            [
                (
                    X_GITLAB_NAMESPACE_ID.lower().encode(),
                    b"null",
                )
            ],
            None,
        ),
    ],
)
async def test_middleware_set_context_namespace_id(
    internal_event_middleware, headers, expected
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm=None,
            instance_id=None,
            namespace_id=int(expected) if expected else None,
            unique_instance_id=None,
            host_name=None,
            instance_version=None,
            global_user_id=None,
            is_gitlab_team_member=None,
            feature_enablement_type=None,
            feature_enabled_by_namespace_ids=[],
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected",
    [
        (
            [
                (
                    X_GITLAB_PROJECT_ID.lower().encode(),
                    b"",
                )
            ],
            None,
        ),
        (
            [
                (
                    X_GITLAB_PROJECT_ID.lower().encode(),
                    b"789",
                )
            ],
            789,
        ),
        (
            [
                (
                    X_GITLAB_PROJECT_ID.lower().encode(),
                    b"null",
                )
            ],
            None,
        ),
    ],
)
async def test_middleware_set_context_project_id(
    internal_event_middleware, headers, expected
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm=None,
            instance_id=None,
            project_id=int(expected) if expected else None,
            unique_instance_id=None,
            host_name=None,
            instance_version=None,
            global_user_id=None,
            is_gitlab_team_member=None,
            feature_enablement_type=None,
            feature_enabled_by_namespace_ids=[],
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected",
    [
        (
            [
                (
                    X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(),
                    b"",
                )
            ],
            None,
        ),
        (
            [
                (
                    X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(),
                    b"999",
                )
            ],
            999,
        ),
        (
            [
                (
                    X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(),
                    b"null",
                )
            ],
            None,
        ),
    ],
)
async def test_middleware_set_context_root_namespace_id(
    internal_event_middleware, headers, expected
):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm=None,
            instance_id=None,
            ultimate_parent_namespace_id=int(expected) if expected else None,
            unique_instance_id=None,
            host_name=None,
            instance_version=None,
            global_user_id=None,
            is_gitlab_team_member=None,
            feature_enablement_type=None,
            feature_enabled_by_namespace_ids=[],
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwt_extra, user_id_header, global_user_id_header, subject_type_header, expected_user_id, expected_global_user_id, expected_user_type",
    [
        # For SaaS, a usable JWT claim is authoritative; the headers are
        # ignored entirely, even when they disagree with the claim.
        pytest.param(
            {
                "gitlab_user_id": 42,
                "gitlab_global_user_id": "4242",
                "gitlab_subject_type": "human",
            },
            b"999",
            b"9999",
            b"service_account",
            "42",
            "4242",
            "human",
            id="saas_claims_win_over_headers",
        ),
        pytest.param(
            {"gitlab_user_id": "77"},
            None,
            None,
            None,
            "77",
            None,
            None,
            id="saas_claim_string_coerced",
        ),
        pytest.param(
            {"gitlab_user_id": 42.9},
            None,
            None,
            None,
            None,
            None,
            None,
            id="saas_claim_float_rejected",
        ),
        pytest.param(
            {"gitlab_user_id": True},
            None,
            None,
            None,
            None,
            None,
            None,
            id="saas_claim_bool_rejected",
        ),
        # While the claims roll out, SaaS requests whose claims are absent or
        # unusable fall back to the validated headers.
        pytest.param(
            {},
            b"888",
            b"8888",
            b"service_account",
            "888",
            "8888",
            "service_account",
            id="saas_missing_claims_fall_back_to_headers",
        ),
        # Global user IDs are opaque strings, not decimal integers.
        pytest.param(
            {"gitlab_global_user_id": "test-global-user-id"},
            None,
            b"9999",
            None,
            None,
            "test-global-user-id",
            None,
            id="saas_opaque_global_user_id_claim",
        ),
        pytest.param(
            None,
            None,
            b"test-global-user-id",
            None,
            None,
            "test-global-user-id",
            None,
            id="no_claims_opaque_global_user_id_header",
        ),
        pytest.param(
            {"gitlab_user_id": "not-a-number"},
            b"888",
            None,
            None,
            "888",
            None,
            None,
            id="saas_invalid_claim_falls_back_to_header",
        ),
        pytest.param(
            {"gitlab_subject_type": "human"},
            None,
            None,
            b"forged",
            None,
            None,
            "human",
            id="saas_subject_type_header_ignored",
        ),
        pytest.param(
            {"gitlab_subject_type": ""},
            None,
            None,
            b"service_account",
            None,
            None,
            "service_account",
            id="saas_empty_subject_type_claim_falls_back_to_header",
        ),
        pytest.param(
            None,
            b"888",
            b"8888",
            b"human",
            "888",
            "8888",
            "human",
            id="no_claims_uses_headers",
        ),
        pytest.param(
            None,
            b"forged-1",
            None,
            None,
            None,
            None,
            None,
            id="no_claims_forged_user_id_header_dropped",
        ),
        pytest.param(
            None, None, None, None, None, None, None, id="no_claims_no_headers"
        ),
        # Non-decimal header values are rejected even without claims.
        pytest.param(
            None,
            b"null",
            b"undefined",
            b"",
            None,
            None,
            None,
            id="no_claims_sentinel_headers",
        ),
    ],
)
async def test_middleware_user_identity_jwt_authoritative_for_saas(
    internal_event_middleware,
    jwt_extra,
    user_id_header,
    global_user_id_header,
    subject_type_header,
    expected_user_id,
    expected_global_user_id,
    expected_user_type,
):
    claims = (
        UserClaims(
            gitlab_realm="saas",
            scopes=[],
            gitlab_instance_uid="test-uid",
            issuer="",
            extra=jwt_extra,
        )
        if jwt_extra is not None
        else None
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    headers: list[tuple[bytes, bytes]] = []
    if user_id_header is not None:
        headers.append((X_GITLAB_USER_ID_HEADER.lower().encode(), user_id_header))
    if global_user_id_header is not None:
        headers.append(
            (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), global_user_id_header)
        )
    if subject_type_header is not None:
        headers.append((X_GITLAB_SUBJECT_TYPE.lower().encode(), subject_type_header))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.user_id == expected_user_id
        assert set_context.global_user_id == expected_global_user_id
        assert set_context.user_type == expected_user_type


@pytest.mark.asyncio
async def test_middleware_user_identity_claims_ignored_for_non_saas(
    internal_event_middleware,
):
    """Claims are only authoritative for the SaaS realm; other realms use headers."""
    claims = UserClaims(
        gitlab_realm="self-managed",
        scopes=[],
        gitlab_instance_uid="test-uid",
        issuer="",
        extra={
            "gitlab_user_id": 42,
            "gitlab_global_user_id": "4242",
            "gitlab_subject_type": "human",
        },
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_USER_ID_HEADER.lower().encode(), b"99"),
                (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"9999"),
                (X_GITLAB_SUBJECT_TYPE.lower().encode(), b"service_account"),
            ],
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.user_id == "99"
        assert set_context.global_user_id == "9999"
        assert set_context.user_type == "service_account"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "realm, jwt_extra, expected_id, expected_global_id",
    [
        pytest.param(
            "saas",
            {
                "gitlab_billing_subject_id": 88,
                "gitlab_billing_subject_global_user_id": "global-88",
            },
            "88",
            "global-88",
            id="saas_claims",
        ),
        pytest.param(
            "saas",
            {"gitlab_billing_subject_id": 88},
            "88",
            None,
            id="saas_partial_claims",
        ),
        pytest.param("saas", {}, None, None, id="saas_no_claims_headers_ignored"),
        pytest.param(
            "self-managed",
            {
                "gitlab_billing_subject_id": 88,
                "gitlab_billing_subject_global_user_id": "global-88",
            },
            None,
            None,
            id="self_managed_ignored",
        ),
        pytest.param(None, None, None, None, id="no_claims_headers_ignored"),
    ],
)
async def test_middleware_billing_subject_from_saas_claims_only(
    internal_event_middleware, realm, jwt_extra, expected_id, expected_global_id
):
    claims = (
        UserClaims(
            gitlab_realm=realm,
            scopes=[],
            gitlab_instance_uid="test-uid",
            issuer="",
            extra=jwt_extra,
        )
        if jwt_extra is not None
        else None
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (b"x-gitlab-billing-subject-id", b"99"),
                (b"x-gitlab-billing-subject-global-user-id", b"global-99"),
            ],
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.billing_subject_id == expected_id
        assert set_context.billing_subject_global_user_id == expected_global_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "global_user_id_header, expected_global_user_id",
    [
        pytest.param(b"777", "777", id="valid"),
        pytest.param(b"null", None, id="null_sentinel"),
        pytest.param(b"undefined", None, id="undefined_sentinel"),
    ],
)
async def test_middleware_global_user_id_filters_sentinels_from_authenticated_user(
    internal_event_middleware, global_user_id_header, expected_global_user_id
):
    """`authenticate()` copies the raw header into `CloudConnectorUser.global_user_id`; sentinel values are still
    dropped."""
    claims = UserClaims(
        gitlab_realm="saas",
        scopes=[],
        gitlab_instance_uid="test-uid",
        issuer="",
        extra={},
    )
    wrapped = StarletteUser(
        CloudConnectorUser(
            authenticated=True,
            claims=claims,
            global_user_id=global_user_id_header.decode(),
        )
    )

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (
                    X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(),
                    global_user_id_header,
                ),
            ],
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.global_user_id == expected_global_user_id


@pytest.mark.asyncio
async def test_middleware_bypass_auth_identity_falls_back_to_headers(
    internal_event_middleware,
):
    """bypass_auth paths carry no claims; validated headers are used as before."""
    bypass_user = StarletteUser(
        CloudConnectorUser(authenticated=True, is_debug=True, claims=None)
    )
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_USER_ID_HEADER.lower().encode(), b"888"),
                (X_GITLAB_GLOBAL_USER_ID_HEADER.lower().encode(), b"8888"),
                (X_GITLAB_SUBJECT_TYPE.lower().encode(), b"human"),
            ],
            "user": bypass_user,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.user_id == "888"
        assert set_context.global_user_id == "8888"
        assert set_context.user_type == "human"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwt_extra, header_value, expected",
    [
        # For SaaS, a usable JWT claim is authoritative; the header is ignored
        # entirely, even when present, empty, or the "null" sentinel.
        ({"gitlab_root_namespace_id": 42}, b"999", 42),
        ({"gitlab_root_namespace_id": 77}, None, 77),
        ({"gitlab_root_namespace_id": "77"}, None, 77),
        ({"gitlab_root_namespace_id": 42.0}, None, None),
        ({"gitlab_root_namespace_id": "not-a-number"}, None, None),
        ({"gitlab_root_namespace_id": True}, None, None),
        ({"gitlab_root_namespace_id": -1}, None, None),
        ({}, None, None),
        ({"gitlab_root_namespace_id": None}, None, None),
        ({"gitlab_root_namespace_id": 42}, b"", 42),
        ({"gitlab_root_namespace_id": 42}, b"null", 42),
        # While the claim rolls out, SaaS requests whose claim is absent or
        # unusable fall back to the header.
        ({}, b"888", 888),
        ({"gitlab_root_namespace_id": "not-a-number"}, b"888", 888),
        ({}, b"not-a-number", None),
        # No claims (bypass_auth paths) still fall back to the header, which is
        # validated the same way as the claim: anything that is not a positive
        # decimal integer is dropped rather than raising.
        (None, b"888", 888),
        (None, None, None),
        (None, b"", None),
        (None, b"null", None),
        (None, b"not-a-number", None),
        (None, b"0", None),
        (None, b"-1", None),
    ],
    ids=[
        "saas_jwt_wins_over_header",
        "saas_jwt_no_header",
        "saas_jwt_string_coerced",
        "saas_jwt_float_rejected",
        "saas_jwt_invalid_string_rejected",
        "saas_jwt_bool_rejected",
        "saas_jwt_negative_rejected",
        "saas_jwt_missing_key",
        "saas_jwt_null",
        "saas_empty_header_ignored_uses_jwt",
        "saas_null_sentinel_header_ignored_uses_jwt",
        "saas_missing_claim_falls_back_to_header",
        "saas_invalid_claim_falls_back_to_header",
        "saas_missing_claim_invalid_header",
        "no_claims_uses_header",
        "no_claims_no_header",
        "no_claims_empty_header",
        "no_claims_null_sentinel_header",
        "no_claims_non_numeric_header",
        "no_claims_zero_header",
        "no_claims_negative_header",
    ],
)
async def test_middleware_root_namespace_id_jwt_authoritative_for_saas(
    internal_event_middleware, jwt_extra, header_value, expected
):
    claims = (
        UserClaims(
            gitlab_realm="saas",
            scopes=[],
            gitlab_instance_uid="test-uid",
            issuer="",
            extra=jwt_extra,
        )
        if jwt_extra is not None
        else None
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    headers: list[tuple[bytes, bytes]] = []
    if header_value is not None:
        headers.append((X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(), header_value))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.ultimate_parent_namespace_id == expected


@pytest.mark.asyncio
async def test_middleware_root_namespace_id_jwt_fallback_ignored_for_non_saas(
    internal_event_middleware,
):
    claims = UserClaims(
        gitlab_realm="self-managed",
        scopes=[],
        gitlab_instance_uid="test-uid",
        issuer="",
        extra={"gitlab_root_namespace_id": 42},
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [],
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

        set_context = mock_event_context.set.call_args[0][0]
        assert set_context.ultimate_parent_namespace_id is None


@pytest.mark.asyncio
async def test_middleware_missing_headers(internal_event_middleware):
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (b"user-agent", b"TestAgent"),
            ],
            "user": None,
        }
    )
    scope = request.scope
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(scope, receive, send)

        expected_context = EventContext(
            environment="test",
            source="ai-gateway-python",
            realm=None,
            instance_id=None,
            unique_instance_id=None,
            host_name=None,
            instance_version=None,
            global_user_id=None,
            feature_enabled_by_namespace_ids=[],
            context_generated_at=mock_event_context.set.call_args[0][
                0
            ].context_generated_at,
        )
        mock_event_context.set.assert_called_once_with(expected_context)

    internal_event_middleware.app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwt_realm, header_realm, expected_realm",
    [
        # JWT claim takes priority over header when non-empty
        ("saas", "self-managed", "saas"),
        ("self-managed", "saas", "self-managed"),
        # JWT and header agree — claim is still used (same outcome)
        ("saas", "saas", "saas"),
        ("self-managed", "self-managed", "self-managed"),
        # Empty JWT claim — authenticated request uses claim value directly (no header fallback)
        ("", "saas", ""),
        ("", "self-managed", ""),
    ],
    indirect=["jwt_realm"],
)
async def test_realm_prefers_jwt_claim_over_header(
    internal_event_middleware,
    user,
    header_realm,
    expected_realm,
):
    """JWT gitlab_realm claim is authoritative; header is only used when claim is absent/empty."""
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_REALM_HEADER.lower().encode(), header_realm.encode()),
            ],
            "user": user,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

    set_context = mock_event_context.set.call_args[0][0]
    assert set_context.realm == expected_realm


@pytest.mark.asyncio
async def test_realm_falls_back_to_header_when_no_jwt(internal_event_middleware):
    """When request has no authenticated user (claims=None), realm comes from header."""
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_REALM_HEADER.lower().encode(), b"saas"),
            ],
            "user": None,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

    set_context = mock_event_context.set.call_args[0][0]
    assert set_context.realm == "saas"


@pytest.mark.asyncio
async def test_realm_bypass_auth_falls_back_to_header(internal_event_middleware):
    """bypass_auth paths return CloudConnectorUser with claims=None.

    The JWT branch is unreachable; realm comes from header unconditionally.
    This is a documented residual risk: bypass_auth deployments reachable from
    SaaS clients retain the header-spoofing vector.
    """
    bypass_user = StarletteUser(
        CloudConnectorUser(authenticated=True, is_debug=True, claims=None)
    )
    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": [
                (X_GITLAB_REALM_HEADER.lower().encode(), b"self-managed"),
            ],
            "user": bypass_user,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

    set_context = mock_event_context.set.call_args[0][0]
    # Header is used — bypass_auth residual risk documented here
    assert set_context.realm == "self-managed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwt_extra,header_value,expected",
    [
        ({"feature_enablement_type": "duo_pro"}, b"duo_core", "duo_pro"),
        ({"feature_enablement_type": ""}, b"duo_pro", ""),
        ({}, b"duo_pro", "duo_pro"),
        ({}, None, None),
        (None, b"duo_pro", "duo_pro"),
    ],
    ids=[
        "claim_used",
        "empty_claim_used",
        "absent_claim_uses_header",
        "absent_claim_and_header",
        "no_claims_uses_header",
    ],
)
async def test_feature_enablement_type_resolved_from_jwt_claim(
    internal_event_middleware, jwt_extra, header_value, expected
):
    claims = (
        UserClaims(
            gitlab_realm="saas",
            scopes=[],
            gitlab_instance_uid="test-uid",
            issuer="",
            extra=jwt_extra,
        )
        if jwt_extra is not None
        else None
    )
    wrapped = StarletteUser(CloudConnectorUser(authenticated=True, claims=claims))

    headers: list[tuple[bytes, bytes]] = []
    if header_value is not None:
        headers.append(
            (X_GITLAB_FEATURE_ENABLEMENT_TYPE_HEADER.lower().encode(), header_value)
        )

    request = Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": wrapped,
        }
    )

    with (
        request_cycle_context({}),
        patch(
            "ai_gateway.api.middleware.internal_event.current_event_context"
        ) as mock_event_context,
    ):
        await internal_event_middleware(request.scope, AsyncMock(), AsyncMock())

    set_context = mock_event_context.set.call_args[0][0]
    assert set_context.feature_enablement_type == expected


_UNIT_PRIMITIVE_HEADER = (b"x-gitlab-unit-primitive", b"complete_code")


def _billing_middleware(
    monkeypatch,
    mock_app,
    mode,
    billing_enabled=True,
    enforced_feature_qualified_names=frozenset({"code_suggestions"}),
):
    billing_config = get_config().billing_event
    monkeypatch.setattr(billing_config, "enabled", billing_enabled)
    monkeypatch.setattr(billing_config, "validation_mode_http", mode)
    monkeypatch.setattr(
        "lib.billing_events.validation._ENFORCED_FEATURE_QUALIFIED_NAMES",
        enforced_feature_qualified_names,
    )
    return InternalEventMiddleware(
        mock_app, skip_endpoints=["/health"], environment="test"
    )


def _http_scope(user, headers):
    return Request(
        {
            "type": "http",
            "path": "/api/endpoint",
            "headers": headers,
            "user": user,
        }
    ).scope


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["complete_code"]])
@pytest.mark.parametrize(
    ("jwt_realm", "expected_missing"),
    [
        ("saas", ["ultimate_parent_namespace_id"]),
        ("self-managed", ["instance_id"]),
        ("", ["realm"]),
    ],
    indirect=["jwt_realm"],
)
async def test_middleware_logs_missing_billing_fields_before_processing(
    monkeypatch, mock_app, user, expected_missing
):
    """In log mode, missing billing fields are logged before the app runs and the request is processed."""
    middleware = _billing_middleware(monkeypatch, mock_app, "log")
    scope = _http_scope(user, [_UNIT_PRIMITIVE_HEADER])
    receive = AsyncMock()
    send = AsyncMock()

    call_order = []
    mock_app.side_effect = lambda *_: call_order.append("app")

    with (
        request_cycle_context({}),
        patch("lib.billing_events.validation.log") as mock_log,
    ):
        mock_log.warning.side_effect = lambda *_, **__: call_order.append("warning")

        await middleware(scope, receive, send)

    mock_log.error.assert_not_called()
    mock_log.warning.assert_called_once()
    kwargs = mock_log.warning.call_args.kwargs
    assert kwargs["missing_fields"] == expected_missing
    assert kwargs["endpoint"] == "/api/endpoint"
    assert kwargs["unit_primitive"] == "complete_code"
    assert kwargs["feature_qualified_name"] == "code_suggestions"
    assert kwargs["enforced"] is False
    assert call_order == ["warning", "app"]
    mock_app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["complete_code"]])
@pytest.mark.parametrize(
    ("jwt_realm", "headers"),
    [
        ("saas", [(X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(), b"99")]),
        (
            "self-managed",
            [(X_GITLAB_INSTANCE_ID_HEADER.lower().encode(), b"inst-123")],
        ),
    ],
    indirect=["jwt_realm"],
)
async def test_middleware_does_not_log_when_billing_fields_are_present(
    monkeypatch, mock_app, user, headers
):
    """In log mode, a request with every mandatory billing field is processed without a billing log."""
    middleware = _billing_middleware(monkeypatch, mock_app, "log")
    scope = _http_scope(user, headers + [_UNIT_PRIMITIVE_HEADER])
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.billing_events.validation.log") as mock_log,
    ):
        await middleware(scope, receive, send)

    mock_log.warning.assert_not_called()
    mock_log.error.assert_not_called()
    mock_app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["complete_code"]])
@pytest.mark.parametrize("jwt_realm", ["saas"], indirect=True)
async def test_middleware_rejects_request_when_billing_validation_enforced(
    monkeypatch, mock_app, user
):
    """When enforced, a request with missing billing fields is rejected before the app is called."""
    middleware = _billing_middleware(monkeypatch, mock_app, "enforce")
    send = AsyncMock()

    with request_cycle_context({}):
        await middleware(_http_scope(user, [_UNIT_PRIMITIVE_HEADER]), AsyncMock(), send)

    mock_app.assert_not_called()

    start_message = send.call_args_list[0].args[0]
    body_message = send.call_args_list[1].args[0]
    assert start_message["type"] == "http.response.start"
    assert start_message["status"] == 422
    assert json.loads(body_message["body"]) == {
        "detail": "Missing mandatory billing fields",
        "missing_fields": ["ultimate_parent_namespace_id"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["complete_code"]])
@pytest.mark.parametrize("jwt_realm", ["saas"], indirect=True)
async def test_middleware_does_not_reject_valid_request_when_billing_validation_enforced(
    monkeypatch, mock_app, user
):
    middleware = _billing_middleware(monkeypatch, mock_app, "enforce")
    scope = _http_scope(
        user,
        [
            (X_GITLAB_ROOT_NAMESPACE_ID.lower().encode(), b"99"),
            _UNIT_PRIMITIVE_HEADER,
        ],
    )
    receive = AsyncMock()
    send = AsyncMock()

    with request_cycle_context({}):
        await middleware(scope, receive, send)

    mock_app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes", [["complete_code"]])
@pytest.mark.parametrize("jwt_realm", ["saas"], indirect=True)
async def test_middleware_logs_without_rejecting_when_feature_is_not_enforced(
    monkeypatch, mock_app, user
):
    """In enforce mode, a feature that is not in the enforced list is only logged."""
    middleware = _billing_middleware(
        monkeypatch, mock_app, "enforce", enforced_feature_qualified_names=frozenset()
    )
    scope = _http_scope(user, [_UNIT_PRIMITIVE_HEADER])
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.billing_events.validation.log") as mock_log,
    ):
        await middleware(scope, receive, send)

    mock_log.error.assert_not_called()
    mock_log.warning.assert_called_once()
    assert mock_log.warning.call_args.kwargs["enforced"] is False
    mock_app.assert_called_once_with(scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("jwt_realm", ["saas"], indirect=True)
@pytest.mark.parametrize(
    ("scopes", "mode", "billing_enabled", "headers"),
    [
        pytest.param(
            ["complete_code"],
            "enforce",
            False,
            [_UNIT_PRIMITIVE_HEADER],
            id="billing_disabled",
        ),
        pytest.param(["complete_code"], "enforce", True, [], id="no_unit_primitive"),
        pytest.param(
            ["duo_chat"],
            "enforce",
            True,
            [(b"x-gitlab-unit-primitive", b"duo_chat")],
            id="non_billable_unit_primitive",
        ),
        pytest.param(
            [],
            "enforce",
            True,
            [_UNIT_PRIMITIVE_HEADER],
            id="unit_primitive_not_in_token",
        ),
    ],
)
async def test_middleware_skips_billing_validation(
    monkeypatch, mock_app, user, mode, billing_enabled, headers
):
    """Requests that cannot emit a billing event are neither validated nor rejected."""
    middleware = _billing_middleware(
        monkeypatch, mock_app, mode, billing_enabled=billing_enabled
    )
    scope = _http_scope(user, headers)
    receive = AsyncMock()
    send = AsyncMock()

    with (
        request_cycle_context({}),
        patch("lib.billing_events.validation.log") as mock_log,
    ):
        await middleware(scope, receive, send)

    mock_log.warning.assert_not_called()
    mock_log.error.assert_not_called()
    mock_app.assert_called_once_with(scope, receive, send)
