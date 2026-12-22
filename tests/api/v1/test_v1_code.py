# pylint: disable=file-naming-for-tests
import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, CompositeProvider, UserClaims
from jose import jwt
from jose.backends.base import Key
from structlog.testing import capture_logs

from ai_gateway.api.v1 import api_router
from ai_gateway.config import get_config
from lib.jwt import SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM
from lib.usage_quota.client import SKIP_USAGE_CUTOFF_CLAIM

# JSON Web Key can be generated via https://mkjwk.org/
# Private key: X.509 PEM format
# Public key: JWK format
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

GLOBAL_USER_ID = "777"


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


@pytest.fixture(name="auth_user")
def auth_user_fixture():
    claims = UserClaims(
        scopes=["complete_code", "ai_gateway_model_provider_proxy"],
        gitlab_realm="self-managed",
    )
    return CloudConnectorUser(authenticated=True, claims=claims)


@pytest.fixture(name="config_values")
def config_values_fixture():
    return {
        "self_signed_jwt": {
            "signing_key": TEST_PRIVATE_KEY,
        }
    }


class TestUserAccessTokenInstanceIdSelfManaged:
    """The minted token carries the verified instance ID, since its own ``sub`` is the user."""

    @staticmethod
    def _mint(mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }
        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_200_OK
        return jwt.decode(
            response.json()["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

    class TestInstanceSignedToken:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer="https://gitlab.example.com",
                subject="instance-uuid",
                gitlab_instance_id="1234",
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        def test_instance_uuid_becomes_gitlab_instance_uid(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            decoded = TestUserAccessTokenInstanceIdSelfManaged._mint(mock_client)

            assert decoded["sub"] == GLOBAL_USER_ID
            assert decoded["gitlab_instance_uid"] == "instance-uuid"

    class TestCustomersDotToken:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer="customers.gitlab.com",
                subject="cdot-subject",
                gitlab_instance_uid="cdot-uid",
                gitlab_instance_id="1234",
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        def test_cdot_assigned_uid_is_kept(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            decoded = TestUserAccessTokenInstanceIdSelfManaged._mint(mock_client)

            assert decoded["gitlab_instance_uid"] == "cdot-uid"

    class TestCustomersDotTokenWithoutInstanceUid:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer="https://customers.gitlab.com",
                subject="instance-reported-subject",
                gitlab_instance_uid="",
                gitlab_instance_id="1234",
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        def test_minted_token_carries_no_instance_uid(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            decoded = TestUserAccessTokenInstanceIdSelfManaged._mint(mock_client)

            assert decoded["sub"] == GLOBAL_USER_ID
            assert decoded.get("gitlab_instance_uid") is None


BOUNDARY = {
    "v": 1,
    "gitlab_hosted_models_allowed": False,
    "self_hosted_models_allowed": True,
    "levels": [
        {"set_by": "instance", "policy_version": 12, "families": ["GPT"]},
    ],
}


class TestUserAccessTokenModelBoundary:
    """The minted token carries the caller's model boundary, so a client can't run without it."""

    @staticmethod
    def _post(mock_client: TestClient, boundary_header=None):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }
        if boundary_header is not None:
            headers["X-Gitlab-Model-Boundary"] = boundary_header
        return mock_client.post("/code/user_access_token", headers=headers)

    @staticmethod
    def _decode(response):
        assert response.status_code == status.HTTP_200_OK
        return jwt.decode(
            response.json()["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

    @pytest.fixture(autouse=True)
    def customers_dot_url(self, monkeypatch):
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)

    class TestInstanceSignedCaller:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer="https://gitlab.example.com",
                subject="instance-uuid",
                gitlab_instance_id="1234",
                extra={"gitlab_model_boundary": BOUNDARY},
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        def test_copies_the_claim_and_mints_with_gitlab_hosted_off(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            parent = TestUserAccessTokenModelBoundary
            other = json.dumps({"gitlab_model_boundary": {**BOUNDARY, "levels": []}})

            decoded = parent._decode(parent._post(mock_client, other))

            assert decoded["gitlab_model_boundary"] == BOUNDARY

    class TestCustomersDotCaller:
        @pytest.fixture(name="claim_in_token")
        def claim_in_token_fixture(self):
            return {}

        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self, claim_in_token):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer="https://customers.gitlab.com",
                gitlab_instance_uid="cdot-uid",
                extra=claim_in_token,
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        def test_signs_the_header_in(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            parent = TestUserAccessTokenModelBoundary
            header = json.dumps(
                {"gitlab_model_boundary": BOUNDARY}, separators=(",", ":")
            )

            decoded = parent._decode(parent._post(mock_client, header))

            assert decoded["gitlab_model_boundary"] == BOUNDARY

        @pytest.mark.parametrize(
            "claim_in_token", [{"gitlab_model_boundary": {**BOUNDARY, "levels": []}}]
        )
        def test_a_claim_in_the_token_is_not_copied(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            parent = TestUserAccessTokenModelBoundary

            assert "gitlab_model_boundary" not in parent._decode(
                parent._post(mock_client)
            )

        @pytest.mark.parametrize(
            "header",
            ["not json", json.dumps({"gitlab_model_boundary": {**BOUNDARY, "v": 2}})],
        )
        def test_a_malformed_header_stops_the_mint(
            self, mock_client: TestClient, mock_track_internal_event, header
        ):
            response = TestUserAccessTokenModelBoundary._post(mock_client, header)

            assert response.status_code == status.HTTP_403_FORBIDDEN
            assert "token" not in response.json()

        def test_a_malformed_header_logs_the_refusal_as_fields(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            with patch(
                "ai_gateway.api.v1.code.user_access_token.starlette_context"
            ) as context:
                response = TestUserAccessTokenModelBoundary._post(
                    mock_client, "not json"
                )

            assert response.status_code == status.HTTP_403_FORBIDDEN
            context.update.assert_called_once_with(
                {
                    "model_boundary_outcome": "refused",
                    "model_boundary_rule": "boundary.malformed",
                }
            )

    class TestIssuerThatIsBoth:
        """An issuer that is both the trusted instance and a configured CustomersDot URL, as in development."""

        @pytest.fixture(autouse=True)
        def customers_dot_url(self, monkeypatch):
            monkeypatch.setenv("AIGW_CUSTOMER_PORTAL_URL", get_config().gitlab_url)

        @pytest.fixture(name="claim_in_token")
        def claim_in_token_fixture(self):
            return {}

        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self, claim_in_token):
            claims = UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                gitlab_realm="self-managed",
                issuer=get_config().gitlab_url,
                subject="instance-uuid",
                gitlab_instance_id="1234",
                extra=claim_in_token,
            )
            return CloudConnectorUser(authenticated=True, claims=claims)

        @pytest.mark.parametrize(
            "claim_in_token", [{"gitlab_model_boundary": BOUNDARY}]
        )
        def test_its_claim_decides_and_the_header_is_ignored(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            parent = TestUserAccessTokenModelBoundary
            other = json.dumps(
                {"gitlab_model_boundary": {**BOUNDARY, "levels": []}},
                separators=(",", ":"),
            )

            decoded = parent._decode(parent._post(mock_client, other))

            assert decoded["gitlab_model_boundary"] == BOUNDARY

        def test_without_a_claim_the_header_is_signed_in(
            self, mock_client: TestClient, mock_track_internal_event
        ):
            parent = TestUserAccessTokenModelBoundary
            header = json.dumps(
                {"gitlab_model_boundary": BOUNDARY}, separators=(",", ":")
            )

            decoded = parent._decode(parent._post(mock_client, header))

            assert decoded["gitlab_model_boundary"] == BOUNDARY


class TestUserAccessTokenSuccessSelfManaged:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_success(
        self, mock_client: TestClient, mock_track_internal_event
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK

        parsed_response = response.json()
        decoded_token = jwt.decode(
            parsed_response["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

        current_time = datetime.now(timezone.utc)
        current_time_posix = int(current_time.timestamp())

        assert decoded_token["iss"] == "gitlab-ai-gateway"
        assert decoded_token["sub"] == GLOBAL_USER_ID
        assert decoded_token["aud"] == "gitlab-ai-gateway"
        assert decoded_token["exp"] > current_time_posix
        assert (decoded_token["exp"]) <= int(
            (current_time + timedelta(hours=1)).timestamp()
        )
        assert decoded_token["nbf"] <= current_time_posix
        assert decoded_token["iat"] <= current_time_posix
        assert decoded_token["jti"]
        assert decoded_token["gitlab_realm"] == "self-managed"
        assert decoded_token["scopes"] == [
            "complete_code",
            "ai_gateway_model_provider_proxy",
        ]
        assert decoded_token["gitlab_instance_id"] == "1234"
        assert parsed_response["expires_at"] == decoded_token["exp"]

        mock_track_internal_event.assert_called_once_with(
            "request_complete_code",
            category="ai_gateway.api.v1.code.user_access_token",
        )


class TestUserAccessTokenSuccessSaas:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra={"gitlab_root_namespace_id": "3456"},
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_success(
        self, mock_client: TestClient, mock_track_internal_event
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK

        parsed_response = response.json()
        decoded_token = jwt.decode(
            parsed_response["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

        current_time = datetime.now(timezone.utc)
        current_time_posix = int(current_time.timestamp())

        assert decoded_token["iss"] == "gitlab-ai-gateway"
        assert decoded_token["sub"] == GLOBAL_USER_ID
        assert decoded_token["aud"] == "gitlab-ai-gateway"
        assert decoded_token["exp"] > current_time_posix
        assert (decoded_token["exp"]) <= int(
            (current_time + timedelta(hours=1)).timestamp()
        )
        assert decoded_token["nbf"] <= current_time_posix
        assert decoded_token["iat"] <= current_time_posix
        assert decoded_token["jti"]
        assert decoded_token["gitlab_realm"] == "saas"
        assert decoded_token["scopes"] == [
            "complete_code",
            "ai_gateway_model_provider_proxy",
        ]
        assert decoded_token["gitlab_instance_id"] == "1234"
        assert parsed_response["expires_at"] == decoded_token["exp"]

        mock_track_internal_event.assert_called_once_with(
            "request_complete_code",
            category="ai_gateway.api.v1.code.user_access_token",
        )


class TestReservedClaimsAreNotForwarded:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self, request):
        far_future = int((datetime.now(timezone.utc) + timedelta(days=3)).timestamp())
        long_ago = int((datetime.now(timezone.utc) - timedelta(days=3)).timestamp())
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm=request.param,
            gitlab_instance_id="1234",
            extra={
                "iss": "caller-issuer",
                "sub": "caller-subject",
                "aud": "caller-audience",
                "exp": far_future,
                "nbf": long_ago,
                "iat": long_ago,
                "jti": "caller-jti",
                SKIP_USAGE_CUTOFF_CLAIM: "true",
                "gitlab_root_namespace_id": "3456",
            },
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @pytest.mark.parametrize("auth_user", ["saas", "self-managed"], indirect=True)
    def test_user_access_token_mints_fresh_registered_claims(
        self, mock_client: TestClient, auth_user: CloudConnectorUser
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": auth_user.claims.gitlab_realm,
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK

        parsed_response = response.json()
        decoded_token = jwt.decode(
            parsed_response["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )
        current_time_posix = int(datetime.now(timezone.utc).timestamp())

        assert decoded_token["iss"] == "gitlab-ai-gateway"
        assert decoded_token["sub"] == GLOBAL_USER_ID
        assert decoded_token["aud"] == "gitlab-ai-gateway"
        assert current_time_posix < decoded_token["exp"] <= current_time_posix + 3600
        assert current_time_posix - 60 <= decoded_token["nbf"] <= current_time_posix
        assert current_time_posix - 60 <= decoded_token["iat"] <= current_time_posix
        assert str(uuid.UUID(decoded_token["jti"])) == decoded_token["jti"]
        assert parsed_response["expires_at"] == decoded_token["exp"]
        assert decoded_token[SKIP_USAGE_CUTOFF_CLAIM] == "true"


class TestUnauthorizedIssuer:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["complete_code", "ai_gateway_model_provider_proxy"],
                issuer="gitlab-ai-gateway",
                gitlab_realm="self-managed",
                gitlab_instance_id="1234",
            ),
        )

    def test_failed_authorization_issuer(self, mock_client: TestClient):
        response = mock_client.post(
            "/code/user_access_token",
            headers={
                "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-Gitlab-Instance-Id": "1234",
                "X-Gitlab-Realm": "self-managed",
            },
        )
        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json()["detail"] == "Unauthorized to create user access token"


class TestCompleteCodePermission:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_with_complete_code(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_200_OK


class TestDuoAgentPlatformPermission:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["ai_gateway_model_provider_proxy"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_with_model_provider_proxy(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_200_OK


class TestBothPermissions:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_user_access_token_with_both_permissions(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_200_OK

        parsed_response = response.json()
        decoded_token = jwt.decode(
            parsed_response["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

        # Order might vary, so we use set comparison
        assert set(decoded_token["scopes"]) == {
            "complete_code",
            "ai_gateway_model_provider_proxy",
        }


class TestNoPermissions:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["random"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_with_no_permissions(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json()["detail"] == "Unauthorized to create user access token"


class TestUserAccessTokenSigningKey:
    def test_token_authority_reuses_the_loaded_signing_key(self, mock_container):
        first = mock_container.self_signed_jwt.token_authority()
        second = mock_container.self_signed_jwt.token_authority()

        assert isinstance(first.signing_key, Key)
        assert first.signing_key is second.signing_key


class TestUserAccessTokenJwtGenerationFailed:
    @pytest.fixture(name="config_values")
    def config_values_fixture(self):
        yield {
            "self_signed_jwt": {
                "signing_key": "BROKEN_KEY",
            }
        }

    def test_user_access_token_jwt_generation_failed(self, mock_client: TestClient):
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/code/user_access_token",
                headers={
                    "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-Gitlab-Instance-Id": "1234",
                    "X-Gitlab-Realm": "self-managed",
                },
            )
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert response.json()["detail"] == "Failed to generate JWT"
        assert any(
            entry.get("log_level") == "error"
            and entry.get("exception_class") is not None
            and entry.get("backtrace")
            for entry in cap_logs
        )


class TestSaasExtraClaims:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self, request):
        extra = getattr(
            request,
            "param",
            {
                SKIP_USAGE_CUTOFF_CLAIM: "true",
                "gitlab_root_namespace_id": "3456",
            },
        )
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra=extra,
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_user_access_token_saas_with_extra_claims(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
            "X-Gitlab-Project-Id": "5678",
            "X-Gitlab-Namespace-Id": "9012",
            "X-Gitlab-Root-Namespace-Id": "3456",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK

        parsed_response = response.json()
        decoded_token = jwt.decode(
            parsed_response["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

        assert decoded_token["gitlab_realm"] == "saas"
        assert decoded_token["gitlab_project_id"] == "5678"
        assert decoded_token["gitlab_namespace_id"] == "9012"
        # gitlab_root_namespace_id is normalized to int by the strict validator,
        # regardless of whether the incoming JWT claim was a string or an int.
        assert decoded_token["gitlab_root_namespace_id"] == 3456
        assert decoded_token["skip_usage_cutoff"] == "true"

    @pytest.mark.parametrize(
        "auth_user",
        [
            {
                "gitlab_root_namespace_id": "3456",
                "gitlab_organization_uuid": "5a3c7a4e-0000-4000-8000-000000000001",
            }
        ],
        indirect=True,
    )
    def test_user_access_token_keeps_the_organization_uuid(
        self, mock_client: TestClient
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        decoded_token = jwt.decode(
            response.json()["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )
        assert (
            decoded_token["gitlab_organization_uuid"]
            == "5a3c7a4e-0000-4000-8000-000000000001"
        )

    @pytest.mark.parametrize(
        "auth_user",
        [
            {
                "gitlab_root_namespace_id": "3456",
                "gitlab_allowed_model_refs": ["claude_haiku_4_5_20251001"],
            }
        ],
        indirect=True,
    )
    def test_user_access_token_keeps_allowed_model_refs(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK

        decoded_token = jwt.decode(
            response.json()["token"],
            TEST_PUBLIC_KEY,
            audience="gitlab-ai-gateway",
            algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
        )

        assert decoded_token["gitlab_allowed_model_refs"] == [
            "claude_haiku_4_5_20251001"
        ]


def _decode_token(response):
    return jwt.decode(
        response.json()["token"],
        TEST_PUBLIC_KEY,
        audience="gitlab-ai-gateway",
        algorithms=CompositeProvider.SUPPORTED_ALGORITHMS,
    )


class TestFeatureEnablementTypeClaimSurvivesTokenExchange:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra={
                "gitlab_root_namespace_id": "42",
                "feature_enablement_type": "duo_core",
            },
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_feature_enablement_type_is_carried_into_the_minted_token(
        self, mock_client: TestClient
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
            "X-Gitlab-Feature-Enablement-Type": "duo_pro",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        assert _decode_token(response)["feature_enablement_type"] == "duo_core"


class TestSaasRootNamespaceIdFromJwt:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra={"gitlab_root_namespace_id": "42"},
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_gitlab_root_namespace_id_uses_jwt_claim(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        # The string claim "42" is normalized to int 42 by the strict validator.
        assert _decode_token(response)["gitlab_root_namespace_id"] == 42

    def test_gitlab_root_namespace_id_ignores_conflicting_header(
        self, mock_client: TestClient
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
            "X-Gitlab-Root-Namespace-Id": "99",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        assert _decode_token(response)["gitlab_root_namespace_id"] == 42


class TestSaasRootNamespaceIdFromJwtInteger:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra={"gitlab_root_namespace_id": 42},
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    def test_gitlab_root_namespace_id_accepts_integer_claim(
        self, mock_client: TestClient
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        assert _decode_token(response)["gitlab_root_namespace_id"] == 42


class TestSaasUserIdentityClaims:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self, request):
        # SaaS tokens must carry a valid root namespace claim to be accepted.
        extra = {"gitlab_root_namespace_id": "3456", **getattr(request, "param", {})}
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="saas",
            gitlab_instance_id="1234",
            extra=extra,
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @pytest.mark.parametrize(
        "auth_user,expected",
        [
            pytest.param(
                {
                    "gitlab_user_id": "42",
                    "gitlab_global_user_id": "4242",
                    "gitlab_subject_type": "human",
                },
                {
                    "gitlab_user_id": "42",
                    "gitlab_global_user_id": "4242",
                    "gitlab_subject_type": "human",
                },
                id="string_claims_embedded",
            ),
            pytest.param(
                {
                    "gitlab_user_id": 42,
                    "gitlab_global_user_id": "4242",
                    "gitlab_subject_type": "service_account",
                },
                {
                    "gitlab_user_id": "42",
                    "gitlab_global_user_id": "4242",
                    "gitlab_subject_type": "service_account",
                },
                id="integer_user_id_normalized_to_decimal_string",
            ),
            pytest.param(
                {
                    "gitlab_user_id": "42",
                    "gitlab_global_user_id": "test-global-user-id",
                    "gitlab_subject_type": "human",
                },
                {
                    "gitlab_user_id": "42",
                    "gitlab_global_user_id": "test-global-user-id",
                    "gitlab_subject_type": "human",
                },
                id="opaque_global_user_id_embedded",
            ),
            pytest.param(
                {
                    "gitlab_user_id": "forged-1",
                    "gitlab_global_user_id": "",
                    "gitlab_subject_type": "",
                },
                {},
                id="forged_claim_values_dropped",
            ),
            pytest.param(
                {},
                {},
                id="absent_claims_not_embedded",
            ),
        ],
        indirect=["auth_user"],
    )
    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_user_access_token_embeds_validated_identity_claims(
        self, mock_client: TestClient, expected
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
            # Client-controlled headers must not leak into the minted token.
            "x-gitlab-user-id": "999",
            "X-Gitlab-Subject-Type": "non_human",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        decoded_token = _decode_token(response)
        assert decoded_token["gitlab_realm"] == "saas"
        for claim_name, claim_value in expected.items():
            assert decoded_token[claim_name] == claim_value
        for claim_name in (
            "gitlab_user_id",
            "gitlab_global_user_id",
            "gitlab_subject_type",
        ):
            if claim_name not in expected:
                # The key may be carried over from the incoming token's extra
                # claims, but a forged value must never survive into the
                # minted token.
                assert decoded_token.get(claim_name) is None

    @pytest.mark.parametrize(
        "auth_user",
        [
            {
                "gitlab_billing_subject_id": 88,
                "gitlab_billing_subject_global_user_id": "global-88",
            }
        ],
        indirect=True,
    )
    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_user_access_token_carries_billing_subject_claims(
        self, mock_client: TestClient
    ):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "saas",
            "x-gitlab-billing-subject-id": "99",
            "x-gitlab-billing-subject-global-user-id": "global-99",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        decoded_token = _decode_token(response)
        assert decoded_token["gitlab_billing_subject_id"] == 88
        assert decoded_token["gitlab_billing_subject_global_user_id"] == "global-88"


class TestSelfManagedUserIdentityClaims:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code", "ai_gateway_model_provider_proxy"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_user_access_token_self_managed_does_not_embed_identity_claims(
        self, mock_client: TestClient
    ):
        """Self-managed tokens carry no identity claims; headers stay fallback-only."""
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
            "x-gitlab-user-id": "888",
            "X-Gitlab-Subject-Type": "human",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        decoded_token = _decode_token(response)
        assert decoded_token["gitlab_realm"] == "self-managed"
        assert "gitlab_user_id" not in decoded_token
        assert "gitlab_global_user_id" not in decoded_token
        assert "gitlab_subject_type" not in decoded_token


class TestUserAccessTokenTrustedClaims:
    """The organization UUID is re-minted for a SaaS token only."""

    _ORG_UUID = "5a3c7a4e-0000-4000-8000-000000000001"

    @staticmethod
    def _user(realm, **kwargs):
        claims = UserClaims(
            scopes=["complete_code"],
            gitlab_realm=realm,
            gitlab_instance_id="1234",
            **kwargs,
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @staticmethod
    def _mint(mock_client: TestClient, realm: str):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": realm,
        }
        response = mock_client.post("/code/user_access_token", headers=headers)
        assert response.status_code == status.HTTP_200_OK
        return _decode_token(response)

    class TestSaas:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            return TestUserAccessTokenTrustedClaims._user(
                "saas",
                gitlab_organization_uuid=TestUserAccessTokenTrustedClaims._ORG_UUID,
                extra={"gitlab_root_namespace_id": "3456"},
            )

        @pytest.mark.usefixtures("mock_track_internal_event")
        def test_the_organization_uuid_is_re_minted(self, mock_client: TestClient):
            decoded = TestUserAccessTokenTrustedClaims._mint(mock_client, "saas")

            assert (
                decoded["gitlab_organization_uuid"]
                == TestUserAccessTokenTrustedClaims._ORG_UUID
            )

    class TestSaasWithoutClaims:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            return TestUserAccessTokenTrustedClaims._user(
                "saas", extra={"gitlab_root_namespace_id": "3456"}
            )

        @pytest.mark.usefixtures("mock_track_internal_event")
        def test_absent_organization_uuid_stays_absent(self, mock_client: TestClient):
            decoded = TestUserAccessTokenTrustedClaims._mint(mock_client, "saas")

            assert "gitlab_organization_uuid" not in decoded

    class TestSelfManagedWithoutVerifiedInstance:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            return TestUserAccessTokenTrustedClaims._user(
                "self-managed",
                issuer="https://customers.gitlab.com",
                subject="instance-reported-subject",
                gitlab_organization_uuid=TestUserAccessTokenTrustedClaims._ORG_UUID,
            )

        @pytest.mark.usefixtures("mock_track_internal_event")
        def test_instance_reported_organization_uuid_is_dropped(
            self, mock_client: TestClient
        ):
            decoded = TestUserAccessTokenTrustedClaims._mint(
                mock_client, "self-managed"
            )

            assert "gitlab_organization_uuid" not in decoded

    class TestSelfManagedWithVerifiedInstance:
        @pytest.fixture(name="auth_user")
        def auth_user_fixture(self):
            return TestUserAccessTokenTrustedClaims._user(
                "self-managed",
                issuer="https://customers.gitlab.com",
                gitlab_instance_uid="cdot-uid",
                gitlab_organization_uuid=TestUserAccessTokenTrustedClaims._ORG_UUID,
            )

        @pytest.mark.usefixtures("mock_track_internal_event")
        def test_the_organization_uuid_is_still_dropped(self, mock_client: TestClient):
            decoded = TestUserAccessTokenTrustedClaims._mint(
                mock_client, "self-managed"
            )

            assert "gitlab_organization_uuid" not in decoded


class TestSelfManagedSelfHostedModelFingerprints:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        claims = UserClaims(
            scopes=["complete_code"],
            gitlab_realm="self-managed",
            gitlab_instance_id="1234",
            extra={SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM: ["ktTm_EwT6572WMstsyejVw"]},
        )
        return CloudConnectorUser(authenticated=True, claims=claims)

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_user_access_token_keeps_the_fingerprints(self, mock_client: TestClient):
        headers = {
            "X-Gitlab-Global-User-Id": GLOBAL_USER_ID,
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-Gitlab-Instance-Id": "1234",
            "X-Gitlab-Realm": "self-managed",
        }

        response = mock_client.post("/code/user_access_token", headers=headers)

        assert response.status_code == status.HTTP_200_OK
        assert _decode_token(response)[SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM] == [
            "ktTm_EwT6572WMstsyejVw"
        ]
