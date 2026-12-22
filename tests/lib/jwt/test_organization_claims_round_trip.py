# pylint: disable=file-naming-for-tests
"""Round trip of the organization UUID through Cloud Connector token verification."""

from datetime import datetime, timedelta, timezone

import pytest
import structlog
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from gitlab_cloud_connector import (
    CloudConnectorUser,
    CompositeProvider,
    LocalAuthProvider,
    TokenAuthority,
    UserClaims,
)
from jose import jwt

from lib.jwt import organization_log_fields, organization_uuid

SERVICE_NAME = "gitlab-ai-gateway"
ORG_UUID = "5a3c7a4e-0000-4000-8000-000000000001"


@pytest.fixture(name="service_name", autouse=True)
def service_name_fixture(monkeypatch):
    monkeypatch.setenv("CLOUD_CONNECTOR_SERVICE_NAME", SERVICE_NAME)


@pytest.fixture(name="signing_key", scope="module")
def signing_key_fixture():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _pem(signing_key) -> tuple[str, str]:
    private_pem = signing_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()
    public_pem = (
        signing_key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )
    return private_pem, public_pem


@pytest.fixture(name="private_pem")
def private_pem_fixture(signing_key):
    return _pem(signing_key)[0]


@pytest.fixture(name="provider")
def provider_fixture(signing_key):
    private_pem, public_pem = _pem(signing_key)
    return CompositeProvider(
        [LocalAuthProvider(structlog, private_pem, public_pem)], structlog
    )


def test_a_minted_token_carries_the_organization_uuid(private_pem, provider):
    caller = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_instance_uid="uid-1")
    )
    token, _ = TokenAuthority(private_pem).encode(
        "user-1",
        "saas",
        caller,
        "1234",
        ["complete_code"],
        extra_claims={"gitlab_organization_uuid": ORG_UUID},
    )

    user = provider.authenticate(token)

    assert user.authenticated
    assert user.claims.gitlab_organization_uuid == ORG_UUID
    assert "gitlab_organization_uuid" not in (user.claims.extra or {})
    assert organization_uuid(user.claims) == ORG_UUID
    assert organization_log_fields(user.claims) == {
        "gitlab_organization_uuid": ORG_UUID,
        "gitlab_instance_uid": "uid-1",
    }


def test_a_reminted_token_keeps_the_declared_organization_uuid_claim(
    private_pem, provider
):
    caller = CloudConnectorUser(
        authenticated=True, claims=UserClaims(gitlab_organization_uuid=ORG_UUID)
    )
    token, _ = TokenAuthority(private_pem).encode(
        "user-1", "saas", caller, "1234", ["complete_code"]
    )

    assert provider.authenticate(token).claims.gitlab_organization_uuid == ORG_UUID


def test_a_rails_signed_token_exposes_the_organization_uuid(private_pem, provider):
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "iss": "https://gitlab.com",
            "aud": SERVICE_NAME,
            "sub": "instance-uuid",
            "iat": now,
            "nbf": now,
            "exp": now + timedelta(hours=1),
            "gitlab_realm": "saas",
            "scopes": ["complete_code"],
            "gitlab_organization_uuid": ORG_UUID,
        },
        private_pem,
        algorithm=TokenAuthority.ALGORITHM,
    )

    user = provider.authenticate(token)

    assert user.authenticated
    assert user.claims.gitlab_realm == "saas"
    assert user.claims.gitlab_organization_uuid == ORG_UUID
    assert "gitlab_organization_uuid" not in (user.claims.extra or {})
    # A SaaS token is trusted on its own, so the organization is logged without an instance identity.
    assert organization_log_fields(user.claims)["gitlab_organization_uuid"] == ORG_UUID
