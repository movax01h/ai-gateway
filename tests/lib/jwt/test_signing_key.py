import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from gitlab_cloud_connector import TokenAuthority
from jose import jwt
from jose.backends.base import Key

from lib.jwt import load_signing_key


@pytest.fixture(name="private_key", scope="module")
def private_key_fixture():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(name="private_pem", scope="module")
def private_pem_fixture(private_key):
    return private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


@pytest.fixture(name="public_pem", scope="module")
def public_pem_fixture(private_key):
    return (
        private_key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )


def test_load_signing_key_returns_a_key_that_signs(private_pem, public_pem):
    signing_key = load_signing_key(private_pem)

    token = jwt.encode({"sub": "user"}, signing_key, algorithm=TokenAuthority.ALGORITHM)

    assert isinstance(signing_key, Key)
    assert jwt.decode(token, public_pem, algorithms=[TokenAuthority.ALGORITHM]) == {
        "sub": "user"
    }


def test_load_signing_key_loads_a_pem_one_time(private_pem):
    assert load_signing_key(private_pem) is load_signing_key(private_pem)


@pytest.mark.parametrize("value", ["BROKEN_KEY", "", None])
def test_load_signing_key_returns_an_invalid_value_unchanged(value):
    assert load_signing_key(value) == value
