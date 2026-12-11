import pytest

from duo_workflow_service.client_capabilities import (
    FILE_ACCESS_POLICY_CAPABILITY,
    client_owns_path_policy,
    is_client_capable,
)
from lib.context import client_capabilities, gitlab_version


@pytest.fixture(name="gl_version_supported")
def gl_version_supported_fixture():
    """Set GitLab version to a supported version (18.7.0+)."""
    gitlab_version.set("18.7.0")
    yield
    gitlab_version.set(None)


@pytest.fixture(name="gl_version_unsupported")
def gl_version_unsupported_fixture():
    """Set GitLab version to an unsupported version (<18.7.0)."""
    gitlab_version.set("18.3.0")
    yield
    gitlab_version.set(None)


@pytest.mark.usefixtures("gl_version_supported")
def test_is_client_capable_in_supported_gitlab_version():
    """Test that is_client_capable returns True only when all capabilities are declared."""
    client_capabilities.set({"feature_a", "feature_b"})
    assert is_client_capable(frozenset({"feature_a"})) is True
    assert is_client_capable(frozenset({"feature_b"})) is True
    assert is_client_capable(frozenset({"feature_a", "feature_b"})) is True
    assert is_client_capable(frozenset({"feature_c"})) is False
    assert is_client_capable(frozenset({"feature_a", "feature_c"})) is False


@pytest.mark.usefixtures("gl_version_unsupported")
def test_is_client_capable_in_unsupported_gitlab_version():
    """Test that is_client_capable returns False when the GitLab version is below 18.7.0."""
    client_capabilities.set({"feature_a", "feature_b"})
    assert is_client_capable(frozenset({"feature_a"})) is False
    assert is_client_capable(frozenset({"feature_b"})) is False
    assert is_client_capable(frozenset({"feature_c"})) is False


def test_file_access_policy_capability_wire_name():
    assert FILE_ACCESS_POLICY_CAPABILITY == "file_access_policy"


@pytest.mark.parametrize(
    "declared,version,expected",
    [
        ({"file_access_policy"}, "18.7.0", True),
        (set(), "18.7.0", False),
        ({"file_access_policy"}, "18.3.0", False),
        ({"file_access_policy"}, None, False),
    ],
)
def test_client_owns_path_policy(declared, version, expected):
    caps = client_capabilities.set(declared)
    ver = gitlab_version.set(version)
    try:
        assert client_owns_path_policy() is expected
    finally:
        gitlab_version.reset(ver)
        client_capabilities.reset(caps)
