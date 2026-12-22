from types import SimpleNamespace

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from lib.jwt import (
    instance_uid_claim,
    organization_log_fields,
    organization_uuid,
    trusted_instance_id,
    user_without_gated_claims,
)

GATEWAY_ISSUER = "gitlab-ai-gateway"
CUSTOMERS_DOT = "https://customers.gitlab.com"


@pytest.fixture(name="gateway_service_name", autouse=True)
def gateway_service_name_fixture(monkeypatch):
    # The Cloud Connector service name is process-global; other tests (for example the
    # Duo Workflow Service `run()` tests) can leave it set to another service's name.
    monkeypatch.setenv("CLOUD_CONNECTOR_SERVICE_NAME", GATEWAY_ISSUER)
    monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
    monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)


def _claims(**overrides):
    values = {
        "issuer": "https://gitlab.example.com",
        "subject": "instance-uuid",
        "gitlab_instance_uid": "",
        "gitlab_instance_id": "reported-by-the-instance",
        "gitlab_realm": "",
        "extra": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_no_claims_has_no_instance_id():
    assert trusted_instance_id(None) is None


def test_gitlab_instance_uid_claim_is_preferred():
    claims = _claims(gitlab_instance_uid="cdot-uid", subject="other")

    assert trusted_instance_id(claims) == "cdot-uid"


def test_subject_of_an_instance_signed_token_is_the_instance_id():
    assert trusted_instance_id(_claims()) == "instance-uuid"


def test_subject_of_a_gateway_issued_token_is_a_user_not_the_instance():
    claims = _claims(issuer=GATEWAY_ISSUER, subject="hashed-user-id")

    assert trusted_instance_id(claims) is None


def test_gateway_issued_token_with_instance_uid_claim_is_trusted():
    claims = _claims(
        issuer=GATEWAY_ISSUER, subject="hashed-user-id", gitlab_instance_uid="uid"
    )

    assert trusted_instance_id(claims) == "uid"


@pytest.mark.parametrize("subject", ["", None])
def test_empty_subject_has_no_instance_id(subject):
    assert trusted_instance_id(_claims(subject=subject)) is None


def test_instance_reported_id_is_never_used():
    claims = _claims(subject="", gitlab_instance_uid="")

    assert trusted_instance_id(claims) is None


def test_instance_uid_claim_carries_the_trusted_instance_id():
    assert instance_uid_claim(_claims()) == {"gitlab_instance_uid": "instance-uuid"}


def test_instance_uid_claim_is_none_for_a_gateway_issued_token():
    claims = _claims(issuer=GATEWAY_ISSUER, subject="hashed-user-id")

    assert instance_uid_claim(claims) == {"gitlab_instance_uid": None}


@pytest.mark.parametrize("issuer", [CUSTOMERS_DOT, CUSTOMERS_DOT + "/"])
def test_subject_of_a_customers_dot_token_is_not_the_instance_id(issuer):
    claims = _claims(issuer=issuer, subject="instance-uuid")

    assert trusted_instance_id(claims) is None
    assert instance_uid_claim(claims) == {"gitlab_instance_uid": None}


@pytest.mark.parametrize("issuer", [CUSTOMERS_DOT, CUSTOMERS_DOT + "/"])
def test_customers_dot_token_with_instance_uid_claim_is_trusted(issuer):
    claims = _claims(issuer=issuer, subject="instance-uuid", gitlab_instance_uid="uid")

    assert trusted_instance_id(claims) == "uid"


@pytest.mark.parametrize(
    ("env", "configured"),
    [
        (
            "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL",
            "https://customers.example.com/",
        ),
        ("AIGW_CUSTOMER_PORTAL_URL", "https://customers.example.com"),
    ],
)
@pytest.mark.parametrize(
    "issuer", ["https://customers.example.com", "https://customers.example.com/"]
)
def test_configured_customers_dot_url_is_the_customers_dot_issuer(
    monkeypatch, env, configured, issuer
):
    monkeypatch.setenv(env, configured)

    assert trusted_instance_id(_claims(issuer=issuer)) is None


@pytest.mark.parametrize(
    ("issuer_env", "other_env"),
    [
        ("AIGW_CUSTOMER_PORTAL_URL", "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL"),
        ("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", "AIGW_CUSTOMER_PORTAL_URL"),
    ],
)
def test_customers_dot_issuer_is_recognised_when_the_urls_disagree(
    monkeypatch, issuer_env, other_env
):
    monkeypatch.setenv(issuer_env, "https://customers.example.com")
    monkeypatch.setenv(other_env, "https://customers.staging.example.com")

    claims = _claims(issuer="https://customers.example.com")

    assert trusted_instance_id(claims) is None


def test_default_customers_dot_url_is_recognised_when_both_are_configured(
    monkeypatch,
):
    monkeypatch.setenv(
        "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", "https://customers.example.com"
    )
    monkeypatch.setenv("AIGW_CUSTOMER_PORTAL_URL", "https://customers.example.com")

    assert trusted_instance_id(_claims(issuer=CUSTOMERS_DOT)) is None


@pytest.mark.parametrize(
    "issuer", ["HTTPS://Customers.GitLab.com", "https://CUSTOMERS.gitlab.com//"]
)
def test_customers_dot_issuer_scheme_and_host_are_case_insensitive(issuer):
    assert trusted_instance_id(_claims(issuer=issuer)) is None


@pytest.mark.parametrize("env_value", ["", "   "])
def test_empty_customers_dot_url_is_skipped(monkeypatch, env_value):
    monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", env_value)
    monkeypatch.setenv("AIGW_CUSTOMER_PORTAL_URL", env_value)

    # An empty configured URL must not make an empty issuer count as CustomersDot.
    assert trusted_instance_id(_claims(issuer="")) == "instance-uuid"
    assert trusted_instance_id(_claims()) == "instance-uuid"
    assert trusted_instance_id(_claims(issuer=CUSTOMERS_DOT)) is None


@pytest.mark.parametrize(
    "issuer", ["https://gitlab.example.com", "https://gitlab.example.com/"]
)
def test_subject_of_a_self_signed_token_is_still_the_instance_id(issuer):
    assert trusted_instance_id(_claims(issuer=issuer)) == "instance-uuid"


ORG_UUID = "5a3c7a4e-0000-4000-8000-000000000001"


def _org_claims(style="extra", realm="saas", value=ORG_UUID, **overrides):
    """Claims of a SaaS token by default, with no instance identity (Rails-signed, issuer is GitLab.com)."""
    values = {
        "issuer": "https://gitlab.com",
        "subject": "",
        "gitlab_realm": realm,
        "extra": {},
        **overrides,
    }
    if style == "extra":
        values["extra"] = {**values["extra"], "gitlab_organization_uuid": value}
    else:
        values["gitlab_organization_uuid"] = value
    return _claims(**values)


@pytest.mark.parametrize("style", ["extra", "attribute"])
class TestOrganizationUuid:
    def test_saas_token_is_trusted_without_an_instance_id(self, style):
        assert organization_uuid(_org_claims(style)) == ORG_UUID

    @pytest.mark.parametrize("realm", ["self-managed", "dedicated"])
    def test_instance_reported_value_is_trusted_next_to_an_instance_uid(
        self, style, realm
    ):
        claims = _org_claims(style, realm=realm, gitlab_instance_uid="uid")

        assert organization_uuid(claims) == ORG_UUID

    @pytest.mark.parametrize(
        "realm", ["self-managed", "dedicated", "", "unknown", None]
    )
    def test_instance_reported_value_is_unknown_without_an_instance_id(
        self, style, realm
    ):
        assert organization_uuid(_org_claims(style, realm=realm)) is None

    @pytest.mark.parametrize("value", ["", None, 42, True, ["uuid"], {"a": "b"}])
    def test_missing_or_malformed_value_is_unknown(self, style, value):
        claims = _org_claims(style, value=value, gitlab_instance_uid="uid")

        assert organization_uuid(claims) is None


def test_organization_uuid_is_unknown_without_claims():
    assert organization_uuid(None) is None


@pytest.mark.parametrize("extra", [None, {}, "not-a-mapping"])
def test_organization_uuid_is_unknown_without_a_usable_extra(extra):
    claims = _claims(gitlab_realm="saas", extra=extra)

    assert organization_uuid(claims) is None


def test_organization_uuid_never_reads_the_instance_reported_ids():
    claims = _claims(
        gitlab_realm="saas",
        gitlab_organization_id="1",
        extra={"gitlab_organization_id": "1"},
    )

    assert organization_uuid(claims) is None


class TestOrganizationLogFields:
    def test_no_claims_has_no_fields(self):
        assert organization_log_fields(None) == {}

    def test_unknown_organization_has_no_fields(self):
        assert organization_log_fields(_claims(gitlab_realm="saas")) == {}

    def test_saas_token_without_an_instance_id_omits_the_instance_uid(self):
        assert organization_log_fields(_org_claims()) == {
            "gitlab_organization_uuid": ORG_UUID
        }

    def test_saas_token_with_an_instance_id_logs_both(self):
        claims = _org_claims(gitlab_instance_uid="uid")

        assert organization_log_fields(claims) == {
            "gitlab_organization_uuid": ORG_UUID,
            "gitlab_instance_uid": "uid",
        }

    def test_untrusted_self_managed_token_has_no_fields(self):
        assert organization_log_fields(_org_claims(realm="self-managed")) == {}


class TestUserWithoutGatedClaims:
    @pytest.mark.parametrize(
        "user",
        [
            CloudConnectorUser(authenticated=True, is_debug=True),
            CloudConnectorUser(authenticated=True, claims=UserClaims()),
            CloudConnectorUser(
                authenticated=True, claims=UserClaims(extra={"other": "value"})
            ),
        ],
    )
    def test_returns_the_same_user_when_there_is_nothing_to_strip(self, user):
        assert user_without_gated_claims(user) is user

    @pytest.mark.parametrize(
        "claims",
        [
            UserClaims(gitlab_organization_uuid=ORG_UUID),
            UserClaims(extra={"gitlab_organization_uuid": ORG_UUID}),
        ],
    )
    def test_strips_the_organization_uuid_without_changing_the_original(self, claims):
        user = CloudConnectorUser(
            authenticated=True,
            global_user_id="user-1",
            claims=claims._replace(
                scopes=["duo_agent_platform"],
                extra={**(claims.extra or {}), "gitlab_root_namespace_id": "123"},
            ),
        )

        stripped = user_without_gated_claims(user)

        assert stripped.claims.gitlab_organization_uuid is None
        assert stripped.claims.extra == {"gitlab_root_namespace_id": "123"}
        assert stripped.claims.scopes == ["duo_agent_platform"]
        assert stripped.global_user_id == "user-1"
        assert user.claims.gitlab_organization_uuid == claims.gitlab_organization_uuid
        assert "gitlab_root_namespace_id" in user.claims.extra
