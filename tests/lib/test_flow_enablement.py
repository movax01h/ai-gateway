# pylint: disable=direct-environment-variable-reference
import json
import os
from unittest.mock import patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from structlog.testing import capture_logs

from lib.context import gitlab_version
from lib.flow_enablement import (
    enabled_gated_flows,
    is_flow_enabled,
    is_gitlab_com_signed,
    listed_open_flow_allowed,
    refused_while_not_enforced,
)

ALLOWED = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
GITLAB = "https://gitlab.com"
ENV = "DUO_WORKFLOW_AUTH__ENABLED_FLOW_INSTANCE_UIDS"
ENFORCE_ENV = "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT"
OPEN_ENV = "DUO_WORKFLOW_AUTH__OPEN_GATED_FLOWS"
SERVICE = "gitlab-duo-workflow-service"
GATED = "gated_flow"
LISTED = "bl_security"


@pytest.fixture(autouse=True)
def _gated_flow():
    with patch("lib.flow_enablement.GATED_FLOWS", frozenset({GATED})):
        yield


@pytest.fixture(autouse=True)
def _gitlab_version():
    token = gitlab_version.set("19.6.0")
    yield
    gitlab_version.reset(token)


@pytest.fixture(autouse=True)
def _service_name():
    env = {
        "CLOUD_CONNECTOR_SERVICE_NAME": SERVICE,
        ENFORCE_ENV: "true",
        "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL": "https://customers.gitlab.com",
    }
    with patch.dict(os.environ, env):
        yield


def _user(
    instance_uid: str = OTHER,
    issuer: str = "https://customers.gitlab.com",
    realm: str = "self-managed",
    extra: dict | None = None,
    is_debug: bool = False,
) -> CloudConnectorUser:
    return CloudConnectorUser(
        authenticated=True,
        is_debug=is_debug,
        claims=UserClaims(
            issuer=issuer,
            gitlab_realm=realm,
            gitlab_instance_uid=instance_uid,
            extra=extra or {},
        ),
    )


def _subject_only_user(issuer: str = "https://customers.gitlab.com"):
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            issuer=issuer, subject=ALLOWED, gitlab_realm="saas", gitlab_instance_uid=""
        ),
    )


def _enabled(user: CloudConnectorUser, allowlist: str, flow=GATED) -> bool:
    with patch.dict(os.environ, {ENV: allowlist}):
        return is_flow_enabled(user, flow, gitlab_issuer=GITLAB)


@pytest.mark.parametrize(
    ("uid", "expected"),
    [
        (ALLOWED, True),
        (ALLOWED.upper(), True),
        (ALLOWED.replace("-", ""), True),
        (OTHER, False),
        ("", False),
        ("not-a-uuid", False),
    ],
)
def test_allowlisted_instance(uid, expected):
    assert _enabled(_user(uid), json.dumps({GATED: [ALLOWED]})) is expected


@pytest.mark.parametrize(
    "allowlist",
    [
        "",
        "   ",
        "{not json",
        "[]",
        '"gated_flow"',
        json.dumps({GATED: ALLOWED}),
    ],
)
def test_empty_or_malformed_allowlist_enables_nothing(allowlist):
    assert _enabled(_user(ALLOWED), allowlist) is False


def test_malformed_uids_are_dropped_and_logged():
    allowlist = json.dumps({GATED: ["bad", 42, ALLOWED.upper()]})

    with capture_logs() as logs:
        assert _enabled(_user(ALLOWED), allowlist) is True

    assert [log["dropped"] for log in logs] == [2]


@pytest.mark.parametrize(
    "issuer", ["https://customers.gitlab.com", "https://customers.gitlab.com/"]
)
def test_customers_dot_subject_is_not_allowlisted(issuer):
    allowlist = json.dumps({GATED: [ALLOWED]})

    assert _enabled(_subject_only_user(issuer), allowlist) is False


def test_entries_for_flows_not_gated_are_logged_without_their_uids():
    allowlist = json.dumps(
        {GATED: [ALLOWED], "bl_security": [OTHER], "bl_securty": [OTHER]}
    )

    with capture_logs() as logs:
        assert _enabled(_user(ALLOWED), allowlist) is True

    assert logs == [
        {
            "event": "Flow allowlist entry is not a gated flow",
            "flow": "bl_securty",
            "log_level": "warning",
        }
    ]


def test_allowlist_is_per_flow():
    allowlist = json.dumps({"other_flow": [ALLOWED]})

    assert _enabled(_user(ALLOWED), allowlist) is False


@pytest.mark.parametrize("flow", ["developer", "bl_security"])
@pytest.mark.parametrize("enforce", ["true", ""])
def test_flows_not_gated_are_enabled(flow, enforce):
    with patch.dict(os.environ, {ENFORCE_ENV: enforce, OPEN_ENV: ""}):
        assert _enabled(_user(), "", flow=flow) is True


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        pytest.param(_user(issuer=GITLAB, realm="saas"), True, id="gitlab-com-signed"),
        pytest.param(_user(issuer=GITLAB + "/", realm="saas"), True, id="slash"),
        pytest.param(_user(issuer=GITLAB), False, id="gitlab-com-signer-not-saas"),
        pytest.param(_user(realm="saas"), False, id="customers-dot-saas"),
        pytest.param(
            _user(issuer=SERVICE, extra={"gitlab_com_verified": True}),
            True,
            id="minted-for-gitlab-com",
        ),
        pytest.param(_user(issuer=SERVICE, realm="saas"), False, id="minted-saas"),
        pytest.param(
            _user(issuer=GITLAB, realm="saas", extra={"gitlab_com_verified": "true"}),
            True,
            id="claim-ignored-off-minted-tokens",
        ),
        pytest.param(
            _user(extra={"gitlab_com_verified": True}), False, id="claim-not-minted"
        ),
        pytest.param(_user(is_debug=True), True, id="debug"),
    ],
)
def test_gitlab_com_and_debug_callers(user, expected):
    assert _enabled(user, "") is expected


@pytest.mark.parametrize(
    ("configured", "issuer"),
    [(GITLAB + "/", GITLAB), (GITLAB, GITLAB + "/"), (GITLAB + "/", GITLAB + "/")],
)
def test_gitlab_com_issuer_ignores_trailing_slash(configured, issuer):
    user = _user(issuer=issuer, realm="saas")

    with patch.dict(os.environ, {ENV: ""}):
        assert is_flow_enabled(user, GATED, gitlab_issuer=configured) is True


@pytest.mark.parametrize("enforce", ["", "false", "0"])
@pytest.mark.parametrize(
    ("user", "expected"),
    [
        pytest.param(_user(ALLOWED), False, id="allowlisted"),
        pytest.param(_user(issuer=GITLAB, realm="saas"), True, id="gitlab-com"),
    ],
)
def test_allowlist_not_read_without_enforcement(enforce, user, expected):
    with patch.dict(os.environ, {ENFORCE_ENV: enforce}):
        assert _enabled(user, json.dumps({GATED: [ALLOWED]})) is expected


@pytest.mark.parametrize("enforce", ["true\n", " 1 ", "TRUE"])
def test_enforcement_switch_ignores_surrounding_whitespace(enforce):
    with patch.dict(os.environ, {ENFORCE_ENV: enforce}):
        assert _enabled(_user(ALLOWED), json.dumps({GATED: [ALLOWED]})) is True


def test_enabled_gated_flows():
    allowlist = json.dumps({GATED: [ALLOWED]})

    with patch.dict(os.environ, {ENV: allowlist}):
        assert enabled_gated_flows(_user(ALLOWED), gitlab_issuer=GITLAB) == [
            "bl_security",
            GATED,
        ]
        assert enabled_gated_flows(_user(OTHER), gitlab_issuer=GITLAB) == [
            "bl_security"
        ]


@pytest.mark.parametrize(
    ("open_flows", "enforce", "expected"),
    [
        (GATED, "true", ["bl_security", GATED]),
        (f" developer , {GATED} ", "true", ["bl_security", GATED]),
        ("gated_flow_extra", "true", ["bl_security"]),
        (GATED, "", ["bl_security"]),
    ],
)
def test_open_gated_flows_enable_every_instance(open_flows, enforce, expected):
    with patch.dict(os.environ, {OPEN_ENV: open_flows, ENFORCE_ENV: enforce, ENV: ""}):
        for user in (_user(OTHER), _user("")):
            assert enabled_gated_flows(user, gitlab_issuer=GITLAB) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("19.6.0", ["bl_security"]),
        ("19.6", ["bl_security"]),
        ("19.6.0.1", ["bl_security"]),
        ("19.6.0-pre", ["bl_security"]),
        ("19.6.0-pre-g1234abcd", ["bl_security"]),
        ("19.7.1", ["bl_security"]),
        ("20.0.0", ["bl_security"]),
        ("19.5.6", []),
        ("19.5.99", []),
        ("19.5.6-pre-g1234abcd", []),
        ("19", []),
        ("18.11.0", []),
        ("not-a-version", []),
        ("", []),
        (None, []),
    ],
)
def test_listed_open_flows_require_minimum_gitlab_version(version, expected):
    gitlab_version.set(version)

    with patch.dict(os.environ, {ENV: ""}):
        for user in (_user(OTHER), _user("")):
            assert enabled_gated_flows(user, gitlab_issuer=GITLAB) == expected


@pytest.mark.parametrize("version", ["19.5.6", "not-a-version", None])
def test_listed_open_flows_version_does_not_affect_allowlist(version):
    gitlab_version.set(version)

    with patch.dict(
        os.environ, {OPEN_ENV: "", ENV: json.dumps({"bl_security": [ALLOWED]})}
    ):
        assert enabled_gated_flows(_user(ALLOWED), gitlab_issuer=GITLAB) == [
            "bl_security"
        ]
        assert enabled_gated_flows(_user(OTHER), gitlab_issuer=GITLAB) == []


@pytest.mark.parametrize("version", ["19.5.6", None])
def test_open_gated_flows_below_minimum_version_fall_back_to_allowlist(version):
    gitlab_version.set(version)

    with patch.dict(
        os.environ,
        {OPEN_ENV: GATED, ENV: json.dumps({GATED: [ALLOWED]})},
    ):
        assert enabled_gated_flows(_user(ALLOWED), gitlab_issuer=GITLAB) == [GATED]
        assert enabled_gated_flows(_user(OTHER), gitlab_issuer=GITLAB) == []


@pytest.mark.parametrize("version", ["19.5.6", None])
def test_listed_open_flows_version_does_not_affect_gitlab_com(version):
    gitlab_version.set(version)

    with patch.dict(os.environ, {OPEN_ENV: ""}):
        user = _user(issuer=GITLAB, realm="saas")
        assert enabled_gated_flows(user, gitlab_issuer=GITLAB) == [
            "bl_security",
            GATED,
        ]


@pytest.mark.parametrize(
    ("user", "flow", "refused"),
    [
        pytest.param(_user(), GATED, True, id="own-token-off-gitlab-com"),
        pytest.param(_user(ALLOWED), GATED, True, id="own-token-allowlisted"),
        pytest.param(_user(issuer=GITLAB, realm="saas"), GATED, False, id="gitlab-com"),
        pytest.param(_user(issuer=SERVICE), GATED, False, id="minted-token"),
        pytest.param(_user(is_debug=True), GATED, False, id="debug"),
        pytest.param(_user(), "developer", False, id="not-gated"),
        pytest.param(_user(), "bl_security", False, id="listed-open-flow"),
    ],
)
def test_refused_while_not_enforced(user, flow, refused):
    with patch.dict(os.environ, {ENFORCE_ENV: ""}):
        assert refused_while_not_enforced(user, flow, gitlab_issuer=GITLAB) is refused


def _listed_open_flow_verdicts(user: CloudConnectorUser) -> tuple[bool, bool]:
    """is_flow_enabled and (not refused_while_not_enforced) for the real LISTED_OPEN_FLOWS flow."""
    return (
        is_flow_enabled(user, LISTED, gitlab_issuer=GITLAB),
        not refused_while_not_enforced(user, LISTED, gitlab_issuer=GITLAB),
    )


@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("19.6.0", True),
        ("19.6", True),
        ("19.6.0-pre-g1234abcd", True),
        ("19.7.1", True),
        ("19.5.6", False),
        ("19.5.6-pre-g1234abcd", False),
        (None, False),
        ("", False),
        ("not-a-version", False),
    ],
)
def test_listed_open_flow_requires_minimum_version_for_self_managed(
    enforce, version, expected
):
    gitlab_version.set(version)

    with patch.dict(os.environ, {ENFORCE_ENV: enforce, ENV: ""}):
        user = _user()
        assert _listed_open_flow_verdicts(user) == (expected, expected)
        assert listed_open_flow_allowed(user, LISTED, gitlab_issuer=GITLAB) is expected


@pytest.mark.parametrize("version", ["19.5.6", None, "not-a-version"])
@pytest.mark.parametrize(
    ("enforce", "uid", "expected"),
    [
        ("true", ALLOWED, True),
        ("true", OTHER, False),
        ("true", "", False),
        ("", ALLOWED, False),
    ],
)
def test_listed_open_flow_allowlist_is_the_fallback_below_minimum_version(
    version, enforce, uid, expected
):
    gitlab_version.set(version)
    allowlist = json.dumps({LISTED: [ALLOWED]})

    with patch.dict(os.environ, {ENFORCE_ENV: enforce, ENV: allowlist}):
        assert _listed_open_flow_verdicts(_user(uid)) == (expected, expected)


@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize("version", ["19.5.6", None, "not-a-version"])
@pytest.mark.parametrize(
    "user",
    [
        pytest.param(_user(issuer=GITLAB, realm="saas"), id="gitlab-com"),
        pytest.param(
            _user(issuer=SERVICE, extra={"gitlab_com_verified": True}),
            id="minted-for-gitlab-com",
        ),
        pytest.param(
            _user(issuer=SERVICE, extra={"flow_config_id": LISTED}),
            id="minted-for-the-flow",
        ),
        pytest.param(_user(is_debug=True), id="debug"),
    ],
)
def test_listed_open_flow_exempts_gitlab_com_minted_tokens_and_debug_users(
    enforce, version, user
):
    gitlab_version.set(version)

    with patch.dict(os.environ, {ENFORCE_ENV: enforce, ENV: ""}):
        assert _listed_open_flow_verdicts(user) == (True, True)


@pytest.mark.parametrize("enforce", ["true", ""])
@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(None, id="no-claim"),
        pytest.param({"flow_config_id": "developer"}, id="claim-for-other-flow"),
    ],
)
def test_listed_open_flow_minted_token_not_bound_to_the_flow_needs_the_version(
    enforce, extra
):
    user = _user(issuer=SERVICE, extra=extra)

    with patch.dict(os.environ, {ENFORCE_ENV: enforce, ENV: ""}):
        gitlab_version.set(None)
        assert _listed_open_flow_verdicts(user) == (False, False)

        gitlab_version.set("19.6.0")
        assert _listed_open_flow_verdicts(user) == (True, True)


def test_listed_open_flow_without_claims_needs_the_minimum_version():
    user = CloudConnectorUser(authenticated=True)

    gitlab_version.set("19.5.6")
    assert _listed_open_flow_verdicts(user) == (False, False)

    gitlab_version.set("19.6.0")
    assert _listed_open_flow_verdicts(user) == (True, True)


@pytest.mark.parametrize(
    ("configured", "issuer", "realm", "expected"),
    [
        (GITLAB, GITLAB, "saas", True),
        (GITLAB, f"{GITLAB}/", "saas", True),
        (f"{GITLAB}/", GITLAB, "saas", True),
        (GITLAB, "https://gitlab.example.com", "saas", False),
        (GITLAB, "", "saas", False),
        ("", GITLAB, "saas", False),
        (GITLAB, GITLAB, "self-managed", False),
        (GITLAB, GITLAB, None, False),
    ],
)
def test_is_gitlab_com_signed(configured, issuer, realm, expected):
    claims = UserClaims(issuer=issuer, gitlab_realm=realm)
    assert is_gitlab_com_signed(claims, configured) is expected


def test_is_gitlab_com_signed_without_claims():
    assert is_gitlab_com_signed(None, GITLAB) is False
