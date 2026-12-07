import pytest

from lib.jwt import (
    GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM,
    GITLAB_BILLING_SUBJECT_ID_CLAIM,
    GITLAB_GLOBAL_USER_ID_CLAIM,
    GITLAB_SUBJECT_TYPE_CLAIM,
    GITLAB_USER_ID_CLAIM,
    billing_subject_global_user_id_from_claims_extra,
    billing_subject_id_from_claims_extra,
    global_user_id_from_claims_extra,
    global_user_id_from_header,
    parse_opaque_str,
    parse_user_id,
    subject_type_from_claims_extra,
    subject_type_from_header,
    user_id_from_claims_extra,
    user_id_from_header,
)


def test_claim_name_constants():
    """Lock the claim names the monolith ships in Cloud Connector tokens."""
    assert GITLAB_USER_ID_CLAIM == "gitlab_user_id"
    assert GITLAB_GLOBAL_USER_ID_CLAIM == "gitlab_global_user_id"
    assert GITLAB_SUBJECT_TYPE_CLAIM == "gitlab_subject_type"
    assert GITLAB_BILLING_SUBJECT_ID_CLAIM == "gitlab_billing_subject_id"
    assert (
        GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM
        == "gitlab_billing_subject_global_user_id"
    )


class TestParseUserId:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (42, "42"),
            ("77", "77"),
            (1, "1"),
            ("1", "1"),
            (True, None),
            (False, None),
            (42.9, None),
            ("42.9", None),
            (0, None),
            ("0", None),
            (-1, None),
            ("-1", None),
            (None, None),
            ("", None),
            ("not-a-number", None),
            ("forged-1", None),
            ([42], None),
            ({"id": 42}, None),
            (" 42", None),
            ("42 ", None),
        ],
    )
    def test_parse_user_id(self, value, expected):
        assert parse_user_id(value) == expected


class TestParseOpaqueStr:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("test-global-user-id", "test-global-user-id"),
            ("gid://gitlab/User/77", "gid://gitlab/User/77"),
            ("77", "77"),
            ("human", "human"),
            ("any_subject_type", "any_subject_type"),
            (42, None),
            (True, None),
            (42.9, None),
            (None, None),
            ("", None),
            (["human"], None),
            ({"id": "test-global-user-id"}, None),
        ],
    )
    def test_parse_opaque_str(self, value, expected):
        """Any non-empty string passes through as-is."""
        assert parse_opaque_str(value) == expected


class TestUserIdFromClaimsExtra:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({"gitlab_user_id": 42}, "42"),
            ({"gitlab_user_id": "77"}, "77"),
            ({"gitlab_user_id": "forged-1"}, None),
            ({"gitlab_user_id": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_validated_claim(self, extra, expected):
        assert user_id_from_claims_extra(extra) == expected


class TestGlobalUserIdFromClaimsExtra:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({"gitlab_global_user_id": 42}, None),
            ({"gitlab_global_user_id": "77"}, "77"),
            (
                {"gitlab_global_user_id": "test-global-user-id"},
                "test-global-user-id",
            ),
            ({"gitlab_global_user_id": ""}, None),
            ({"gitlab_global_user_id": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_validated_claim(self, extra, expected):
        assert global_user_id_from_claims_extra(extra) == expected


class TestSubjectTypeFromClaimsExtra:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({"gitlab_subject_type": "human"}, "human"),
            ({"gitlab_subject_type": "service_account"}, "service_account"),
            ({"gitlab_subject_type": "other"}, "other"),
            ({"gitlab_subject_type": ""}, None),
            ({"gitlab_subject_type": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_validated_claim(self, extra, expected):
        assert subject_type_from_claims_extra(extra) == expected


class TestBillingSubjectIdFromClaimsExtra:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({"gitlab_billing_subject_id": 42}, "42"),
            ({"gitlab_billing_subject_id": "77"}, "77"),
            ({"gitlab_billing_subject_id": "forged-1"}, None),
            ({"gitlab_billing_subject_id": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_validated_claim(self, extra, expected):
        assert billing_subject_id_from_claims_extra(extra) == expected


class TestBillingSubjectGlobalUserIdFromClaimsExtra:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({"gitlab_billing_subject_global_user_id": 42}, None),
            (
                {"gitlab_billing_subject_global_user_id": "test-global-user-id"},
                "test-global-user-id",
            ),
            ({"gitlab_billing_subject_global_user_id": ""}, None),
            ({"gitlab_billing_subject_global_user_id": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_validated_claim(self, extra, expected):
        assert billing_subject_global_user_id_from_claims_extra(extra) == expected


class TestUserIdFromHeader:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("42", "42"),
            (None, None),
            ("", None),
            ("null", None),
            ("undefined", None),
            ("0", None),
            ("-1", None),
            ("not-a-number", None),
            ("forged-1", None),
        ],
    )
    def test_user_id_from_header(self, value, expected):
        assert user_id_from_header(value) == expected


class TestGlobalUserIdFromHeader:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("42", "42"),
            (None, None),
            ("", None),
            ("null", None),
            ("undefined", None),
            ("test-global-user-id", "test-global-user-id"),
            ("gid://gitlab/User/42", "gid://gitlab/User/42"),
        ],
    )
    def test_global_user_id_from_header(self, value, expected):
        assert global_user_id_from_header(value) == expected


class TestSubjectTypeFromHeader:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("human", "human"),
            ("service_account", "service_account"),
            ("bot", "bot"),
            (None, None),
            ("", None),
            ("null", None),
            ("undefined", None),
        ],
    )
    def test_subject_type_from_header(self, value, expected):
        assert subject_type_from_header(value) == expected
