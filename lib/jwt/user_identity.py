from collections.abc import Mapping
from typing import Any

GITLAB_USER_ID_CLAIM = "gitlab_user_id"
GITLAB_GLOBAL_USER_ID_CLAIM = "gitlab_global_user_id"
GITLAB_SUBJECT_TYPE_CLAIM = "gitlab_subject_type"
GITLAB_BILLING_SUBJECT_ID_CLAIM = "gitlab_billing_subject_id"
GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM = "gitlab_billing_subject_global_user_id"

# Values Rails can legitimately send that carry no identity information.
_ABSENT_HEADER_VALUES = frozenset({None, "", "null", "undefined"})


def parse_user_id(value: object) -> str | None:
    """Parse and validate a raw value as a user ID.

    Accepts only plain `int` (positive) or decimal `str` (positive), normalized
    to `str`. Booleans, floats, negative values, zero, and all other types are
    rejected. CustomersDot keys the `:user` consumer on this value, so only the
    canonical decimal form is allowed through.

    Args:
        value: The raw claim value to validate.

    Returns:
        The decimal user ID as a `str` if the value is valid, otherwise `None`.
    """
    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return str(value) if value > 0 else None

    if isinstance(value, str) and value.isdecimal():
        user_id = int(value)
        return str(user_id) if user_id > 0 else None

    return None


def parse_opaque_str(value: object) -> str | None:
    """Parse a raw value as an opaque string, such as a global user ID or subject type.

    These values are minted by GitLab Rails, so any non-empty `str` is accepted
    as-is. All other types are rejected.

    Args:
        value: The raw claim or header value to validate.

    Returns:
        The value if it is a non-empty `str`, otherwise `None`.
    """
    if isinstance(value, str) and value:
        return value

    return None


def user_id_from_claims_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Read `gitlab_user_id` from verified JWT claims.

    This is the authoritative strategy: `extra` must be sourced from claims that
    have already been cryptographically verified (for example
    `CloudConnectorUser.claims.extra`). Use `user_id_from_header` for the realms
    that carry no such claim.
    """
    jwt_user_id = extra.get(GITLAB_USER_ID_CLAIM) if extra else None

    return parse_user_id(jwt_user_id)


def global_user_id_from_claims_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Read `gitlab_global_user_id` from verified JWT claims.

    This is the authoritative strategy: `extra` must be sourced from claims that
    have already been cryptographically verified (for example
    `CloudConnectorUser.claims.extra`). Use `global_user_id_from_header` for the
    realms that carry no such claim.
    """
    jwt_global_user_id = extra.get(GITLAB_GLOBAL_USER_ID_CLAIM) if extra else None

    return parse_opaque_str(jwt_global_user_id)


def subject_type_from_claims_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Read `gitlab_subject_type` from verified JWT claims.

    This is the authoritative strategy: `extra` must be sourced from claims that
    have already been cryptographically verified (for example
    `CloudConnectorUser.claims.extra`). Use `subject_type_from_header` for the
    realms that carry no such claim.
    """
    jwt_subject_type = extra.get(GITLAB_SUBJECT_TYPE_CLAIM) if extra else None

    return parse_opaque_str(jwt_subject_type)


def billing_subject_id_from_claims_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Read `gitlab_billing_subject_id` from verified JWT claims.

    No header reader exists on purpose: only SaaS tokens carry this claim, and
    other realms bill the user.
    """
    return parse_user_id(extra.get(GITLAB_BILLING_SUBJECT_ID_CLAIM) if extra else None)


def billing_subject_global_user_id_from_claims_extra(
    extra: Mapping[str, Any] | None,
) -> str | None:
    """Read `gitlab_billing_subject_global_user_id` from verified JWT claims.

    No header reader exists on purpose: only SaaS tokens carry this claim, and
    other realms bill the user.
    """
    return parse_opaque_str(
        extra.get(GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM) if extra else None
    )


def user_id_from_header(value: str | None) -> str | None:
    """Read the user ID from the `x-gitlab-user-id` header.

    The header is client-controlled, so this is only the correct strategy for
    realms that carry no `gitlab_user_id` JWT claim (self-managed, dedicated,
    and auth-bypass paths). SaaS must use `user_id_from_claims_extra`.
    """
    if value in _ABSENT_HEADER_VALUES:
        return None

    return parse_user_id(value)


def global_user_id_from_header(value: str | None) -> str | None:
    """Read the global user ID from the `X-Gitlab-Global-User-Id` header.

    The header is client-controlled, so this is only the correct strategy for
    realms that carry no `gitlab_global_user_id` JWT claim (self-managed,
    dedicated, and auth-bypass paths). SaaS must use
    `global_user_id_from_claims_extra`.
    """
    if value in _ABSENT_HEADER_VALUES:
        return None

    return parse_opaque_str(value)


def subject_type_from_header(value: str | None) -> str | None:
    """Read the subject type from the `X-Gitlab-Subject-Type` header.

    The header is client-controlled, so this is only the correct strategy for
    realms that carry no `gitlab_subject_type` JWT claim (self-managed,
    dedicated, and auth-bypass paths). SaaS must use
    `subject_type_from_claims_extra`.
    """
    if value in _ABSENT_HEADER_VALUES:
        return None

    return parse_opaque_str(value)
