"""The GitLab instance identity of an authenticated request, taken from signed JWT claims only."""

import os
from collections.abc import Mapping
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from gitlab_cloud_connector import CloudConnectorConfig, CloudConnectorUser

from lib.jwt.user_identity import parse_opaque_str

__all__ = [
    "GITLAB_ORGANIZATION_UUID_CLAIM",
    "instance_uid_claim",
    "is_customers_dot_issuer",
    "organization_log_fields",
    "organization_uuid",
    "trusted_instance_id",
    "user_without_gated_claims",
]

GITLAB_ORGANIZATION_UUID_CLAIM = "gitlab_organization_uuid"

_DEFAULT_CUSTOMERS_DOT_URL = "https://customers.gitlab.com"


def _normalise_url(url: str) -> str:
    """Strip trailing slashes and lowercase the scheme and host, so equivalent URLs compare equal."""
    parts = urlsplit(url.strip().rstrip("/"))
    return urlunsplit(
        parts._replace(scheme=parts.scheme.lower(), netloc=parts.netloc.lower())
    )


def _customers_dot_urls() -> set[str]:
    """Every URL this process may treat as CustomersDot.

    The Duo Workflow Service verifier reads DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL and the AI gateway reads
    AIGW_CUSTOMER_PORTAL_URL, so both are included, together with the production default. Empty values are skipped.
    Every source counts, not just the first one set, and the test-only mock usage quota server URL is never used.
    """
    candidates = (
        # pylint: disable-next=direct-environment-variable-reference
        os.environ.get("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", ""),
        # pylint: disable-next=direct-environment-variable-reference
        os.environ.get("AIGW_CUSTOMER_PORTAL_URL", ""),
        _DEFAULT_CUSTOMERS_DOT_URL,
    )
    return {_normalise_url(url) for url in candidates if url and url.strip()}


def is_customers_dot_issuer(issuer: Any) -> bool:
    """Whether the token's issuer matches any URL in _customers_dot_urls."""
    if not isinstance(issuer, str) or not issuer.strip():
        return False
    return _normalise_url(issuer) in _customers_dot_urls()


def trusted_instance_id(claims: Optional[Any]) -> Optional[str]:
    """Return the instance ID the request's verified JWT vouches for, or None.

    - ``gitlab_instance_uid``: assigned by CustomersDot, or copied into the tokens this gateway mints.
    - ``sub``, for tokens the GitLab instance signed itself (self-hosted models): the instance UUID.

    ``sub`` is never read from a token this gateway issued, because there it is a user, nor from a
    CustomersDot token, because there it is reported by the instance and CustomersDot does not vouch for it.

    ``gitlab_instance_id`` is deliberately not used: CustomersDot documents it as reported by the
    instance, so it can be spoofed, and request headers are not signed at all.
    """
    if claims is None:
        return None

    instance_uid = getattr(claims, "gitlab_instance_uid", None)
    if instance_uid:
        return instance_uid

    issuer = getattr(claims, "issuer", None)
    if issuer == CloudConnectorConfig().service_name or is_customers_dot_issuer(issuer):
        return None

    return getattr(claims, "subject", None) or None


def instance_uid_claim(claims: Optional[Any]) -> dict[str, Optional[str]]:
    """The ``gitlab_instance_uid`` claim to copy into a token this gateway mints for the caller.

    Self-signed tokens carry no ``gitlab_instance_uid``, and the minted token's own ``sub`` is a user,
    so the verified instance ID has to travel in the claim for later checks to find it.
    """
    return {"gitlab_instance_uid": trusted_instance_id(claims)}


def organization_uuid(claims: Optional[Any]) -> Optional[str]:
    """Return the organization UUID from a verified token, or None when unknown.

    GitLab.com (``saas``) tokens are signed by GitLab Rails, so the UUID is trusted on its own. On other realms the
    instance reports the UUID, so it is only meaningful alongside a verified instance identity. Headers are never used.
    """
    if claims is None:
        return None

    value = parse_opaque_str(getattr(claims, GITLAB_ORGANIZATION_UUID_CLAIM, None))
    if value is None and isinstance(extra := getattr(claims, "extra", None), Mapping):
        value = parse_opaque_str(extra.get(GITLAB_ORGANIZATION_UUID_CLAIM))

    if value is None or getattr(claims, "gitlab_realm", None) == "saas":
        return value

    return value if trusted_instance_id(claims) else None


def organization_log_fields(claims: Optional[Any]) -> dict[str, str]:
    """The log fields for the verified organization of a request, or an empty dict when it is unknown.

    The names differ from the ``gitlab_instance_id`` and ``gitlab_organization_id`` fields derived from request headers,
    so a verified value is never mistaken for an unverified one. A missing instance identity is left out, not None.
    """
    uuid = organization_uuid(claims)
    if uuid is None:
        return {}

    fields = {
        GITLAB_ORGANIZATION_UUID_CLAIM: uuid,
        "gitlab_instance_uid": trusted_instance_id(claims),
    }
    return {name: value for name, value in fields.items() if value}


def user_without_gated_claims(user: CloudConnectorUser) -> CloudConnectorUser:
    """The user to pass to ``TokenAuthority.encode`` so the encoder cannot re-mint a claim that failed its trust check.

    ``TokenAuthority.encode`` copies the declared ``UserClaims.gitlab_organization_uuid`` for every realm. The caller
    re-mints the value itself, through ``extra_claims``, only when ``organization_uuid`` trusts it. Add any later claim
    that needs such a gate here, so every service that mints tokens drops it the same way.
    """
    claims = user.claims
    if not claims:
        return user
    extra = claims.extra or {}
    if (
        claims.gitlab_organization_uuid in (None, "")
        and GITLAB_ORGANIZATION_UUID_CLAIM not in extra
    ):
        return user
    stripped_extra = {
        k: v for k, v in extra.items() if k != GITLAB_ORGANIZATION_UUID_CLAIM
    }
    return CloudConnectorUser(
        authenticated=user.is_authenticated,
        is_debug=user.is_debug,
        global_user_id=user.global_user_id,
        claims=claims._replace(extra=stripped_extra, gitlab_organization_uuid=None),
    )
