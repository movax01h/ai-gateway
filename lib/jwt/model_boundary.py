"""The model boundary a request carries, read from its verified token or, beside a CustomersDot token, a header.

GitLab Rails signs the boundary into the tokens it issues as the ``gitlab_model_boundary`` claim. CustomersDot
tokens can't carry it, so Rails sends the same JSON in the ``x-gitlab-model-boundary`` header beside them. Which
of the two counts depends only on who issued the verified token:

- a GitLab instance (gitlab.com, or the customer's instance for a self-hosted gateway): the claim;
- CustomersDot: the header;
- this service (``gitlab-ai-gateway``), for tokens it minted for a client: the claim. The header is never read,
    because a client writes its own headers.

No claim and no header means the boundary is off and nothing changes. A boundary that is present but can't be
read denies everything.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from lib.jwt.instance_id import _normalise_url, is_customers_dot_issuer

__all__ = [
    "ALLOWED_MODEL_REFS_CLAIM",
    "MAX_MODEL_BOUNDARY_BYTES",
    "MODEL_BOUNDARY_APPLIED_HEADER",
    "MODEL_BOUNDARY_CLAIM",
    "MODEL_BOUNDARY_HEADER",
    "MODEL_BOUNDARY_SET_ASIDE_HEADER",
    "MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED",
    "MODEL_BOUNDARY_VERSION",
    "MODEL_HEADER",
    "MODEL_PROVIDER_HEADER",
    "POLICY_VERSION_HEADER",
    "SERVED_MODEL_HEADERS",
    "BoundaryLevel",
    "ModelBoundary",
    "allowed_identifiers",
    "applied_policy_versions",
    "boundary_in_header",
    "issued_by_gitlab",
    "model_boundary_claim_from_header",
    "parse_model_boundary",
    "read_allowed_model_refs",
    "resolve_model_boundary",
    "served_model_headers",
]

MODEL_BOUNDARY_CLAIM = "gitlab_model_boundary"
MODEL_BOUNDARY_HEADER = "x-gitlab-model-boundary"
# The HTTP response header in which the AI Gateway confirms the boundary it applied, for GitLab to check.
MODEL_BOUNDARY_APPLIED_HEADER = "x-gitlab-model-boundary-applied"
# Starts every confirmation, as Claim::CONFIRMATION_PREFIX starts what Rails expects, so that one for a boundary with no
# saved levels is never empty.
_MODEL_BOUNDARY_CONFIRMATION_PREFIX = "v1:"
# What ran, on every response the boundary allowed: the catalog identifier, its catalog provider, and every
# level's policy version, top first.
MODEL_HEADER = "x-gitlab-model"
MODEL_PROVIDER_HEADER = "x-gitlab-model-provider"
POLICY_VERSION_HEADER = "x-gitlab-policy-version"
SERVED_MODEL_HEADERS = (MODEL_HEADER, MODEL_PROVIDER_HEADER, POLICY_VERSION_HEADER)
# The model an administrator chose for the feature that the boundary set aside for the GitLab default, or
# MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED when Where models run set aside its self-hosted model. Rails writes it on the Duo
# Workflow Service stream for the Agentic Chat note only. It decides nothing.
MODEL_BOUNDARY_SET_ASIDE_HEADER = "x-gitlab-model-boundary-set-aside"
# Never a catalog identifier, so it can't be read as a model ref.
MODEL_BOUNDARY_SET_ASIDE_SELF_HOSTED = "self-hosted"
ALLOWED_MODEL_REFS_CLAIM = "gitlab_allowed_model_refs"
# Provider variants of a ref share its allowlist entry (e.g. claude_fable_5_vertex).
_PROVIDER_VARIANT_SUFFIXES = ("", "_vertex", "_bedrock")
MAX_MODEL_BOUNDARY_BYTES = 3072

MODEL_BOUNDARY_VERSION = 1
_HOSTING_KEYS = ("gitlab_hosted_models_allowed", "self_hosted_models_allowed")
_LIST_KEYS = ("countries", "families", "providers", "models")
_REASONS = frozenset({"cost", "no_zdr", "other"})


@dataclass(frozen=True)
class BoundaryLevel:
    set_by: str
    policy_version: int
    countries: frozenset[str] = frozenset()
    families: frozenset[str] = frozenset()
    providers: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()
    reasons: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelBoundary:
    """A resolved boundary. ``malformed`` denies everything, whatever the other fields say.

    ``allowed_model_refs`` is the ``gitlab_allowed_model_refs`` claim of the same token (None when absent), which a
    re-route to another provider variant must also respect.
    """

    gitlab_hosted_models_allowed: bool = False
    self_hosted_models_allowed: bool = False
    levels: tuple[BoundaryLevel, ...] = ()
    malformed: bool = False
    allowed_model_refs: Optional[frozenset[str]] = None

    def instance_level(self) -> Optional[BoundaryLevel]:
        return next(
            (level for level in self.levels if level.set_by == "instance"), None
        )


_MALFORMED = ModelBoundary(malformed=True)


def applied_policy_versions(boundary: Optional[ModelBoundary]) -> Optional[str]:
    """The prefix, then every level's policy version, top first, comma-separated: what Rails expects confirmed.

    None when there is no readable boundary to confirm.
    """
    if boundary is None or boundary.malformed:
        return None
    return _MODEL_BOUNDARY_CONFIRMATION_PREFIX + ",".join(
        str(level.policy_version) for level in boundary.levels
    )


def served_model_headers(
    boundary: Optional[ModelBoundary], served: Optional[Any]
) -> list[tuple[str, str]]:
    """The headers that say what ran, or none when there is no readable boundary or no record of what ran.

    ``served`` is a ``lib.context.model.ServedModel``. A boundary with no saved level reports version 0, as a refusal
    with no level to name does.
    """
    if boundary is None or boundary.malformed or served is None:
        return []
    versions = ",".join(str(level.policy_version) for level in boundary.levels) or "0"
    return [
        (MODEL_HEADER, served.identifier),
        (MODEL_PROVIDER_HEADER, served.provider),
        (POLICY_VERSION_HEADER, versions),
    ]


def issued_by_gitlab(claims: Optional[Any], instance_url: Optional[str]) -> bool:
    """Whether a verified token is one no client holds: signed by the GitLab instance, or issued by CustomersDot."""
    issuer = getattr(claims, "issuer", None)
    if not isinstance(issuer, str) or not issuer.strip():
        return False
    if is_customers_dot_issuer(issuer):
        return True
    return bool(instance_url) and _normalise_url(issuer) == _normalise_url(
        instance_url or ""
    )


def _compact_size(value: Any) -> int:
    return len(
        json.dumps(
            {MODEL_BOUNDARY_CLAIM: value}, separators=(",", ":"), ensure_ascii=True
        ).encode()
    )


def _strings(value: Any) -> Optional[frozenset[str]]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return frozenset(value)


def _level(value: Any) -> Optional[BoundaryLevel]:
    if not isinstance(value, dict):
        return None
    set_by, version = value.get("set_by"), value.get("policy_version")
    if not isinstance(set_by, str) or not set_by:
        return None
    if not isinstance(version, int) or isinstance(version, bool):
        return None

    lists: dict[str, frozenset[str]] = {}
    for key in _LIST_KEYS:
        if key not in value:
            continue
        if (items := _strings(value[key])) is None:
            return None
        lists[key] = items

    reasons = value.get("reasons", {})
    if not isinstance(reasons, dict) or not all(
        isinstance(ref, str) and isinstance(reason, str) and reason in _REASONS
        for ref, reason in reasons.items()
    ):
        return None

    return BoundaryLevel(
        set_by=set_by, policy_version=version, reasons=dict(reasons), **lists
    )


def read_allowed_model_refs(extra: Mapping[str, Any]) -> Optional[frozenset[str]]:
    """The token's ``gitlab_allowed_model_refs``, or None when it has none.

    A malformed allowlist denies everything.
    """
    if ALLOWED_MODEL_REFS_CLAIM not in extra:
        return None
    return _strings(extra[ALLOWED_MODEL_REFS_CLAIM]) or frozenset()


def allowed_identifiers(refs: Iterable[str]) -> frozenset[str]:
    """The catalog identifiers an allowlist of refs permits: each ref and its provider variants."""
    return frozenset(
        f"{ref}{suffix}" for ref in refs for suffix in _PROVIDER_VARIANT_SUFFIXES
    )


def parse_model_boundary(
    value: Any, allowed_model_refs: Optional[frozenset[str]] = None
) -> ModelBoundary:
    """Read a ``gitlab_model_boundary`` claim value.

    Anything that isn't the documented shape is malformed.
    """
    if not isinstance(value, dict) or _compact_size(value) > MAX_MODEL_BOUNDARY_BYTES:
        return _MALFORMED
    version = value.get("v")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != MODEL_BOUNDARY_VERSION
    ):
        return _MALFORMED
    if not all(isinstance(value.get(key), bool) for key in _HOSTING_KEYS):
        return _MALFORMED
    raw_levels = value.get("levels")
    if not isinstance(raw_levels, list):
        return _MALFORMED
    levels = [_level(level) for level in raw_levels]
    if any(level is None for level in levels):
        return _MALFORMED

    return ModelBoundary(
        gitlab_hosted_models_allowed=value["gitlab_hosted_models_allowed"],
        self_hosted_models_allowed=value["self_hosted_models_allowed"],
        levels=tuple(level for level in levels if level is not None),
        allowed_model_refs=allowed_model_refs,
    )


def model_boundary_claim_from_header(header_value: str) -> Optional[Any]:
    """The claim value carried by an ``x-gitlab-model-boundary`` header, or None when the header is malformed.

    The header is the compact JSON of ``{"gitlab_model_boundary": …}``, the same bytes the size limit measures.
    """
    if len(header_value.encode()) > MAX_MODEL_BOUNDARY_BYTES:
        return None
    try:
        wrapper = json.loads(header_value)
    except (ValueError, RecursionError):
        return None
    if not isinstance(wrapper, dict) or set(wrapper) != {MODEL_BOUNDARY_CLAIM}:
        return None
    value = wrapper[MODEL_BOUNDARY_CLAIM]
    if parse_model_boundary(value).malformed:
        return None
    return value


def boundary_in_header(claims: Optional[Any], instance_url: Optional[str]) -> bool:
    """Whether a verified token's boundary travels in the header: the token is CustomersDot's.

    An issuer can be both the GitLab instance the service trusts (``instance_url``) and a configured CustomersDot
    URL, as on a development instance where Rails stands in for CustomersDot. Such a token's claim decides when it has
    one, and the header otherwise, so that neither reading drops the boundary.
    """
    issuer = getattr(claims, "issuer", None)
    if not is_customers_dot_issuer(issuer):
        return False
    if (
        instance_url
        and isinstance(issuer, str)
        and _normalise_url(issuer) == _normalise_url(instance_url)
    ):
        return MODEL_BOUNDARY_CLAIM not in (getattr(claims, "extra", None) or {})
    return True


def resolve_model_boundary(
    claims: Optional[Any],
    header_value: Optional[str],
    instance_url: Optional[str] = None,
) -> Optional[ModelBoundary]:
    """The boundary of a request whose token is verified, or None when the request carries none.

    Args:
        claims: The verified token's claims.
        header_value: The ``x-gitlab-model-boundary`` header, or None when the request has none. It counts only
            beside a CustomersDot token.
        instance_url: The URL of the GitLab instance whose keys this service trusts.
    """
    if claims is None:
        return None
    extra = getattr(claims, "extra", None) or {}

    if boundary_in_header(claims, instance_url):
        if header_value is None:
            return None
        value = model_boundary_claim_from_header(header_value)
        return _MALFORMED if value is None else parse_model_boundary(value)

    if MODEL_BOUNDARY_CLAIM not in extra:
        return None
    return parse_model_boundary(
        extra[MODEL_BOUNDARY_CLAIM], read_allowed_model_refs(extra)
    )
