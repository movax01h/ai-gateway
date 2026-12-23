"""Flow execution gates and the compatibility list returned by /v1/flows/enabled."""

import json
import os
import uuid
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Mapping, Optional

import structlog
from gitlab_cloud_connector import CloudConnectorConfig
from packaging.version import InvalidVersion, Version

from lib.context import gitlab_version
from lib.jwt import trusted_instance_id

# JSON object mapping a gated or listed open flow to the instance UUIDs it is enabled for, e.g.
# {"bl_security": ["<uuid>"]}.
ENABLED_FLOW_INSTANCE_UIDS_ENV = "DUO_WORKFLOW_AUTH__ENABLED_FLOW_INSTANCE_UIDS"
# Off by default: the allowlist is not read and gated flows are refused to callers other than GitLab.com. GenerateToken
# refuses them; ExecuteWorkflow refuses them using their own token (see refused_while_not_enforced). Debug users
# (Duo Workflow Service authentication disabled) are exempt from both.
ENFORCE_FLOW_ENABLEMENT_ENV = "DUO_WORKFLOW_AUTH__ENFORCE_FLOW_ENABLEMENT"
# Comma-separated gated flows enabled for every caller reporting at least _OPEN_GATED_FLOWS_MIN_VERSION while
# enforcement is on. Older or version-less callers fall back to the allowlist. Empty by default.
# Restricted models keep their own checks; this setting does not change them.
OPEN_GATED_FLOWS_ENV = "DUO_WORKFLOW_AUTH__OPEN_GATED_FLOWS"
# Minimum GitLab version for OPEN_GATED_FLOWS_ENV and LISTED_OPEN_FLOWS. The version comes from an unsigned header, so
# this stops honest old instances, not spoofed ones.
_OPEN_GATED_FLOWS_MIN_VERSION = Version("19.6.0")
# Flows refused to callers other than GitLab.com unless enforcement is on and the caller's signed instance UID is
# listed for the flow in ENABLED_FLOW_INSTANCE_UIDS_ENV, which GitLab sets per Dedicated or Self-Managed instance.
# Enforcement on is required for both that allowlist and OPEN_GATED_FLOWS_ENV.
# To gate another flow, add its id here and set the flow's `available_on` in GitLab to use
# `:dedicated_enabled_instances`, plus `:self_managed` to offer it on Self-Managed
# (e.g. `%i[gitlab_com self_managed dedicated_enabled_instances]`).
GATED_FLOWS: frozenset[str] = frozenset()
# Open flows that Rails still looks up in /v1/flows/enabled before starting them. Executing them needs the minimum
# GitLab version (_OPEN_GATED_FLOWS_MIN_VERSION) or, while enforcement is on, an allowlisted instance; GitLab.com,
# debug users and tokens this service minted for the flow are exempt (see listed_open_flow_allowed). List them for
# GitLab.com and callers at the minimum version; while enforcement is on, also list them for allowlisted instances.
LISTED_OPEN_FLOWS = frozenset({"bl_security"})
# Set only by this service, in tokens it mints for a caller that is_gitlab_com_caller accepted.
GITLAB_COM_VERIFIED_CLAIM = "gitlab_com_verified"
FLOW_NOT_ENABLED_MESSAGE = "Flow '{flow}' is not enabled for this instance"
FLOW_GITLAB_COM_ONLY_MESSAGE = "Flow '{flow}' is only available on GitLab.com"
# The gitlab_realm claim value of GitLab.com tokens.
SAAS_REALM = "saas"

log = structlog.stdlib.get_logger("flow_enablement")


def _canonical_uid(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


@lru_cache(maxsize=4)
def _parse_allowlist(raw: str) -> Mapping[str, frozenset[str]]:
    """Parse the gated and listed open flow allowlist, dropping malformed entries."""
    if not raw.strip():
        return MappingProxyType({})
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        log.error("Ignoring malformed flow allowlist")
        return MappingProxyType({})

    allowlist: dict[str, frozenset[str]] = {}
    for flow, uids in data.items():
        if flow not in GATED_FLOWS | LISTED_OPEN_FLOWS:
            log.warning("Flow allowlist entry is not a gated flow", flow=str(flow)[:64])
        if not isinstance(uids, list):
            log.error("Ignoring malformed flow allowlist entry", flow=str(flow)[:64])
            continue
        canonical = [_canonical_uid(uid) for uid in uids]
        if None in canonical:
            log.error(
                "Ignoring malformed instance UIDs in flow allowlist",
                flow=str(flow)[:64],
                dropped=canonical.count(None),
            )
        allowlist[flow] = frozenset(uid for uid in canonical if uid)
    return MappingProxyType(allowlist)


def is_gitlab_com_signed(claims: Any, gitlab_issuer: str) -> bool:
    """Whether a verified token is signed by GitLab.com's issuer and carries the SaaS realm claim.

    Issuers are compared with trailing slashes stripped on both sides. Only GitLab.com can sign a token with its own
    issuer and the SaaS realm claim; its CI id_tokens carry no realm claim.
    """
    return (
        bool(claims)
        and bool(claims.issuer)
        and bool(gitlab_issuer)
        and claims.issuer.rstrip("/") == gitlab_issuer.rstrip("/")
        and claims.gitlab_realm == SAAS_REALM
    )


def is_gitlab_com_caller(claims: Any, gitlab_issuer: str) -> bool:
    """Whether a verified token belongs to GitLab.com.

    Either it passes is_gitlab_com_signed, or this service minted it with GITLAB_COM_VERIFIED_CLAIM. The realm claim of
    a token this service mints is copied from an unsigned header, so it is not used for those.

    Unlike server._is_gitlab_com_instance_token, which also requires an allowlisted instance UUID, this does not read an
    instance UID env var, so an empty env cannot turn GitLab.com off.
    """
    if not claims or not claims.issuer:
        return False
    if claims.issuer == CloudConnectorConfig().service_name:
        return (claims.extra or {}).get(GITLAB_COM_VERIFIED_CLAIM) is True
    return is_gitlab_com_signed(claims, gitlab_issuer)


def flow_enablement_enforced() -> bool:
    # pylint: disable-next=direct-environment-variable-reference
    value = os.environ.get(ENFORCE_FLOW_ENABLEMENT_ENV, "")
    return value.strip().lower() in ("true", "1")


def _open_gated_flows() -> frozenset[str]:
    # pylint: disable-next=direct-environment-variable-reference
    raw = os.environ.get(OPEN_GATED_FLOWS_ENV, "")
    return frozenset(f.strip() for f in raw.split(",")) & GATED_FLOWS


def _padded_release(version: Version) -> tuple[int, ...]:
    """The first three release numbers padded with zeros, so "19.6" == "19.6.0"."""
    release = version.release[:3]
    return release + (0,) * (3 - len(release))


def _meets_open_gated_flows_min_version() -> bool:
    """Whether the reported GitLab version is at least _OPEN_GATED_FLOWS_MIN_VERSION.

    A missing or unparsable version is refused. Only .release is compared, so pre-release builds like 19.6.0-pre pass. A
    version that does not parse is retried once with the text before its first "-", so dev-style versions like
    19.6.0-pre-g1234abcd read as 19.6.0. This lives here, not in duo_workflow_service.tools.version_compatibility, which
    would make an import cycle.
    """
    raw = gitlab_version.get()
    if not raw:
        return False
    try:
        version = Version(str(raw))
    except InvalidVersion:
        try:
            version = Version(str(raw).split("-", 1)[0])
        except InvalidVersion:
            return False
    return _padded_release(version) >= _padded_release(_OPEN_GATED_FLOWS_MIN_VERSION)


def _is_flow_allowlisted(user: Any, flow_config_id: str) -> bool:
    instance_uid = _canonical_uid(trusted_instance_id(user.claims))
    # pylint: disable-next=direct-environment-variable-reference
    allowlist = _parse_allowlist(os.environ.get(ENABLED_FLOW_INSTANCE_UIDS_ENV, ""))
    return instance_uid is not None and instance_uid in allowlist.get(
        flow_config_id, frozenset()
    )


def listed_open_flow_allowed(
    user: Any, flow_config_id: str, *, gitlab_issuer: str
) -> bool:
    """Whether the caller may execute a flow in LISTED_OPEN_FLOWS.

    Debug users, GitLab.com callers and tokens this service minted for this flow (their flow_config_id claim equals
    flow_config_id) pass. Anyone else, including a minted token with no or another flow claim, needs GitLab
    _OPEN_GATED_FLOWS_MIN_VERSION or newer (a missing or unparsable version counts as older) or, while enforcement is
    on, an allowlisted instance UUID. The version comes from an unsigned header, so it stops honest old instances only.
    """
    if user.is_debug or is_gitlab_com_caller(user.claims, gitlab_issuer):
        return True
    if (
        user.claims
        and user.claims.issuer == CloudConnectorConfig().service_name
        and (user.claims.extra or {}).get("flow_config_id") == flow_config_id
    ):
        return True
    if _meets_open_gated_flows_min_version():
        return True
    return flow_enablement_enforced() and _is_flow_allowlisted(user, flow_config_id)


def is_flow_enabled(user: Any, flow_config_id: str, *, gitlab_issuer: str) -> bool:
    """Whether the caller may run the flow.

    LISTED_OPEN_FLOWS follow listed_open_flow_allowed. Other flows outside GATED_FLOWS are always enabled. Gated flows
    are enabled for GitLab.com, for debug users (authentication disabled) and, while flow enablement is enforced, for
    callers reporting GitLab _OPEN_GATED_FLOWS_MIN_VERSION or newer if listed in OPEN_GATED_FLOWS_ENV (a dev-style
    suffix like -pre-g1234abcd is ignored), otherwise for instances whose signed instance UUID is in the allowlist.
    Callers with an older, missing or unparsable version fall back to the allowlist.
    """
    if flow_config_id in LISTED_OPEN_FLOWS:
        return listed_open_flow_allowed(
            user, flow_config_id, gitlab_issuer=gitlab_issuer
        )
    if flow_config_id not in GATED_FLOWS or user.is_debug:
        return True
    if is_gitlab_com_caller(user.claims, gitlab_issuer):
        return True
    if not flow_enablement_enforced():
        return False
    if flow_config_id in _open_gated_flows() and _meets_open_gated_flows_min_version():
        return True
    return _is_flow_allowlisted(user, flow_config_id)


def refused_while_not_enforced(
    user: Any, flow_config_id: str, *, gitlab_issuer: str
) -> bool:
    """Whether a gated flow is refused to a caller using its own token while enforcement is off.

    Tokens this service minted are left to GenerateToken's check, so GitLab.com workflows whose tokens were minted
    before the switch existed keep running. LISTED_OPEN_FLOWS are refused when listed_open_flow_allowed is False.
    """
    if flow_config_id in LISTED_OPEN_FLOWS:
        return not listed_open_flow_allowed(
            user, flow_config_id, gitlab_issuer=gitlab_issuer
        )
    if flow_config_id not in GATED_FLOWS or user.is_debug or not user.claims:
        return False
    if user.claims.issuer == CloudConnectorConfig().service_name:
        return False
    return not is_gitlab_com_caller(user.claims, gitlab_issuer)


def enabled_gated_flows(user: Any, *, gitlab_issuer: str) -> list[str]:
    """List enabled gated flows and open flows that Rails checks before use."""
    enabled = {
        flow
        for flow in GATED_FLOWS
        if is_flow_enabled(user, flow, gitlab_issuer=gitlab_issuer)
    }
    if is_gitlab_com_caller(user.claims, gitlab_issuer) or (
        _meets_open_gated_flows_min_version()
    ):
        enabled.update(LISTED_OPEN_FLOWS)
    elif flow_enablement_enforced():
        enabled.update(
            flow for flow in LISTED_OPEN_FLOWS if _is_flow_allowlisted(user, flow)
        )
    return sorted(enabled)
