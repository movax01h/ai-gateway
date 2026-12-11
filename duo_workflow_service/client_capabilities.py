from packaging.version import InvalidVersion, Version

from lib.context import client_capabilities, gitlab_version

# Minimum GitLab version that forwards client capability declarations via
# workhorse.  This threshold can be removed once 18.7 is no longer supported.
MIN_CAPABILITIES_VERSION = Version("18.7.0")

# Sent by the CLI on every request of a turn the user runs in auto mode.
# Deprecated: read `StartWorkflowRequest.agent_mode` instead. Kept as the fallback for
# clients released before that field, and for a GitLab whose Workhorse drops it.
AUTO_MODE_CAPABILITY = "auto_mode"

# Declared by a client that decides which folders its file tools may reach (the Duo CLI
# language server, when GitLab advertises the `file_access_policy` server capability).
# DWS then skips its own path-string checks for file tools; see `validate_file_tool_path`.
FILE_ACCESS_POLICY_CAPABILITY = "file_access_policy"


def is_client_capable(capabilities: str | frozenset[str]) -> bool:
    """Check if the client supports all of the given capabilities.

    Args:
        capabilities: A single capability string or a frozenset of capability strings
            that must all be present.

    Returns:
        True if the client declares all required capabilities, False otherwise.
    """
    # Starting gitlab version 18.7, workhorse intercepts clientCapabilities payload for backwards compatibility
    # This version check can be removed when we no longer support version 18.7
    try:
        gl_version = Version(str(gitlab_version.get() or ""))
    except (InvalidVersion, TypeError):
        return False

    if gl_version < MIN_CAPABILITIES_VERSION:
        return False

    declared = client_capabilities.get()
    if isinstance(capabilities, str):
        return capabilities in declared
    return all(cap in declared for cap in capabilities)


def client_owns_path_policy() -> bool:
    """Whether the client enforces file-path policy itself, so DWS must not second-guess its paths."""
    return is_client_capable(FILE_ACCESS_POLICY_CAPABILITY)
