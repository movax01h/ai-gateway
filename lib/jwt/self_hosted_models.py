"""Fingerprints of the self-hosted models that a GitLab instance configured, as its tokens carry them.

GitLab Rails signs the ``gitlab_self_hosted_model_fingerprints`` claim into the tokens that it issues. The claim
lists one fingerprint for each self-hosted model that the instance administrator configured. A fingerprint covers
the model family, the endpoint, the identifier and the IAM role of the model. Rails calculates the same value from
``Ai::SelfHostedModel``, so both sides follow this specification:

1. Join ``v1``, the model family, the endpoint, the identifier and the IAM role with a newline. A missing value is an
    empty string.
2. Calculate the SHA-256 digest of the UTF-8 bytes. Keep the first 16 bytes, encoded as base64url without padding.

Use the endpoint text exactly as GitLab stores and sends it, with no change. Do not use the endpoint after a URL
parser has read it. A parser can change the text (for example ``/api/../v1`` to ``/v1``), and URL parsers in
different languages change it in different ways. Then the two sides get different fingerprints.

The model family is ``Ai::SelfHostedModel#model`` (for example ``llama3``), which the request sends as ``name``. The
model family selects the model definition on the gateway, also when the identifier is empty.

The tests have fixed fingerprints. The GitLab Rails tests use the same values.

A newline separates the values, so two models join to the same text only if one of the values contains a newline.
"""

import base64
import hashlib
from collections.abc import Mapping
from typing import Any, Optional

__all__ = [
    "SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM",
    "self_hosted_model_fingerprint",
    "self_hosted_model_fingerprints_from_claims_extra",
]

SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM = "gitlab_self_hosted_model_fingerprints"

_FINGERPRINT_VERSION = "v1"
_FINGERPRINT_BYTES = 16


def self_hosted_model_fingerprint(
    name: Optional[str],
    endpoint: Optional[str],
    identifier: Optional[str],
    iam_role: Optional[str],
) -> str:
    """Return the fingerprint of a self-hosted model, as the module docstring specifies it."""
    text = "\n".join(
        (
            _FINGERPRINT_VERSION,
            name or "",
            endpoint or "",
            identifier or "",
            iam_role or "",
        )
    )
    digest = hashlib.sha256(text.encode()).digest()[:_FINGERPRINT_BYTES]
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def self_hosted_model_fingerprints_from_claims_extra(
    extra: Mapping[str, Any] | None,
) -> Optional[frozenset[str]]:
    """Return the fingerprints of the signed claim, or None when the claim is absent.

    A token from a GitLab instance that does not sign the claim yet has no claim. A present value that is not a list of
    strings reads as an empty set, so a malformed claim matches no model.
    """
    if not extra or SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM not in extra:
        return None

    value = extra[SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return frozenset()
    return frozenset(value)
