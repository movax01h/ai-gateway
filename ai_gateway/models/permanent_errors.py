"""Model errors that look transient by class, but that a retry cannot fix.

LiteLLM reports some permanent failures with the exception classes it uses for transient
ones, and drops the structured error on the way: ``code`` and ``body`` are both ``None``.
The message is all that tells them apart, so each marker below is matched only on the class
that LiteLLM raises it with.
"""

import litellm

__all__ = ["is_permanent_model_error"]

# The OpenAI SDK raises this while building its client, before any request is sent. LiteLLM
# finds no status code on it and falls back to a 500.
_MISSING_CREDENTIALS_MARKER = "Missing credentials."

# Fireworks' error code for a deployment that is scaled to zero. It arrives as a 503, but
# starting the deployment takes minutes, longer than any retry budget here.
_DEPLOYMENT_SCALING_UP_MARKER = "DEPLOYMENT_SCALING_UP"


def is_permanent_model_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a permanent failure that must not be retried.

    Every retry loop around a model call has to check this. The loops are nested, so one that skips the check multiplies
    the upstream requests of the others.
    """
    if isinstance(exc, litellm.InternalServerError):
        return _MISSING_CREDENTIALS_MARKER in str(exc)
    if isinstance(exc, litellm.ServiceUnavailableError):
        return _DEPLOYMENT_SCALING_UP_MARKER in str(exc)
    return False
