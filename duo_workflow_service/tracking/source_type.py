"""Checks a workflow's source_type before it goes into telemetry."""

import re
from typing import Optional

__all__ = ["trackable_source_type"]

# Self-managed instances and customer-run components send source_type, so only values shaped like
# Rails enum names are tracked.
_SOURCE_TYPE_PATTERN = re.compile(r"[a-z0-9_]{1,64}")


def trackable_source_type(source_type: Optional[str]) -> Optional[str]:
    """Return source_type when it is shaped like a Rails enum name, otherwise None."""
    if source_type is None or not _SOURCE_TYPE_PATTERN.fullmatch(source_type):
        return None
    return source_type
