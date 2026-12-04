"""Prometheus metrics of the model catalog.

``model_catalog_version_info == 1`` names the catalog versions an instance has loaded, per storage. With storage
``env`` the version is the release tag that ``encode`` stored in the value, so a dashboard shows which release each
service runs, and an alert can catch a version that is not a release tag. During a feature flag rollout, the files
shipped in the image are reported as storage ``file`` next to it.
"""

import threading

from prometheus_client import Gauge

__all__ = ["CATALOG_VERSION", "record_catalog_version"]

CATALOG_VERSION = Gauge(
    "model_catalog_version_info",
    "1 for the version of the model catalog in use, per storage; 0 for a version used before",
    ["storage", "version"],
)

_lock = threading.Lock()
_current: dict[str, str] = {}


def record_catalog_version(storage: str, version: str) -> None:
    """Report ``version`` as the catalog in use for ``storage``, and the one used before as 0."""
    with _lock:
        previous = _current.get(storage)
        if previous == version:
            return
        if previous is not None:
            CATALOG_VERSION.labels(storage, previous).set(0)
        CATALOG_VERSION.labels(storage, version).set(1)
        _current[storage] = version
