"""Check that a mocked blocking call runs in a worker thread."""

import asyncio
from typing import Callable
from unittest.mock import DEFAULT


def record_running_loop(
    loops: list[asyncio.AbstractEventLoop | None],
) -> Callable:
    """Return a mock side effect that records the event loop of the calling thread.

    The side effect appends None when no event loop runs in the calling thread. That is the case for a worker thread.
    The mock keeps its return value.
    """

    def side_effect(*_args, **_kwargs):
        try:
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            loops.append(None)

        return DEFAULT

    return side_effect
