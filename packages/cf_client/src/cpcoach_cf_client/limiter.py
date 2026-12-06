"""Process-wide async rate limiter for Codeforces calls.

Codeforces allows roughly one API call every 2 seconds. Every Codeforces request in a process
must go through **one** shared ``AsyncRateLimiter`` (the API runs a single uvicorn worker, so a
per-process limiter is global for it; the crawler and nightly job each own one).

The limiter hands out *reservations*: each ``acquire()`` books the next free slot, at least
``min_interval`` seconds after the previous one, and then sleeps until that slot. Slots are
granted in call order. A caller that would have to wait longer than ``max_wait`` gets
``RateLimiterTimeout`` immediately and does not consume a slot.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from .errors import RateLimiterTimeout

DEFAULT_MIN_INTERVAL_SECONDS = 2.1

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


class AsyncRateLimiter:
    def __init__(
        self,
        min_interval: float = DEFAULT_MIN_INTERVAL_SECONDS,
        *,
        max_wait: float | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if min_interval <= 0:
            raise ValueError("min_interval must be positive")
        if max_wait is not None and max_wait < 0:
            raise ValueError("max_wait must be non-negative")
        self.min_interval = min_interval
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._next_slot: float | None = None
        self._lock = asyncio.Lock()

    def expected_wait(self) -> float:
        """Seconds a caller arriving now would wait (useful for ``Retry-After``)."""
        if self._next_slot is None:
            return 0.0
        return max(0.0, self._next_slot - self._clock())

    async def acquire(self) -> None:
        """Wait until this caller may send one request."""
        async with self._lock:
            now = self._clock()
            slot = now if self._next_slot is None else max(now, self._next_slot)
            wait = slot - now
            if self.max_wait is not None and wait > self.max_wait:
                raise RateLimiterTimeout(wait, self.max_wait)
            self._next_slot = slot + self.min_interval
        if wait > 0:
            await self._sleep(wait)
