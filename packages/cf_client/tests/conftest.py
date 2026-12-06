from __future__ import annotations

import asyncio

import pytest


class FakeClock:
    """Deterministic monotonic clock whose ``sleep`` advances time instantly."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        # Yield first so concurrent callers can all book their slots (as with a real sleep).
        # Time then advances by each requested amount; with concurrent sleepers this
        # over-advances the shared clock, so concurrency tests assert on ``sleeps`` only.
        self.sleeps.append(seconds)
        await asyncio.sleep(0)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
