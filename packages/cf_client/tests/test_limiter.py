from __future__ import annotations

import asyncio
import itertools

import pytest

from cpcoach_cf_client import AsyncRateLimiter, RateLimiterTimeout

from .conftest import FakeClock


async def test_first_call_does_not_wait(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    await limiter.acquire()
    assert clock.sleeps == []


async def test_consecutive_calls_are_spaced_by_min_interval(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    starts = []
    for _ in range(4):
        await limiter.acquire()
        starts.append(clock.now)
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert gaps == pytest.approx([2.1, 2.1, 2.1])


async def test_no_wait_when_enough_time_has_passed(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    await limiter.acquire()
    clock.now += 5.0
    await limiter.acquire()
    assert clock.sleeps == []


async def test_concurrent_callers_get_distinct_ordered_slots(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(2.0, clock=clock, sleep=clock.sleep)
    # Reservations are made under the lock before sleeping, so waits are 0, 2, 4, 6.
    await asyncio.gather(*(limiter.acquire() for _ in range(4)))
    assert sorted(clock.sleeps) == pytest.approx([2.0, 4.0, 6.0])


async def test_max_wait_raises_without_consuming_a_slot(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(10.0, max_wait=5.0, clock=clock, sleep=clock.sleep)
    await limiter.acquire()
    clock.now += 1.0  # next slot is 9 s away, more than max_wait
    with pytest.raises(RateLimiterTimeout) as info:
        await limiter.acquire()
    assert info.value.wait_seconds == pytest.approx(9.0)
    # The rejected caller did not book a slot: the expected wait is unchanged.
    assert limiter.expected_wait() == pytest.approx(9.0)
    clock.now += 4.0  # now 5 s away == max_wait -> allowed
    await limiter.acquire()
    assert clock.sleeps == [pytest.approx(5.0)]


async def test_expected_wait_is_zero_before_first_call(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    assert limiter.expected_wait() == 0.0


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        AsyncRateLimiter(0)
    with pytest.raises(ValueError):
        AsyncRateLimiter(1.0, max_wait=-1)
