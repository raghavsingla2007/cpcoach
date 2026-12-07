"""The API process's single Codeforces client (CLAUDE.md: one limiter per process).

``CodeforcesGateway`` wraps ``cpcoach_cf_client.CodeforcesClient`` with the settings-driven
limiter (≥ 2.1 s between calls, bounded wait) and records the time of the last successful call,
which ``/health`` reports as ``cf_last_ok_at``. Only typed methods the API needs are exposed.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Self

from cpcoach_cf_client import (
    AsyncRateLimiter,
    CodeforcesClient,
    Contest,
    ProblemsetProblems,
    RatingChange,
    Submission,
    User,
)

from ..config import Settings


def utcnow() -> datetime:
    return datetime.now(UTC)


class CodeforcesGateway:
    def __init__(self, client: CodeforcesClient, *, clock: Callable[[], datetime] = utcnow) -> None:
        self.client = client
        self.last_ok_at: datetime | None = None
        self._clock = clock

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        limiter = AsyncRateLimiter(
            settings.cf_min_interval_seconds, max_wait=settings.cf_max_wait_seconds
        )
        client = CodeforcesClient(
            base_url=settings.cf_api_base_url,
            limiter=limiter,
            timeout=settings.cf_timeout_seconds,
        )
        return cls(client)

    async def aclose(self) -> None:
        await self.client.aclose()

    def retry_after_seconds(self) -> int:
        """Seconds until the limiter has a free slot (for a 503 ``Retry-After``), at least 1."""
        return max(1, math.ceil(self.client.limiter.expected_wait()))

    async def _track[T](self, call: Awaitable[T]) -> T:
        result = await call
        self.last_ok_at = self._clock()
        return result

    # ------------------------------------------------------------------ typed methods
    async def problemset_problems(self) -> ProblemsetProblems:
        return await self._track(self.client.problemset_problems())

    async def contest_list(self, *, gym: bool = False) -> list[Contest]:
        return await self._track(self.client.contest_list(gym=gym))

    async def user_info(self, handles: Sequence[str]) -> list[User]:
        return await self._track(self.client.user_info(handles))

    async def user_status(
        self, handle: str, *, from_: int | None = None, count: int | None = None
    ) -> list[Submission]:
        return await self._track(self.client.user_status(handle, from_=from_, count=count))

    async def user_rating(self, handle: str) -> list[RatingChange]:
        return await self._track(self.client.user_rating(handle))

    async def contest_rating_changes(self, contest_id: int) -> list[RatingChange]:
        return await self._track(self.client.contest_rating_changes(contest_id))
