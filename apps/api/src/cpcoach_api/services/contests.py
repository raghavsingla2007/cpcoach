"""Upcoming contests and the rank -> rating-change what-if table (PLAN.md §5.8, §6, task 30).

**Reference pool.** For a contest of division D, the most recent *finished* contest of D that
ended at least ``SETTLE`` (48 h) ago, so its rating changes are published. Its
``contest.ratingChanges`` old ratings are fetched once (one Codeforces call) and cached in
``contest_pools`` permanently; an unrated contest is cached as an empty pool and skipped. At most
``MAX_FETCHES`` uncached candidates are tried per request.

**Calculation** (``core.rating.what_if``, validated in ``ml/reports/rating_formula.md``): the
user is inserted at their effective rating (new accounts: displayed + hidden offset; unrated:
1400 as a first-time participant) and the pool is assumed to finish in rating order. Following
the two-pool rule, an established user is rated against the pool without its first-time
participants (displayed old rating 0); a first-time user against everyone, first-timers at 1400.
New accounts' displayed change includes their per-contest bonus. Everything is an **estimate**:
the real Δ depends on who registers and how they place.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import structlog
from starlette.concurrency import run_in_threadpool

from cpcoach_cf_client import (
    CodeforcesAPIError,
    CodeforcesError,
    CodeforcesNotFoundError,
    CodeforcesSchemaError,
    CodeforcesUnavailableError,
    RateLimiterTimeout,
)
from cpcoach_core.rating import NEW_ACCOUNT_BONUS, what_if
from cpcoach_core.rating_history import NEW_ACCOUNT_OFFSET, RatingHistory

from ..db.models import Contest
from ..db.session import SessionFactory
from ..errors import APIError
from ..repositories import contests as repo
from ..repositories.handles import get_handle
from ..repositories.history import load_rating_change_records
from ..schemas.contests import ContestOut, UpcomingContests, WhatIf, WhatIfRow
from .codeforces import CodeforcesGateway, utcnow
from .sync import CF_UNAVAILABLE_RETRY_AFTER_S

logger = structlog.stdlib.get_logger(__name__)

WHAT_IF_RANKS = (1, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000)
SETTLE = timedelta(hours=48)
MAX_CANDIDATES = 8
MAX_FETCHES = 2
UPCOMING_LIMIT = 50
FIRST_TIMER_RATING = NEW_ACCOUNT_OFFSET[0]  # 1400


def contest_out(c: Contest) -> ContestOut:
    return ContestOut(
        id=c.id,
        name=c.name,
        division=c.division,
        start_time=c.start_time,
        duration_s=c.duration_s,
        url=f"https://codeforces.com/contest/{c.id}",
    )


def user_position(history: RatingHistory, at: int) -> tuple[int, int, int, bool]:
    """(displayed rating, effective rating, bonus, first-timer) of a user before a contest."""
    n = history.count_at(at)
    if n == 0:
        return 0, FIRST_TIMER_RATING, NEW_ACCOUNT_BONUS[0], True
    effective = int(history.effective[n - 1])
    offset = NEW_ACCOUNT_OFFSET[min(n, len(NEW_ACCOUNT_OFFSET) - 1)] if history.new_account else 0
    bonus = NEW_ACCOUNT_BONUS[n] if history.new_account and n < len(NEW_ACCOUNT_BONUS) else 0
    return effective - offset, effective, bonus, False


def pool_for(old_ratings: list[int], first_timer: bool) -> list[int]:
    """The two-pool rule: established users vs. the pool without first-timers (displayed 0);
    first-timers vs. everyone, first-timers at their effective 1400."""
    if first_timer:
        return [FIRST_TIMER_RATING if r == 0 else r for r in old_ratings]
    return [r for r in old_ratings if r != 0]


class ContestService:
    def __init__(
        self,
        sessions: SessionFactory,
        cf: CodeforcesGateway,
        *,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._sessions = sessions
        self._cf = cf
        self._clock = clock

    async def upcoming(self) -> UpcomingContests:
        async with self._sessions() as session:
            rows = await repo.upcoming(session, self._clock(), UPCOMING_LIMIT)
        return UpcomingContests(contests=[contest_out(c) for c in rows])

    async def what_if(self, handle: str, contest_id: int) -> WhatIf:
        now = self._clock()
        async with self._sessions() as session:
            row = await get_handle(session, handle)
            if row is None or row.last_synced_at is None:
                raise APIError(404, "not_synced", f"Handle {handle!r} has not been synced yet.")
            contest = await repo.get_contest(session, contest_id)
            if contest is None:
                raise APIError(404, "contest_not_found", f"Unknown contest {contest_id}.")
            if contest.division is None:
                raise APIError(
                    422,
                    "division_unknown",
                    f"{contest.name!r} is not a Div. 1/2/3/4 round; no reference pool exists.",
                )
            history = RatingHistory.build(await load_rating_change_records(session, row.id))
        reference, old_ratings = await self._reference_pool(contest, now)
        displayed, effective, bonus, first_timer = user_position(history, int(now.timestamp()))
        pool = pool_for(old_ratings, first_timer)
        result = await run_in_threadpool(what_if, pool, effective, WHAT_IF_RANKS, bonus=bonus)
        assumptions = [
            f"Participant pool of {reference.name} (most recent rated {contest.division} round), "
            "assumed to finish in rating order; the actual Δ depends on who registers.",
            "Pool members' displayed ratings are used; new accounts' hidden offsets are not "
            "known from one contest, so the pool is slightly weaker than the real one.",
        ]
        if first_timer:
            assumptions.append("Unrated: rated as a first contest (1400, +500 bonus).")
        elif bonus:
            assumptions.append(f"New account: the displayed change includes a +{bonus} bonus.")
        return WhatIf(
            handle=row.handle,
            contest=contest_out(contest),
            rating=displayed,
            effective_rating=effective,
            bonus=bonus,
            reference_contest_id=reference.id,
            reference_contest_name=reference.name,
            reference_division=contest.division,
            pool_size=result.pool_size,
            rows=[
                WhatIfRow(
                    rank=asked,
                    delta=int(d),
                    new_rating=displayed + int(d),
                    beyond_pool=asked > result.pool_size + 1,
                )
                for asked, d in zip(WHAT_IF_RANKS, result.deltas.tolist(), strict=True)
            ],
            break_even_rank=result.break_even_rank,
            assumptions=assumptions,
        )

    async def _reference_pool(self, contest: Contest, now: datetime) -> tuple[Contest, list[int]]:
        assert contest.division is not None
        async with self._sessions() as session:
            candidates = [
                c
                for c in await repo.reference_candidates(
                    session, contest.division, now - SETTLE, MAX_CANDIDATES + 1
                )
                if c.id != contest.id
                and c.start_time is not None
                and c.start_time + timedelta(seconds=c.duration_s) <= now - SETTLE
            ][:MAX_CANDIDATES]
            cached = await repo.get_pools(session, [c.id for c in candidates])
        fetches = 0
        for c in candidates:
            pool = cached.get(c.id)
            if pool is None:
                if fetches >= MAX_FETCHES:
                    break
                fetches += 1
                pool = await self._fetch_pool(c)
            if pool:
                return c, pool
        raise APIError(
            404,
            "no_reference_contest",
            f"No finished rated {contest.division} round with published rating changes found.",
        )

    async def _fetch_pool(self, c: Contest) -> list[int]:
        try:
            changes = await self._cf.contest_rating_changes(c.id)
            ratings = [r.old_rating for r in changes]
        except (CodeforcesNotFoundError, CodeforcesAPIError):
            ratings = []  # unrated or rating changes unavailable: cache as empty
        except RateLimiterTimeout as exc:
            raise APIError(
                503,
                "cf_busy",
                "Too many Codeforces requests are queued; try again shortly.",
                headers={"Retry-After": str(self._cf.retry_after_seconds())},
            ) from exc
        except (CodeforcesUnavailableError, CodeforcesSchemaError, CodeforcesError) as exc:
            logger.warning("codeforces unavailable for contest pool", error=str(exc)[:300])
            raise APIError(
                503,
                "cf_unavailable",
                "Codeforces is not responding right now; try again in a minute.",
                headers={"Retry-After": str(CF_UNAVAILABLE_RETRY_AFTER_S)},
            ) from exc
        async with self._sessions.begin() as session:
            await repo.store_pool(session, c.id, c.division, ratings)
        logger.info("contest pool cached", contest_id=c.id, pool_size=len(ratings))
        return ratings
