"""Analytics for a synced handle (PLAN.md §6): overview, tag x rating band, rating history,
upsolve. Read-only; all aggregation is SQL in ``repositories/analytics.py``.

Each request uses one session (queries run sequentially on one pooled connection) and never
calls Codeforces. A handle that was never synced is ``404 not_synced``, like ``GET /handles/{h}``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import cast

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import CFHandle
from ..db.session import SessionFactory
from ..errors import APIError
from ..repositories import analytics as repo
from ..repositories.handles import get_handle
from ..schemas.analytics import (
    ActivityDay,
    AttemptContextName,
    AttemptStats,
    ContextStats,
    Overview,
    ProblemStats,
    RatingHistory,
    RatingPointOut,
    Streak,
    SubmissionStats,
    TagCell,
    TagMatrix,
    TagRow,
    Upsolve,
    UpsolveProblemOut,
    UpsolveStatsOut,
    rate,
)
from .codeforces import utcnow

logger = structlog.stdlib.get_logger(__name__)

ACTIVITY_DAYS = 365
RECENT_SOLVES_DAYS = 30
UPSOLVE_REACH = 300  # "within reach": up to this many points above the handle's rating
UNRATED_BASE = 1200  # rating assumed for a handle with no rated contest
MIN_BASE = 800  # lowest Codeforces problem rating
GYM_MIN_CONTEST_ID = 100_000  # gym contests have ids >= 100000


@dataclass(frozen=True)
class ExpectedRates:
    """Mean in-sample P(solve) of a handle's attempts on rated problems, by tag x rating band
    (``cells``; tag ``None`` = every attempt once, the column totals) and by tag (``rows``).
    Unrated problems have no prediction, so they appear in neither. Computed by the
    recommender service (it holds the skill model and the catalog)."""

    cells: dict[tuple[str | None, int], float]
    rows: dict[str, float]


#: ``(handle_id, band_width) -> ExpectedRates``
ExpectedProvider = Callable[[int, int], Awaitable[ExpectedRates]]


# ----------------------------------------------------------------------------- pure helpers
def streaks(days: Sequence[date], today: date) -> tuple[int, int]:
    """``(current, longest)`` runs of consecutive days in ``days`` (sorted ascending, unique).

    The current run counts only if it reaches ``today`` or yesterday.
    """
    longest = run = 0
    prev: date | None = None
    for d in days:
        run = run + 1 if prev is not None and d - prev == timedelta(days=1) else 1
        longest = max(longest, run)
        prev = d
    current = run if prev is not None and (today - prev).days <= 1 else 0
    return current, longest


def order_bands[T](items: Iterable[tuple[int | None, T]]) -> list[tuple[int | None, T]]:
    """Rated bands ascending, the unrated band (None) last."""
    return sorted(items, key=lambda kv: (kv[0] is None, kv[0] or 0))


def problem_url(contest_id: int, index: str) -> str:
    kind = "gym" if contest_id >= GYM_MIN_CONTEST_ID else "contest"
    return f"https://codeforces.com/{kind}/{contest_id}/problem/{index}"


def reach_ceiling(rating: int | None) -> int:
    base = UNRATED_BASE if rating is None else rating
    return max(base, MIN_BASE) + UPSOLVE_REACH


# ----------------------------------------------------------------------------- service
class AnalyticsService:
    def __init__(
        self,
        sessions: SessionFactory,
        *,
        clock: Callable[[], datetime] = utcnow,
        expected: ExpectedProvider | None = None,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._expected = expected

    async def _handle(self, session: AsyncSession, handle: str) -> CFHandle:
        row = await get_handle(session, handle)
        if row is None or row.last_synced_at is None:
            raise APIError(404, "not_synced", f"Handle {handle!r} has not been synced yet.")
        return row

    async def overview(self, handle: str) -> Overview:
        now = self._clock()
        today = now.date()
        # Window [today - 364, today] in UTC days, starting at midnight.
        window_start = datetime.combine(
            today - timedelta(days=ACTIVITY_DAYS - 1), datetime.min.time(), tzinfo=now.tzinfo
        )
        async with self._sessions() as session:
            h = await self._handle(session, handle)
            totals = await repo.attempt_totals(session, h.id)
            contexts = await repo.context_counts(session, h.id)
            solved = await repo.solved_stats(
                session, h.id, since=now - timedelta(days=RECENT_SOLVES_DAYS)
            )
            subs = await repo.submission_totals(session, h.id)
            activity = await repo.daily_activity(session, h.id, since=window_start)
            ac_days = await repo.accepted_days(session, h.id)

        current, longest = streaks(ac_days, today)
        return Overview(
            handle=h.handle,
            as_of=now,
            submissions=SubmissionStats(
                total=subs.total,
                accepted=subs.accepted,
                first_at=subs.first_at,
                last_at=subs.last_at,
            ),
            problems=ProblemStats(
                attempted=totals.problems,
                solved=totals.solved_problems,
                solve_rate=rate(totals.solved_problems, totals.problems),
                solved_last_30d=solved.solved_since,
                hardest_solved_rating=solved.hardest_rating,
                avg_solved_rating=None
                if solved.avg_rating is None
                else round(solved.avg_rating, 1),
            ),
            attempts=AttemptStats(
                total=totals.attempts,
                solved=totals.solved_attempts,
                solve_rate=rate(totals.solved_attempts, totals.attempts),
            ),
            by_context=[
                ContextStats(
                    context=cast(AttemptContextName, c.context),  # CHECK-constrained column
                    attempts=c.attempts,
                    solved=c.solved,
                    solve_rate=rate(c.solved, c.attempts),
                )
                for c in contexts
            ],
            streak=Streak(
                current=current, longest=longest, last_active_on=ac_days[-1] if ac_days else None
            ),
            activity_days=ACTIVITY_DAYS,
            activity=[
                ActivityDay(date=a.day, submissions=a.submissions, accepted=a.accepted)
                for a in activity
            ],
        )

    async def tags(self, handle: str, band: int) -> TagMatrix:
        async with self._sessions() as session:
            h = await self._handle(session, handle)
            cells = await repo.tag_band_cells(session, h.id, band)
            totals = await repo.band_totals(session, h.id, band)
        expected = await self._expected_rates(h, band)

        by_tag: dict[str, list[repo.Cell]] = {}
        for c in cells:
            assert c.tag is not None
            by_tag.setdefault(c.tag, []).append(c)

        rows: list[TagRow] = []
        for tag, tag_cells in by_tag.items():
            attempts = sum(c.attempts for c in tag_cells)
            solved = sum(c.solved for c in tag_cells)
            rows.append(
                TagRow(
                    tag=tag,
                    attempts=attempts,
                    solved=solved,
                    solve_rate=rate(solved, attempts),
                    expected_rate=_round(expected.rows.get(tag)),
                    cells=[
                        _cell(c, expected)
                        for _, c in order_bands((c.band_start, c) for c in tag_cells)
                    ],
                )
            )
        rows.sort(key=lambda r: (-r.attempts, r.tag))
        return TagMatrix(
            handle=h.handle,
            band=band,
            bands=[_cell(c, expected) for _, c in order_bands((c.band_start, c) for c in totals)],
            tags=rows,
        )

    async def _expected_rates(self, h: CFHandle, band: int) -> ExpectedRates:
        """The skill model's expected rates, or none: the heatmap's raw mode still works if
        they cannot be computed (no model service, or a failure, which is logged)."""
        if self._expected is None:
            return ExpectedRates({}, {})
        try:
            return await self._expected(h.id, band)
        except Exception:
            logger.exception("expected rates failed", handle=h.handle, band=band)
            return ExpectedRates({}, {})

    async def rating_history(self, handle: str) -> RatingHistory:
        async with self._sessions() as session:
            h = await self._handle(session, handle)
            points = await repo.rating_history(session, h.id)
        ratings = [p.new_rating for p in points]
        return RatingHistory(
            handle=h.handle,
            current=ratings[-1] if ratings else None,
            max=max(ratings, default=None),
            min=min(ratings, default=None),
            contests=len(points),
            points=[
                RatingPointOut(
                    contest_id=p.contest_id,
                    contest_name=p.contest_name,
                    rank=p.rank,
                    old_rating=p.old_rating,
                    new_rating=p.new_rating,
                    delta=p.new_rating - p.old_rating,
                    rated_at=p.rated_at,
                )
                for p in points
            ],
        )

    async def upsolve(self, handle: str, limit: int) -> Upsolve:
        async with self._sessions() as session:
            h = await self._handle(session, handle)
            ceiling = reach_ceiling(h.rating)
            stats = await repo.upsolve_stats(session, h.id)
            problems, total = await repo.upsolve_candidates(
                session, h.id, max_rating=ceiling, limit=limit
            )
            tags = await repo.tags_for(session, [p.problem_id for p in problems])
        return Upsolve(
            handle=h.handle,
            max_problem_rating=ceiling,
            stats=UpsolveStatsOut(
                missed=stats.missed,
                upsolved=stats.upsolved,
                upsolve_rate=rate(stats.upsolved, stats.missed),
            ),
            total=total,
            problems=[
                UpsolveProblemOut(
                    contest_id=p.contest_id,
                    index=p.index,
                    name=p.name,
                    rating=p.rating,
                    tags=tags.get(p.problem_id, []),
                    contest_name=p.contest_name,
                    participated_at=p.participated_at,
                    tried=p.tried,
                    url=problem_url(p.contest_id, p.index),
                )
                for p in problems
            ],
        )


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _cell(c: repo.Cell, expected: ExpectedRates) -> TagCell:
    exp = None if c.band_start is None else expected.cells.get((c.tag, c.band_start))
    return TagCell(
        band_start=c.band_start,
        attempts=c.attempts,
        solved=c.solved,
        solve_rate=rate(c.solved, c.attempts),
        expected_rate=_round(exp),
    )
