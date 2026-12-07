"""SQL for the analytics endpoints: aggregations over one handle's attempts and submissions.

Every query is scoped by ``handle_id`` and served by the ``attempts`` primary key (handle first)
and the ``submissions (handle_id, created_at)`` / ``(handle_id, problem_id)`` indexes, so the
cost grows with the handle's own history, never with the catalog. Aggregation happens in
Postgres; only small result sets (one row per tag x band cell, per active day...) come back.

Days are UTC calendar days.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy import Date, and_, cast, distinct, func, literal, or_, select, union_all
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute
from sqlalchemy.sql.elements import ColumnElement

from ..db.models import Attempt, Contest, Problem, ProblemTag, RatingChange, Submission

# Contexts in which the user took part in the contest itself (vs practice / upsolve).
LIVE_CONTEXTS = ("contest", "virtual")
OK = "OK"


def _utc_day(ts: ColumnElement[datetime] | InstrumentedAttribute[datetime]) -> ColumnElement[date]:
    return cast(func.timezone("UTC", ts), Date)


def _solved() -> ColumnElement[bool]:
    return Attempt.solved_at.is_not(None)


# ----------------------------------------------------------------------------- overview
@dataclass(frozen=True)
class AttemptTotals:
    attempts: int
    solved_attempts: int
    problems: int
    solved_problems: int


@dataclass(frozen=True)
class ContextCount:
    context: str
    attempts: int
    solved: int


@dataclass(frozen=True)
class SolvedStats:
    solved_since: int  # problems first solved at or after ``since``
    hardest_rating: int | None
    avg_rating: float | None


@dataclass(frozen=True)
class SubmissionTotals:
    total: int
    accepted: int
    first_at: datetime | None
    last_at: datetime | None


@dataclass(frozen=True)
class DayActivity:
    day: date
    submissions: int
    accepted: int


async def attempt_totals(session: AsyncSession, handle_id: int) -> AttemptTotals:
    row = (
        await session.execute(
            select(
                func.count(),
                func.count(Attempt.solved_at),
                func.count(distinct(Attempt.problem_id)),
                func.count(distinct(Attempt.problem_id)).filter(_solved()),
            ).where(Attempt.handle_id == handle_id)
        )
    ).one()
    return AttemptTotals(*row)


async def context_counts(session: AsyncSession, handle_id: int) -> list[ContextCount]:
    result = await session.execute(
        select(Attempt.context, func.count(), func.count(Attempt.solved_at))
        .where(Attempt.handle_id == handle_id)
        .group_by(Attempt.context)
        .order_by(Attempt.context)
    )
    return [ContextCount(*row) for row in result]


async def solved_stats(session: AsyncSession, handle_id: int, since: datetime) -> SolvedStats:
    first_solve = (
        select(
            Attempt.problem_id.label("problem_id"),
            func.min(Attempt.solved_at).label("first_solved_at"),
        )
        .where(Attempt.handle_id == handle_id, _solved())
        .group_by(Attempt.problem_id)
        .subquery()
    )
    row = (
        await session.execute(
            select(
                func.count().filter(first_solve.c.first_solved_at >= since),
                func.max(Problem.rating),
                func.avg(Problem.rating),
            ).select_from(first_solve.join(Problem, Problem.id == first_solve.c.problem_id))
        )
    ).one()
    return SolvedStats(
        solved_since=row[0],
        hardest_rating=row[1],
        avg_rating=None if row[2] is None else float(row[2]),
    )


async def submission_totals(session: AsyncSession, handle_id: int) -> SubmissionTotals:
    row = (
        await session.execute(
            select(
                func.count(),
                func.count().filter(Submission.verdict == OK),
                func.min(Submission.created_at),
                func.max(Submission.created_at),
            ).where(Submission.handle_id == handle_id)
        )
    ).one()
    return SubmissionTotals(*row)


async def daily_activity(
    session: AsyncSession, handle_id: int, since: datetime
) -> list[DayActivity]:
    """Active days only (at least one submission) since ``since``, oldest first."""
    day = _utc_day(Submission.created_at).label("day")
    result = await session.execute(
        select(day, func.count(), func.count().filter(Submission.verdict == OK))
        .where(Submission.handle_id == handle_id, Submission.created_at >= since)
        .group_by(day)
        .order_by(day)
    )
    return [DayActivity(*row) for row in result]


async def accepted_days(session: AsyncSession, handle_id: int) -> list[date]:
    """Every UTC day with at least one accepted submission, oldest first (for streaks)."""
    day = _utc_day(Submission.created_at).label("day")
    result = await session.scalars(
        select(day)
        .where(Submission.handle_id == handle_id, Submission.verdict == OK)
        .group_by(day)
        .order_by(day)
    )
    return list(result)


# ----------------------------------------------------------------------------- tags x bands
@dataclass(frozen=True)
class Cell:
    """Attempts on problems whose rating falls in ``[band_start, band_start + band)``;
    ``band_start`` is None for unrated problems. ``tag`` is None for band totals."""

    tag: str | None
    band_start: int | None
    attempts: int
    solved: int


def _band(width: int) -> ColumnElement[int | None]:
    # Integer division in Postgres (ratings are positive, so this is a floor).
    return ((Problem.rating // width) * width).label("band_start")


async def tag_band_cells(session: AsyncSession, handle_id: int, width: int) -> list[Cell]:
    """One row per (tag, band) with attempts. A problem with k tags counts once in each tag.

    Codeforces' meta tags (``*special``...) are not algorithm tags and are left out.
    """
    band = _band(width)
    result = await session.execute(
        select(ProblemTag.tag, band, func.count(), func.count(Attempt.solved_at))
        .select_from(Attempt)
        .join(Problem, Problem.id == Attempt.problem_id)
        .join(ProblemTag, ProblemTag.problem_id == Attempt.problem_id)
        .where(Attempt.handle_id == handle_id, ~ProblemTag.tag.startswith("*"))
        .group_by(ProblemTag.tag, band)
    )
    return [Cell(*row) for row in result]


async def band_totals(session: AsyncSession, handle_id: int, width: int) -> list[Cell]:
    """Per-band totals over *all* attempts (no tag join: each attempt counts once)."""
    band = _band(width)
    result = await session.execute(
        select(literal(None).label("tag"), band, func.count(), func.count(Attempt.solved_at))
        .select_from(Attempt)
        .join(Problem, Problem.id == Attempt.problem_id)
        .where(Attempt.handle_id == handle_id)
        .group_by(band)
    )
    return [Cell(*row) for row in result]


# ----------------------------------------------------------------------------- rating history
@dataclass(frozen=True)
class RatingPoint:
    contest_id: int
    contest_name: str | None  # None until the catalog lists the contest
    rank: int
    old_rating: int
    new_rating: int
    rated_at: datetime


async def rating_history(session: AsyncSession, handle_id: int) -> list[RatingPoint]:
    result = await session.execute(
        select(
            RatingChange.contest_id,
            Contest.name,
            RatingChange.rank,
            RatingChange.old_rating,
            RatingChange.new_rating,
            RatingChange.rated_at,
        )
        .outerjoin(Contest, Contest.id == RatingChange.contest_id)
        .where(RatingChange.handle_id == handle_id)
        .order_by(RatingChange.rated_at, RatingChange.contest_id)
    )
    return [RatingPoint(*row) for row in result]


# ----------------------------------------------------------------------------- upsolve
@dataclass(frozen=True)
class UpsolveStats:
    missed: int  # problems attempted live (contest/virtual) but not solved live
    upsolved: int  # ...of which solved later in another context


@dataclass(frozen=True)
class UpsolveProblem:
    problem_id: int
    contest_id: int
    index: str
    name: str
    rating: int | None
    contest_name: str | None
    participated_at: datetime
    tried: bool  # attempted during the contest (live or virtual)


async def upsolve_stats(session: AsyncSession, handle_id: int) -> UpsolveStats:
    live = Attempt.context.in_(LIVE_CONTEXTS)
    per_problem = (
        select(
            func.bool_or(live).label("live"),
            func.bool_or(and_(live, _solved())).label("solved_live"),
            func.bool_or(_solved()).label("solved_any"),
        )
        .where(Attempt.handle_id == handle_id)
        .group_by(Attempt.problem_id)
        .subquery()
    )
    missed = and_(per_problem.c.live, ~per_problem.c.solved_live)
    row = (
        await session.execute(
            select(
                func.count().filter(missed),
                func.count().filter(and_(missed, per_problem.c.solved_any)),
            ).select_from(per_problem)
        )
    ).one()
    return UpsolveStats(missed=row[0], upsolved=row[1])


async def upsolve_candidates(
    session: AsyncSession, handle_id: int, *, max_rating: int, limit: int
) -> tuple[list[UpsolveProblem], int]:
    """Unsolved problems of contests the handle took part in, and the total before ``limit``.

    "Took part" = a contest/virtual attempt on one of its problems, or a rating change for it.
    A problem qualifies if it was never solved (in any context) and either was tried during the
    contest or is rated at most ``max_rating``. Order: tried first, then most recent
    participation, then easiest first.
    """
    live = Attempt.context.in_(LIVE_CONTEXTS)
    participations = union_all(
        select(Problem.contest_id.label("contest_id"), Attempt.first_submit_at.label("at"))
        .select_from(Attempt)
        .join(Problem, Problem.id == Attempt.problem_id)
        .where(Attempt.handle_id == handle_id, live),
        select(RatingChange.contest_id, RatingChange.rated_at).where(
            RatingChange.handle_id == handle_id
        ),
    ).subquery()
    my_contests = (
        select(participations.c.contest_id, func.max(participations.c.at).label("at"))
        .group_by(participations.c.contest_id)
        .cte("my_contests")
    )
    solved_ids = select(Attempt.problem_id).where(Attempt.handle_id == handle_id, _solved())
    tried_ids = select(Attempt.problem_id).where(Attempt.handle_id == handle_id, live)
    tried = Problem.id.in_(tried_ids)

    result = await session.execute(
        select(
            Problem.id,
            Problem.contest_id,
            Problem.index,
            Problem.name,
            Problem.rating,
            Contest.name,
            my_contests.c.at,
            tried.label("tried"),
            func.count().over().label("total"),
        )
        .join(my_contests, my_contests.c.contest_id == Problem.contest_id)
        .outerjoin(Contest, Contest.id == Problem.contest_id)
        .where(Problem.id.not_in(solved_ids), or_(tried, Problem.rating <= max_rating))
        .order_by(
            tried.desc(),
            my_contests.c.at.desc(),
            Problem.rating.asc().nulls_last(),
            Problem.index,
        )
        .limit(limit)
    )
    rows = result.all()
    total = rows[0].total if rows else 0
    return [UpsolveProblem(*row[:8]) for row in rows], total


async def tags_for(session: AsyncSession, problem_ids: Sequence[int]) -> dict[int, list[str]]:
    """Sorted algorithm tags (meta ``*`` tags excluded) for each given problem."""
    if not problem_ids:
        return {}
    result = await session.execute(
        select(ProblemTag.problem_id, ProblemTag.tag)
        .where(ProblemTag.problem_id.in_(problem_ids), ~ProblemTag.tag.startswith("*"))
        .order_by(ProblemTag.problem_id, ProblemTag.tag)
    )
    tags: dict[int, list[str]] = {pid: [] for pid in problem_ids}
    for pid, tag in result:
        tags[pid].append(tag)
    return tags
