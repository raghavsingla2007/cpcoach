"""SQL for handles and their synced data (submissions, rating changes, attempts)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Boolean, Label, delete, func, literal_column, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import Attempt, CFHandle, Problem, ProblemTag, RatingChange, Submission

_CHUNK_ROWS = 1000  # asyncpg: at most 32767 bind parameters per statement
_INSERTED: Label[bool] = literal_column("(xmax = 0)", Boolean).label("inserted")


def _chunks[T](rows: Sequence[T], size: int = _CHUNK_ROWS) -> Iterator[Sequence[T]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


# ----------------------------------------------------------------------------- row types
@dataclass(frozen=True)
class ProfileRow:
    handle: str  # canonical case, as Codeforces returns it
    rating: int | None
    max_rating: int | None
    rank: str | None


@dataclass(frozen=True)
class SeenProblem:
    """A problem as it appears inside a submission (may be missing from the catalog)."""

    contest_id: int
    index: str
    name: str
    rating: int | None
    tags: tuple[str, ...]


@dataclass(frozen=True)
class SubmissionRow:
    id: int
    problem: tuple[int, str]  # (contest_id, index)
    contest_id: int | None
    created_at: datetime
    relative_time_s: int
    participant_type: str
    verdict: str | None
    language: str
    passed_tests: int


@dataclass(frozen=True)
class RatingChangeRow:
    contest_id: int
    rank: int
    old_rating: int
    new_rating: int
    rated_at: datetime


@dataclass(frozen=True)
class AttemptRow:
    problem_id: int
    context: str
    first_submit_at: datetime
    solved_at: datetime | None
    n_wrong_before_ac: int


@dataclass(frozen=True)
class StoredSubmission:
    """What ``core.attempts`` needs from a stored submission."""

    id: int
    problem_id: int
    contest_id: int | None
    created_at: datetime
    participant_type: str
    verdict: str | None


@dataclass(frozen=True)
class HandleCounts:
    submissions: int
    attempts: int
    solved_problems: int
    rating_changes: int


# ----------------------------------------------------------------------------- handles
async def get_handle(session: AsyncSession, handle: str) -> CFHandle | None:
    """Case-insensitive lookup (``handle`` is citext)."""
    row: CFHandle | None = await session.scalar(select(CFHandle).where(CFHandle.handle == handle))
    return row


async def upsert_profile(session: AsyncSession, profile: ProfileRow) -> CFHandle:
    stmt = insert(CFHandle).values(
        handle=profile.handle,
        rating=profile.rating,
        max_rating=profile.max_rating,
        rank=profile.rank,
    )
    upsert = stmt.on_conflict_do_update(
        index_elements=[CFHandle.handle],
        set_={
            "handle": stmt.excluded.handle,  # adopt Codeforces' canonical case
            "rating": stmt.excluded.rating,
            "max_rating": stmt.excluded.max_rating,
            "rank": stmt.excluded.rank,
        },
    ).returning(CFHandle.id)
    handle_id = (await session.execute(upsert)).scalar_one()
    row = await session.get(CFHandle, handle_id, populate_existing=True)
    assert row is not None
    return row


async def mark_synced(
    session: AsyncSession,
    handle_id: int,
    *,
    at: datetime,
    last_submission_id: int | None,
    contest_count: int,
) -> None:
    await session.execute(
        update(CFHandle)
        .where(CFHandle.id == handle_id)
        .values(
            last_synced_at=at,
            last_viewed_at=at,
            last_submission_id=last_submission_id,
            contest_count=contest_count,
        )
    )


async def touch_viewed(session: AsyncSession, handle_id: int, at: datetime) -> None:
    await session.execute(
        update(CFHandle).where(CFHandle.id == handle_id).values(last_viewed_at=at)
    )


async def recently_viewed(session: AsyncSession, since: datetime, limit: int) -> list[str]:
    """Handles synced at least once and viewed at or after ``since``, most recent view first
    (the nightly refresh set)."""
    result = await session.execute(
        select(CFHandle.handle)
        .where(CFHandle.last_viewed_at >= since, CFHandle.last_synced_at.is_not(None))
        .order_by(CFHandle.last_viewed_at.desc(), CFHandle.id)
        .limit(limit)
    )
    return list(result.scalars())


async def counts(session: AsyncSession, handle_id: int) -> HandleCounts:
    submissions = select(func.count()).where(Submission.handle_id == handle_id).scalar_subquery()
    attempts = select(func.count()).where(Attempt.handle_id == handle_id).scalar_subquery()
    solved = (
        select(func.count(func.distinct(Attempt.problem_id)))
        .where(Attempt.handle_id == handle_id, Attempt.solved_at.is_not(None))
        .scalar_subquery()
    )
    rating_changes = (
        select(func.count()).where(RatingChange.handle_id == handle_id).scalar_subquery()
    )
    row = (await session.execute(select(submissions, attempts, solved, rating_changes))).one()
    return HandleCounts(
        submissions=row[0], attempts=row[1], solved_problems=row[2], rating_changes=row[3]
    )


# ----------------------------------------------------------------------------- problems
async def ensure_problems(
    session: AsyncSession, problems: Sequence[SeenProblem]
) -> dict[tuple[int, str], int]:
    """``(contest_id, index) -> problems.id`` for every given problem, inserting the unknown
    ones (``in_problemset = false``, with their tags). Catalog rows are never overwritten."""
    unique = {(p.contest_id, p.index): p for p in problems}
    keys = sorted(unique)
    ids: dict[tuple[int, str], int] = {}
    for key_chunk in _chunks(keys, 5000):
        result = await session.execute(
            select(Problem.id, Problem.contest_id, Problem.index).where(
                tuple_(Problem.contest_id, Problem.index).in_(key_chunk)
            )
        )
        ids.update({(cid, idx): pid for pid, cid, idx in result})

    missing = [unique[k] for k in keys if k not in ids]
    for chunk in _chunks(missing):
        result = await session.execute(
            insert(Problem)
            .values(
                [
                    {
                        "contest_id": p.contest_id,
                        "index": p.index,
                        "name": p.name,
                        "rating": p.rating,
                        "in_problemset": False,
                    }
                    for p in chunk
                ]
            )
            .on_conflict_do_nothing(index_elements=[Problem.contest_id, Problem.index])
            .returning(Problem.id, Problem.contest_id, Problem.index)
        )
        new_ids = {(cid, idx): pid for pid, cid, idx in result}
        ids.update(new_ids)
        tag_rows = [
            {"problem_id": new_ids[(p.contest_id, p.index)], "tag": tag}
            for p in chunk
            if (p.contest_id, p.index) in new_ids
            for tag in sorted(set(p.tags))
        ]
        for tag_chunk in _chunks(tag_rows, 5000):
            await session.execute(insert(ProblemTag).values(tag_chunk).on_conflict_do_nothing())

    # A concurrent catalog refresh may have inserted some of them meanwhile: look those up.
    still = [k for k in keys if k not in ids]
    for still_chunk in _chunks(still, 5000):
        result = await session.execute(
            select(Problem.id, Problem.contest_id, Problem.index).where(
                tuple_(Problem.contest_id, Problem.index).in_(still_chunk)
            )
        )
        ids.update({(cid, idx): pid for pid, cid, idx in result})
    return ids


# ----------------------------------------------------------------------------- submissions
async def upsert_submissions(
    session: AsyncSession,
    handle_id: int,
    rows: Sequence[SubmissionRow],
    problem_ids: dict[tuple[int, str], int],
) -> int:
    """Insert new submissions; refresh verdict/tests of known ones (in-queue -> judged, hacks).

    Returns the number of rows that did not exist before.
    """
    inserted = 0
    for chunk in _chunks(rows):
        stmt = insert(Submission).values(
            [
                {
                    "handle_id": handle_id,
                    "id": r.id,
                    "problem_id": problem_ids[r.problem],
                    "contest_id": r.contest_id,
                    "created_at": r.created_at,
                    "relative_time_s": r.relative_time_s,
                    "participant_type": r.participant_type,
                    "verdict": r.verdict,
                    "language": r.language,
                    "passed_tests": r.passed_tests,
                }
                for r in chunk
            ]
        )
        # xmax = 0 only for freshly inserted rows (PostgreSQL MVCC), so RETURNING tells
        # inserts from updates without a second query.
        result = await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[Submission.handle_id, Submission.id],
                set_={
                    "verdict": stmt.excluded.verdict,
                    "passed_tests": stmt.excluded.passed_tests,
                },
            ).returning(_INSERTED)
        )
        inserted += sum(1 for (flag,) in result if flag)
    return inserted


async def load_for_attempts(session: AsyncSession, handle_id: int) -> list[StoredSubmission]:
    result = await session.execute(
        select(
            Submission.id,
            Submission.problem_id,
            Submission.contest_id,
            Submission.created_at,
            Submission.participant_type,
            Submission.verdict,
        ).where(Submission.handle_id == handle_id)
    )
    return [StoredSubmission(*row) for row in result]


async def replace_attempts(
    session: AsyncSession, handle_id: int, attempts: Sequence[AttemptRow]
) -> None:
    await session.execute(delete(Attempt).where(Attempt.handle_id == handle_id))
    for chunk in _chunks(attempts):
        await session.execute(
            insert(Attempt).values(
                [
                    {
                        "handle_id": handle_id,
                        "problem_id": a.problem_id,
                        "context": a.context,
                        "first_submit_at": a.first_submit_at,
                        "solved_at": a.solved_at,
                        "n_wrong_before_ac": a.n_wrong_before_ac,
                    }
                    for a in chunk
                ]
            )
        )


async def replace_rating_changes(
    session: AsyncSession, handle_id: int, rows: Sequence[RatingChangeRow]
) -> None:
    """``user.rating`` always returns the full history, so replace it wholesale."""
    await session.execute(delete(RatingChange).where(RatingChange.handle_id == handle_id))
    for chunk in _chunks(rows):
        await session.execute(
            insert(RatingChange)
            .values(
                [
                    {
                        "handle_id": handle_id,
                        "contest_id": r.contest_id,
                        "rank": r.rank,
                        "old_rating": r.old_rating,
                        "new_rating": r.new_rating,
                        "rated_at": r.rated_at,
                    }
                    for r in chunk
                ]
            )
            .on_conflict_do_nothing()
        )
