"""SQL for the problem/contest catalog (PostgreSQL upserts, chunked to bound parameters)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import Contest, Problem, ProblemTag

# asyncpg allows 32767 bind parameters per statement; stay well below.
_CHUNK_ROWS = 1000


def _chunks[T](rows: Sequence[T], size: int = _CHUNK_ROWS) -> Iterator[Sequence[T]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


@dataclass(frozen=True)
class ContestRow:
    id: int
    name: str
    division: str | None
    phase: str
    start_time: datetime | None
    duration_s: int


@dataclass(frozen=True)
class ProblemRow:
    contest_id: int
    index: str
    name: str
    rating: int | None
    solved_count: int | None
    tags: tuple[str, ...]


async def latest_contests_update(session: AsyncSession) -> datetime | None:
    value: datetime | None = await session.scalar(select(func.max(Contest.updated_at)))
    return value


async def latest_problemset_update(session: AsyncSession) -> datetime | None:
    """Newest refresh of a ``problemset.problems`` row (problems seen only in submissions don't
    count: they are not part of the catalog refresh)."""
    value: datetime | None = await session.scalar(
        select(func.max(Problem.updated_at)).where(Problem.in_problemset)
    )
    return value


async def upsert_contests(session: AsyncSession, rows: Sequence[ContestRow]) -> int:
    for chunk in _chunks(rows):
        stmt = insert(Contest).values(
            [
                {
                    "id": r.id,
                    "name": r.name,
                    "division": r.division,
                    "phase": r.phase,
                    "start_time": r.start_time,
                    "duration_s": r.duration_s,
                }
                for r in chunk
            ]
        )
        await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[Contest.id],
                set_={
                    "name": stmt.excluded.name,
                    "division": stmt.excluded.division,
                    "phase": stmt.excluded.phase,
                    "start_time": stmt.excluded.start_time,
                    "duration_s": stmt.excluded.duration_s,
                    "updated_at": func.now(),
                },
            )
        )
    return len(rows)


async def upsert_problemset(session: AsyncSession, rows: Sequence[ProblemRow]) -> tuple[int, int]:
    """Upsert catalog problems (``in_problemset = true``) and replace their tags.

    Returns ``(problems, tags)`` written.
    """
    ids: dict[tuple[int, str], int] = {}
    for chunk in _chunks(rows):
        stmt = insert(Problem).values(
            [
                {
                    "contest_id": r.contest_id,
                    "index": r.index,
                    "name": r.name,
                    "rating": r.rating,
                    "solved_count": r.solved_count,
                    "in_problemset": True,
                }
                for r in chunk
            ]
        )
        result = await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[Problem.contest_id, Problem.index],
                set_={
                    "name": stmt.excluded.name,
                    "rating": stmt.excluded.rating,
                    "solved_count": stmt.excluded.solved_count,
                    "in_problemset": True,
                    "updated_at": func.now(),
                },
            ).returning(Problem.id, Problem.contest_id, Problem.index)
        )
        ids.update({(cid, idx): pid for pid, cid, idx in result})

    tag_rows = sorted(
        {(ids[(r.contest_id, r.index)], tag) for r in rows for tag in r.tags}
    )  # sorted: concurrent refreshes lock rows in the same order
    problem_ids = sorted(ids.values())
    for id_chunk in _chunks(problem_ids, 5000):
        await session.execute(delete(ProblemTag).where(ProblemTag.problem_id.in_(id_chunk)))
    for tag_chunk in _chunks(tag_rows, 5000):
        await session.execute(
            insert(ProblemTag)
            .values([{"problem_id": pid, "tag": tag} for pid, tag in tag_chunk])
            .on_conflict_do_nothing()
        )
    return len(ids), len(tag_rows)
