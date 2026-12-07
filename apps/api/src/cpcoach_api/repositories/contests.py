"""SQL for upcoming contests and cached participant pools (task 30)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import Contest, ContestPool

FINISHED = "FINISHED"
BEFORE = "BEFORE"


async def upcoming(session: AsyncSession, now: datetime, limit: int) -> list[Contest]:
    result = await session.scalars(
        select(Contest)
        .where(Contest.phase == BEFORE, Contest.start_time > now)
        .order_by(Contest.start_time, Contest.id)
        .limit(limit)
    )
    return list(result)


async def get_contest(session: AsyncSession, contest_id: int) -> Contest | None:
    return await session.get(Contest, contest_id)


async def reference_candidates(
    session: AsyncSession, division: str, ended_before: datetime, limit: int
) -> list[Contest]:
    """Finished contests of ``division`` that ended before ``ended_before``, newest first."""
    result = await session.scalars(
        select(Contest)
        .where(
            Contest.division == division,
            Contest.phase == FINISHED,
            Contest.start_time.is_not(None),
            Contest.start_time < ended_before,
        )
        .order_by(Contest.start_time.desc(), Contest.id.desc())
        .limit(limit)
    )
    return [c for c in result if c.start_time is not None]


async def get_pools(session: AsyncSession, contest_ids: Sequence[int]) -> dict[int, list[int]]:
    result = await session.execute(
        select(ContestPool.contest_id, ContestPool.old_ratings).where(
            ContestPool.contest_id.in_(contest_ids)
        )
    )
    return {cid: list(ratings) for cid, ratings in result}


async def store_pool(
    session: AsyncSession, contest_id: int, division: str | None, old_ratings: Sequence[int]
) -> None:
    """Cache a finished contest's pool permanently (an empty pool marks an unrated contest)."""
    await session.execute(
        insert(ContestPool)
        .values(contest_id=contest_id, division=division, old_ratings=list(old_ratings))
        .on_conflict_do_nothing(index_elements=["contest_id"])
    )
