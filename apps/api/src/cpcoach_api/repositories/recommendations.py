"""SQL for skills, recommendation lists and the online hit rate (task 28)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import ColumnElement, and_, delete, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import (
    Attempt,
    Contest,
    Problem,
    ProblemTag,
    RecommendationItem,
    RecommendationList,
    SkillEstimate,
)

HIT_WINDOW = timedelta(days=7)


# --------------------------------------------------------------------------- catalog version
async def catalog_version(session: AsyncSession) -> tuple[int, str, str]:
    """Changes whenever problems or contests are added or refreshed (cache key)."""
    n, p_at = (
        await session.execute(select(func.count(Problem.id), func.max(Problem.updated_at)))
    ).one()
    c_at = await session.scalar(select(func.max(Contest.updated_at)))
    return int(n), str(p_at), str(c_at)


# --------------------------------------------------------------------------- skills
@dataclass(frozen=True)
class SkillRow:
    tag: str
    theta: float
    sigma: float
    delta_sigma: float
    n_obs: int


async def replace_skills(
    session: AsyncSession,
    handle_id: int,
    rows: Sequence[SkillRow],
    *,
    model_version: str,
    computed_at: datetime,
) -> None:
    await session.execute(delete(SkillEstimate).where(SkillEstimate.handle_id == handle_id))
    if rows:
        await session.execute(
            insert(SkillEstimate),
            [
                {
                    "handle_id": handle_id,
                    "tag": r.tag,
                    "theta": r.theta,
                    "sigma": r.sigma,
                    "delta_sigma": r.delta_sigma,
                    "n_obs": r.n_obs,
                    "model_version": model_version,
                    "computed_at": computed_at,
                }
                for r in rows
            ],
        )


async def load_skills(session: AsyncSession, handle_id: int) -> list[SkillEstimate]:
    result = await session.scalars(
        select(SkillEstimate).where(SkillEstimate.handle_id == handle_id)
    )
    return list(result)


# --------------------------------------------------------------------------- lists
@dataclass(frozen=True)
class NewItem:
    problem_id: int
    score: float
    reasons: list[dict[str, object]]


@dataclass(frozen=True)
class StoredItem:
    rank: int
    problem_id: int
    contest_id: int
    index: str
    name: str
    rating: int | None
    tags: list[str]
    score: float
    reasons: list[dict[str, object]]
    solved_at: datetime | None


@dataclass(frozen=True)
class StoredList:
    id: int
    strategy: str
    fallback_reason: str | None
    model_version: str
    for_date: date
    generated_at: datetime
    items: list[StoredItem]


def _active(
    handle_id: int, for_date: date, strategy: str, model_version: str
) -> list[ColumnElement[bool]]:
    return [
        RecommendationList.handle_id == handle_id,
        RecommendationList.for_date == for_date,
        RecommendationList.strategy == strategy,
        RecommendationList.model_version == model_version,
        RecommendationList.superseded_at.is_(None),
    ]


async def get_active_list(
    session: AsyncSession, handle_id: int, for_date: date, strategy: str, model_version: str
) -> StoredList | None:
    lst = await session.scalar(
        select(RecommendationList).where(*_active(handle_id, for_date, strategy, model_version))
    )
    if lst is None:
        return None
    tags = (
        select(ProblemTag.problem_id, func.array_agg(ProblemTag.tag).label("tags"))
        .group_by(ProblemTag.problem_id)
        .subquery()
    )
    result = await session.execute(
        select(
            RecommendationItem,
            Problem.contest_id,
            Problem.index,
            Problem.name,
            Problem.rating,
            tags.c.tags,
        )
        .join(Problem, Problem.id == RecommendationItem.problem_id)
        .outerjoin(tags, tags.c.problem_id == Problem.id)
        .where(RecommendationItem.list_id == lst.id)
        .order_by(RecommendationItem.rank)
    )
    rows = result.all()
    return StoredList(
        id=lst.id,
        strategy=lst.strategy,
        fallback_reason=lst.fallback_reason,
        model_version=lst.model_version,
        for_date=lst.for_date,
        generated_at=lst.generated_at,
        items=[
            StoredItem(
                rank=item.rank,
                problem_id=item.problem_id,
                contest_id=cid,
                index=idx,
                name=name,
                rating=rating,
                tags=sorted(tag_list or []),
                score=item.score,
                reasons=list(item.reasons),
                solved_at=item.solved_at,
            )
            for item, cid, idx, name, rating, tag_list in rows
        ],
    )


async def insert_list(
    session: AsyncSession,
    *,
    handle_id: int,
    for_date: date,
    strategy: str,
    model_version: str,
    fallback_reason: str | None,
    generated_at: datetime,
    items: Sequence[NewItem],
) -> bool:
    """Insert an active list; False if a concurrent request already stored one."""
    list_id = await session.scalar(
        pg_insert(RecommendationList)
        .values(
            handle_id=handle_id,
            for_date=for_date,
            strategy=strategy,
            model_version=model_version,
            fallback_reason=fallback_reason,
            generated_at=generated_at,
        )
        .on_conflict_do_nothing(
            index_elements=["handle_id", "for_date", "strategy", "model_version"],
            index_where=text("superseded_at IS NULL"),
        )
        .returning(RecommendationList.id)
    )
    if list_id is None:
        return False
    if items:
        await session.execute(
            insert(RecommendationItem),
            [
                {
                    "list_id": list_id,
                    "rank": rank,
                    "problem_id": it.problem_id,
                    "score": it.score,
                    "reasons": it.reasons,
                }
                for rank, it in enumerate(items, start=1)
            ],
        )
    return True


async def set_fallback_reason(
    session: AsyncSession,
    handle_id: int,
    for_date: date,
    strategy: str,
    model_version: str,
    reason: str,
) -> None:
    await session.execute(
        update(RecommendationList)
        .where(*_active(handle_id, for_date, strategy, model_version))
        .values(fallback_reason=reason)
    )


async def supersede_lists(
    session: AsyncSession, handle_id: int, for_date: date, at: datetime
) -> int:
    """Invalidate the handle's active lists for ``for_date`` (kept for the hit rate)."""
    result = await session.execute(
        update(RecommendationList)
        .where(
            RecommendationList.handle_id == handle_id,
            RecommendationList.for_date == for_date,
            RecommendationList.superseded_at.is_(None),
        )
        .values(superseded_at=at)
    )
    return int(result.rowcount)  # type: ignore[attr-defined]


async def mark_solved(session: AsyncSession, handle_id: int) -> int:
    """Set ``solved_at`` on recommended items the handle solved after the list was generated
    (the first solve in any context)."""
    first = (
        select(Attempt.problem_id, func.min(Attempt.solved_at).label("solved_at"))
        .where(Attempt.handle_id == handle_id, Attempt.solved_at.is_not(None))
        .group_by(Attempt.problem_id)
        .subquery()
    )
    result = await session.execute(
        update(RecommendationItem)
        .where(
            RecommendationItem.list_id == RecommendationList.id,
            RecommendationList.handle_id == handle_id,
            RecommendationItem.problem_id == first.c.problem_id,
            RecommendationItem.solved_at.is_(None),
            first.c.solved_at >= RecommendationList.generated_at,
        )
        .values(solved_at=first.c.solved_at)
        .execution_options(synchronize_session=False)
    )
    return int(result.rowcount)  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- hit rate
@dataclass(frozen=True)
class HitRateRow:
    strategy: str
    lists: int
    handles: int
    items: int
    hits: int


async def hit_rates(session: AsyncSession, now: datetime) -> list[HitRateRow]:
    """Per served strategy, over lists generated at least 7 days ago: distinct recommended
    (handle, date, problem) items and how many were solved within 7 days of being listed.
    Superseded lists count too (they were shown)."""
    rl, ri = RecommendationList, RecommendationItem
    base = (
        select(
            rl.strategy.label("strategy"),
            rl.handle_id.label("handle_id"),
            rl.for_date.label("for_date"),
            ri.problem_id.label("problem_id"),
            func.bool_or(
                and_(ri.solved_at.is_not(None), ri.solved_at <= rl.generated_at + HIT_WINDOW)
            ).label("hit"),
        )
        .join(ri, ri.list_id == rl.id)
        .where(rl.generated_at <= now - HIT_WINDOW)
        .group_by(rl.strategy, rl.handle_id, rl.for_date, ri.problem_id)
        .subquery()
    )
    result = await session.execute(
        select(
            base.c.strategy,
            func.count(func.distinct(func.concat(base.c.handle_id, "/", base.c.for_date))),
            func.count(func.distinct(base.c.handle_id)),
            func.count(),
            func.count().filter(base.c.hit),
        ).group_by(base.c.strategy)
    )
    return [HitRateRow(s, int(lists), int(h), int(n), int(hits)) for s, lists, h, n, hits in result]
