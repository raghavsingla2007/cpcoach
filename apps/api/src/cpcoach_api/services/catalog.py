"""Problem/contest catalog sync (PLAN.md §4: ``problemset.problems`` + ``contest.list``).

``refresh_catalog`` is the one entry point, used by the API at startup (in the background) and
by the nightly job (task 33). Each half is refreshed only when its newest row is older than
``max_age`` (24 h by default) unless ``force``. Codeforces is called *before* a transaction is
opened, so no DB connection is held while waiting on the rate limiter.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import structlog

from cpcoach_cf_client import Contest, ProblemsetProblems

from ..db.session import SessionFactory
from ..repositories import catalog as repo
from ..repositories.catalog import ContestRow, ProblemRow

logger = structlog.stdlib.get_logger(__name__)

DEFAULT_MAX_AGE = timedelta(hours=24)


class CatalogSource(Protocol):
    """What the catalog needs from Codeforces (``CodeforcesGateway`` or a ``CodeforcesClient``)."""

    async def problemset_problems(self) -> ProblemsetProblems: ...

    async def contest_list(self, *, gym: bool = False) -> list[Contest]: ...


@dataclass(frozen=True)
class CatalogSyncResult:
    contests: int | None  # rows upserted; None = still fresh, not fetched
    problems: int | None
    tags: int | None

    @property
    def refreshed(self) -> bool:
        return self.contests is not None or self.problems is not None


# TODO(task 22): division is also a ranking feature (PLAN.md §5.4); move this parser to
# packages/core then (shared by ML and API) instead of duplicating it.
_DIV = re.compile(r"div\.?\s*([1-4])\b")


def parse_division(name: str) -> str | None:
    """``div1``/``div2``/``div3``/``div4``, ``div1+2`` (combined and Global rounds), else None."""
    lowered = name.lower()
    divs = set(_DIV.findall(lowered))
    if "global round" in lowered or divs == {"1", "2"}:
        return "div1+2"
    if len(divs) == 1:
        return f"div{divs.pop()}"
    return None


def _ts(seconds: int | None) -> datetime | None:
    return None if seconds is None else datetime.fromtimestamp(seconds, UTC)


def contest_rows(contests: list[Contest]) -> list[ContestRow]:
    return [
        ContestRow(
            id=c.id,
            name=c.name,
            division=parse_division(c.name),
            phase=c.phase,
            start_time=_ts(c.start_time_seconds),
            duration_s=c.duration_seconds,
        )
        for c in contests
    ]


def problem_rows(data: ProblemsetProblems) -> list[ProblemRow]:
    """Catalog rows; problems without a contest id (acmsguru archive) are skipped."""
    solved = {(s.contest_id, s.index): s.solved_count for s in data.problem_statistics}
    rows: dict[tuple[int, str], ProblemRow] = {}
    for p in data.problems:
        if p.contest_id is None:
            continue
        key = (p.contest_id, p.index)
        rows.setdefault(
            key,
            ProblemRow(
                contest_id=p.contest_id,
                index=p.index,
                name=p.name,
                rating=p.rating,
                solved_count=solved.get(key),
                tags=tuple(sorted(set(p.tags))),
            ),
        )
    return list(rows.values())


def _stale(updated_at: datetime | None, now: datetime, max_age: timedelta) -> bool:
    return updated_at is None or now - updated_at > max_age


async def refresh_catalog(
    sessions: SessionFactory,
    source: CatalogSource,
    *,
    max_age: timedelta = DEFAULT_MAX_AGE,
    force: bool = False,
    now: datetime | None = None,
) -> CatalogSyncResult:
    now = now or datetime.now(UTC)
    async with sessions() as session:
        contests_at = await repo.latest_contests_update(session)
        problems_at = await repo.latest_problemset_update(session)

    contests = problems = tags = None
    if force or _stale(contests_at, now, max_age):
        t0 = time.perf_counter()
        rows = contest_rows(await source.contest_list(gym=False))
        async with sessions.begin() as session:
            contests = await repo.upsert_contests(session, rows)
        logger.info(
            "catalog contests refreshed",
            contests=contests,
            duration_ms=round((time.perf_counter() - t0) * 1000),
        )
    if force or _stale(problems_at, now, max_age):
        t0 = time.perf_counter()
        prows = problem_rows(await source.problemset_problems())
        async with sessions.begin() as session:
            problems, tags = await repo.upsert_problemset(session, prows)
        logger.info(
            "catalog problems refreshed",
            problems=problems,
            tags=tags,
            duration_ms=round((time.perf_counter() - t0) * 1000),
        )
    if contests is None and problems is None:
        logger.info("catalog is fresh", contests_at=contests_at, problems_at=problems_at)
    return CatalogSyncResult(contests=contests, problems=problems, tags=tags)


async def refresh_catalog_in_background(
    sessions: SessionFactory, source: CatalogSource, *, max_age: timedelta
) -> None:
    """Startup task: refresh if stale; never raises (the API serves cached data regardless)."""
    try:
        await refresh_catalog(sessions, source, max_age=max_age)
    except asyncio.CancelledError:
        logger.info("catalog refresh cancelled (shutdown)")
        raise
    except Exception as exc:
        # CF errors carry only the method and CF's comment; DB errors never include the URL.
        logger.error("catalog refresh failed", error=type(exc).__name__, detail=str(exc)[:500])
