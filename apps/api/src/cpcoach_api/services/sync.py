"""On-demand handle sync (PLAN.md §1 "Key flows" 1-2, §4 caching, §6).

``POST /handles/{h}/sync`` runs synchronously:

1. **Per-handle lock** (``asyncio.Lock`` keyed by the lower-cased handle) coalesces concurrent
   syncs of one handle. Exactly one uvicorn worker runs, so an in-process lock is global.
2. **Debounce**: if the handle was synced less than 5 minutes ago, the stored data is returned
   without calling Codeforces (a coalesced second request lands here too).
3. Codeforces, through the process's single gateway (limiter wait bounded to 30 s):
   ``user.info`` (404 if the handle does not exist) → ``user.status`` → ``user.rating``.
   A first sync fetches every submission in one call. Later syncs page ``count=200`` from the
   newest until they reach the stored watermark (``last_submission_id``); if that would take
   more than ``sync_max_incremental_pages`` pages, one full fetch is cheaper. Every fetched row
   is upserted, so verdicts of recent in-queue or hacked submissions are refreshed.
4. One transaction: profile, unseen problems, submissions, rating history, and the handle's
   attempts recomputed with ``core.attempts`` (the same code the ML pipeline uses).
5. ``on_synced`` (``RecommenderService.on_synced``): mark ``solved_at`` on earlier
   recommendations, supersede today's lists, refit skills. A failure there is logged and does
   not fail the sync (the next skills/recommendations request recomputes).

No DB connection is held while waiting on Codeforces.
"""

from __future__ import annotations

import time
import weakref
from asyncio import Lock
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import structlog

from cpcoach_cf_client import (
    CodeforcesAPIError,
    CodeforcesError,
    CodeforcesNotFoundError,
    CodeforcesSchemaError,
    CodeforcesUnavailableError,
    RateLimiterTimeout,
    RatingChange,
    Submission,
    User,
)
from cpcoach_core.attempts import SubmissionRecord, build_attempts

from ..db.models import CFHandle
from ..db.session import SessionFactory
from ..errors import APIError
from ..repositories import handles as repo
from ..repositories.handles import (
    AttemptRow,
    HandleCounts,
    ProfileRow,
    RatingChangeRow,
    SeenProblem,
    SubmissionRow,
)
from .codeforces import CodeforcesGateway, utcnow

logger = structlog.stdlib.get_logger(__name__)

# PLAN.md §6: handles are validated by this pattern (path parameter).
HANDLE_PATTERN = r"^[A-Za-z0-9_.-]{3,24}$"
CF_UNAVAILABLE_RETRY_AFTER_S = 30


@dataclass(frozen=True)
class SyncPolicy:
    debounce: timedelta = timedelta(minutes=5)
    page_size: int = 200
    max_incremental_pages: int = 5


@dataclass(frozen=True)
class SyncResult:
    handle: CFHandle
    status: Literal["synced", "fresh"]  # fresh = debounced, no Codeforces calls
    first_sync: bool
    new_submissions: int
    counts: HandleCounts
    cf_calls: int
    duration_ms: int


@dataclass(frozen=True)
class _Fetched:
    user: User
    submissions: list[Submission]
    rating: list[RatingChange]
    cf_calls: int


def _ts(seconds: int) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


class HandleSyncService:
    def __init__(
        self,
        sessions: SessionFactory,
        cf: CodeforcesGateway,
        *,
        policy: SyncPolicy | None = None,
        clock: Callable[[], datetime] = utcnow,
        on_synced: Callable[[int], Awaitable[None]] | None = None,
    ) -> None:
        self._sessions = sessions
        self._cf = cf
        self.policy = policy or SyncPolicy()
        self._clock = clock
        self._on_synced = on_synced
        # Entries vanish once no request holds or waits on the lock.
        self._locks: weakref.WeakValueDictionary[str, Lock] = weakref.WeakValueDictionary()

    def _lock_for(self, handle: str) -> Lock:
        key = handle.lower()
        lock = self._locks.get(key)
        if lock is None:
            lock = Lock()
            self._locks[key] = lock
        return lock

    # ------------------------------------------------------------------ public API
    def now(self) -> datetime:
        return self._clock()

    async def get(self, handle: str) -> tuple[CFHandle, HandleCounts]:
        """Stored profile (``404 not_synced`` if never synced); records the view."""
        async with self._sessions.begin() as session:
            row = await repo.get_handle(session, handle)
            if row is None or row.last_synced_at is None:
                raise APIError(404, "not_synced", f"Handle {handle!r} has not been synced yet.")
            await repo.touch_viewed(session, row.id, self._clock())
            return row, await repo.counts(session, row.id)

    async def sync(self, handle: str) -> SyncResult:
        lock = self._lock_for(handle)
        async with lock:
            return await self._sync_locked(handle)

    # ------------------------------------------------------------------ internals
    async def _sync_locked(self, handle: str) -> SyncResult:
        t0 = time.perf_counter()
        now = self._clock()
        async with self._sessions() as session:
            existing = await repo.get_handle(session, handle)
            if (
                existing is not None
                and existing.last_synced_at is not None
                and now - existing.last_synced_at < self.policy.debounce
            ):
                counts = await repo.counts(session, existing.id)
                logger.info("sync debounced", handle=existing.handle)
                return SyncResult(
                    handle=existing,
                    status="fresh",
                    first_sync=False,
                    new_submissions=0,
                    counts=counts,
                    cf_calls=0,
                    duration_ms=_ms(t0),
                )
            watermark = existing.last_submission_id if existing is not None else None

        fetched = await self._fetch(handle, watermark)
        first_sync = watermark is None
        row, new, counts = await self._store(fetched, now)
        if self._on_synced is not None:
            try:
                await self._on_synced(row.id)
            except Exception:
                logger.exception("post-sync refresh failed", handle=row.handle)
        result = SyncResult(
            handle=row,
            status="synced",
            first_sync=first_sync,
            new_submissions=new,
            counts=counts,
            cf_calls=fetched.cf_calls,
            duration_ms=_ms(t0),
        )
        logger.info(
            "handle synced",
            handle=row.handle,
            first_sync=first_sync,
            new_submissions=new,
            submissions=counts.submissions,
            attempts=counts.attempts,
            cf_calls=fetched.cf_calls,
            duration_ms=result.duration_ms,
        )
        return result

    async def _fetch(self, handle: str, watermark: int | None) -> _Fetched:
        calls = 0
        try:
            users = await self._cf.user_info([handle])
            calls += 1
            if not users:
                raise CodeforcesNotFoundError("user.info", f"handle {handle} not found")
            user = users[0]
            submissions, n = await self._fetch_submissions(user.handle, watermark)
            calls += n
            rating = await self._cf.user_rating(user.handle)
            calls += 1
        except CodeforcesNotFoundError:
            raise APIError(
                404, "handle_not_found", f"Codeforces has no user with handle {handle!r}."
            ) from None
        except RateLimiterTimeout as exc:
            raise APIError(
                503,
                "cf_busy",
                "Too many Codeforces requests are queued; try again shortly.",
                headers={"Retry-After": str(self._cf.retry_after_seconds())},
            ) from exc
        except (CodeforcesUnavailableError, CodeforcesSchemaError, CodeforcesAPIError) as exc:
            logger.warning("codeforces unavailable during sync", error=str(exc)[:300])
            raise APIError(
                503,
                "cf_unavailable",
                "Codeforces is not responding right now; try again in a minute.",
                headers={"Retry-After": str(CF_UNAVAILABLE_RETRY_AFTER_S)},
            ) from exc
        except CodeforcesError as exc:  # pragma: no cover - future error types
            raise APIError(503, "cf_unavailable", "Codeforces request failed.") from exc
        return _Fetched(user=user, submissions=submissions, rating=rating, cf_calls=calls)

    async def _fetch_submissions(
        self, handle: str, watermark: int | None
    ) -> tuple[list[Submission], int]:
        """Returns (submissions, CF calls). Full history on first sync, else pages back to the
        watermark (falling back to a full fetch when that would take too many pages)."""
        if watermark is None:
            return await self._cf.user_status(handle), 1
        size = self.policy.page_size
        fetched: list[Submission] = []
        for page in range(self.policy.max_incremental_pages):
            batch = await self._cf.user_status(handle, from_=1 + page * size, count=size)
            fetched.extend(batch)
            if len(batch) < size or any(s.id <= watermark for s in batch):
                return fetched, page + 1
        logger.info("incremental sync too long; fetching full history", handle=handle)
        return await self._cf.user_status(handle), self.policy.max_incremental_pages + 1

    async def _store(self, f: _Fetched, now: datetime) -> tuple[CFHandle, int, HandleCounts]:
        seen: dict[tuple[int, str], SeenProblem] = {}
        rows: list[SubmissionRow] = []
        for s in f.submissions:
            p = s.problem
            if p.contest_id is None:  # problemset-only archive (acmsguru): not stored
                continue
            key = (p.contest_id, p.index)
            seen.setdefault(key, SeenProblem(p.contest_id, p.index, p.name, p.rating, p.tags))
            rows.append(
                SubmissionRow(
                    id=s.id,
                    problem=key,
                    contest_id=s.contest_id,
                    created_at=_ts(s.creation_time_seconds),
                    relative_time_s=s.relative_time_seconds,
                    participant_type=s.author.participant_type,
                    verdict=s.verdict,
                    language=s.programming_language,
                    passed_tests=s.passed_test_count,
                )
            )
        rating_rows = [
            RatingChangeRow(
                contest_id=r.contest_id,
                rank=r.rank,
                old_rating=r.old_rating,
                new_rating=r.new_rating,
                rated_at=_ts(r.rating_update_time_seconds),
            )
            for r in f.rating
        ]
        u = f.user
        profile = ProfileRow(handle=u.handle, rating=u.rating, max_rating=u.max_rating, rank=u.rank)

        async with self._sessions.begin() as session:
            handle_row = await repo.upsert_profile(session, profile)
            problem_ids = await repo.ensure_problems(session, list(seen.values()))
            new = await repo.upsert_submissions(session, handle_row.id, rows, problem_ids)
            await repo.replace_rating_changes(session, handle_row.id, rating_rows)
            stored = await repo.load_for_attempts(session, handle_row.id)
            attempts = build_attempts(
                SubmissionRecord(
                    id=s.id,
                    problem=s.problem_id,
                    contest_id=s.contest_id,
                    created_at=int(s.created_at.timestamp()),
                    participant_type=s.participant_type,
                    verdict=s.verdict,
                )
                for s in stored
            )
            await repo.replace_attempts(
                session,
                handle_row.id,
                [
                    AttemptRow(
                        problem_id=a.problem,
                        context=a.context.value,
                        first_submit_at=_ts(a.first_submit_at),
                        solved_at=None if a.solved_at is None else _ts(a.solved_at),
                        n_wrong_before_ac=a.n_wrong_before_ac,
                    )
                    for a in attempts
                ],
            )
            newest = max((s.id for s in stored), default=handle_row.last_submission_id)
            await repo.mark_synced(
                session,
                handle_row.id,
                at=now,
                last_submission_id=newest,
                contest_count=len(rating_rows),
            )
            counts = await repo.counts(session, handle_row.id)
            await session.refresh(handle_row)
        return handle_row, new, counts


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)
