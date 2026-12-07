"""Nightly refresh (PLAN.md §1 flow 4): ``python -m cpcoach_api.jobs.nightly``.

Run by ``.github/workflows/nightly.yml`` at 02:00 UTC against Neon (``DATABASE_URL`` secret), with
the **same code** as the API:

1. **Catalog**: ``problemset.problems`` + ``contest.list`` (forced, 2 Codeforces calls).
2. **Handles viewed in the last ``NIGHTLY_WINDOW_DAYS`` days** (most recent first, at most
   ``NIGHTLY_MAX_HANDLES``): an incremental sync each (``HandleSyncService``, about 3 calls), which
   also refits skills and supersedes stale lists, then **today's lists** are computed and stored
   (``ltr`` and ``baseline``; only ``baseline`` if no ranker ships), so the first visit of the day
   is served from the cache.
3. **Smoke check**: ``GET {API_BASE_URL}/api/v1/health`` (allowing for a ~1 min cold start). It
   does not keep the free Render instance warm, and is not meant to.

**Limits.** One process, one ``CodeforcesGateway``: the in-process limiter keeps calls >= 2.1 s
apart, as in the API. Work stops at ``NIGHTLY_TIME_BUDGET_SECONDS`` (each handle also gets at most
the remaining budget); the rest is logged as skipped. A handle that fails is logged and the job
moves on.

**Logs** are structlog key-value lines, one per step plus a final summary; they never contain the
database URL or any other secret (errors are logged by type and API error code only).

**Exit code** 1 if the catalog refresh failed, the health check failed, or more than half of the
attempted handles failed (systemic trouble such as Codeforces being down); 0 otherwise.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import httpx
import structlog

from ..config import Settings, get_settings
from ..db.session import SessionFactory, create_engine, create_session_factory
from ..errors import APIError
from ..logging import configure_logging
from ..ml_runtime.model import load_model
from ..repositories.handles import recently_viewed
from ..schemas.recommendations import Strategy
from ..services.catalog import CatalogSource, refresh_catalog
from ..services.codeforces import CodeforcesGateway, utcnow
from ..services.recommender import RecommenderService
from ..services.sync import HandleSyncService, SyncPolicy

logger = structlog.stdlib.get_logger("cpcoach_api.jobs.nightly")

HEALTH_PATH = "/api/v1/health"
HEALTH_ATTEMPTS = 3
HEALTH_TIMEOUT_S = 90.0  # a sleeping free instance takes ~1 min to answer
HEALTH_RETRY_DELAY_S = 10.0


@dataclass(frozen=True)
class NightlyConfig:
    window: timedelta = timedelta(days=7)
    max_handles: int = 300
    time_budget_s: float = 2400.0
    # Don't start a handle with less budget left than this (a first sync of a big account
    # takes ~15 s plus the limiter's spacing).
    min_handle_budget_s: float = 30.0
    api_base_url: str | None = None
    health_attempts: int = HEALTH_ATTEMPTS
    health_retry_delay_s: float = HEALTH_RETRY_DELAY_S

    @classmethod
    def from_settings(cls, settings: Settings) -> NightlyConfig:
        return cls(
            window=timedelta(days=settings.nightly_window_days),
            max_handles=settings.nightly_max_handles,
            time_budget_s=settings.nightly_time_budget_seconds,
            api_base_url=settings.api_base_url,
        )


@dataclass
class NightlyReport:
    catalog_ok: bool = False
    handles: int = 0
    synced: int = 0
    fresh: int = 0
    failed: list[str] = field(default_factory=list)
    skipped: int = 0
    lists: int = 0
    health_ok: bool | None = None  # None: not configured
    duration_s: float = 0.0

    @property
    def attempted(self) -> int:
        return self.synced + self.fresh + len(self.failed)

    @property
    def exit_code(self) -> int:
        systemic = self.attempted > 0 and len(self.failed) * 2 > self.attempted
        return 1 if (not self.catalog_ok or self.health_ok is False or systemic) else 0


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, APIError):
        return str(exc.code)
    return type(exc).__name__


async def ping_health(
    http: httpx.AsyncClient,
    base_url: str,
    *,
    attempts: int = HEALTH_ATTEMPTS,
    retry_delay_s: float = HEALTH_RETRY_DELAY_S,
) -> bool:
    url = base_url.rstrip("/") + HEALTH_PATH
    for attempt in range(1, attempts + 1):
        try:
            r = await http.get(url, timeout=HEALTH_TIMEOUT_S)
            body = (
                r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            )
            if r.status_code == 200 and body.get("status") == "ok":
                logger.info(
                    "health ok",
                    attempt=attempt,
                    git_sha=body.get("git_sha"),
                    model_version=body.get("model_version"),
                    db=body.get("db"),
                )
                return True
            logger.warning("health not ok", attempt=attempt, status=r.status_code)
        except httpx.HTTPError as exc:
            logger.warning("health unreachable", attempt=attempt, error=type(exc).__name__)
        if attempt < attempts:
            await asyncio.sleep(retry_delay_s)
    return False


async def run_nightly(
    *,
    sessions: SessionFactory,
    catalog_source: CatalogSource,
    sync: HandleSyncService,
    recommender: RecommenderService,
    config: NightlyConfig,
    http: httpx.AsyncClient | None = None,
    clock: Callable[[], datetime] = utcnow,
    monotonic: Callable[[], float] = time.monotonic,
) -> NightlyReport:
    report = NightlyReport()
    t0 = monotonic()

    def remaining() -> float:
        return config.time_budget_s - (monotonic() - t0)

    # 1. catalog -------------------------------------------------------------------------
    try:
        await refresh_catalog(sessions, catalog_source, force=True, now=clock())
        report.catalog_ok = True
    except Exception as exc:
        logger.error("catalog refresh failed", error=_error_code(exc))

    # 2. recently viewed handles -----------------------------------------------------------
    since = clock() - config.window
    async with sessions() as session:
        handles = await recently_viewed(session, since, config.max_handles)
    report.handles = len(handles)
    strategies: list[Strategy] = (
        ["ltr", "baseline"] if recommender.model.use_ranker else ["baseline"]
    )
    logger.info(
        "nightly handles",
        handles=len(handles),
        window_days=config.window.days,
        max_handles=config.max_handles,
        strategies=strategies,
    )
    for i, handle in enumerate(handles):
        budget = remaining()
        if budget <= 0 or budget < config.min_handle_budget_s:
            report.skipped = len(handles) - i
            logger.warning("time budget exhausted", skipped=report.skipped)
            break
        h0 = monotonic()
        deadline = asyncio.timeout(budget)
        try:
            async with deadline:
                result = await sync.sync(handle)
                for strategy in strategies:
                    await recommender.recommendations(handle, strategy)
        except TimeoutError:
            if deadline.expired():  # cut off by the budget: this and the rest are skipped
                report.skipped = len(handles) - i
                logger.warning("time budget exhausted", handle=handle, skipped=report.skipped)
                break
            report.failed.append(handle)
            logger.warning("handle failed", handle=handle, error="TimeoutError")
            continue
        except Exception as exc:
            report.failed.append(handle)
            logger.warning("handle failed", handle=handle, error=_error_code(exc))
            continue
        if result.status == "synced":
            report.synced += 1
        else:
            report.fresh += 1
        report.lists += len(strategies)
        logger.info(
            "handle refreshed",
            handle=handle,
            status=result.status,
            new_submissions=result.new_submissions,
            cf_calls=result.cf_calls,
            duration_ms=round((monotonic() - h0) * 1000),
        )

    # 3. smoke check -----------------------------------------------------------------------
    if config.api_base_url:
        if http is None:
            async with httpx.AsyncClient(follow_redirects=True) as client:
                report.health_ok = await ping_health(
                    client,
                    config.api_base_url,
                    attempts=config.health_attempts,
                    retry_delay_s=config.health_retry_delay_s,
                )
        else:
            report.health_ok = await ping_health(
                http,
                config.api_base_url,
                attempts=config.health_attempts,
                retry_delay_s=config.health_retry_delay_s,
            )
    else:
        logger.info("health check skipped (API_BASE_URL not set)")

    report.duration_s = round(monotonic() - t0, 1)
    logger.info(
        "nightly done",
        catalog_ok=report.catalog_ok,
        handles=report.handles,
        synced=report.synced,
        fresh=report.fresh,
        failed=len(report.failed),
        failed_handles=report.failed[:20],
        skipped=report.skipped,
        lists=report.lists,
        health_ok=report.health_ok,
        duration_s=report.duration_s,
        exit_code=report.exit_code,
    )
    return report


async def main(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)
    if settings.database_url is None:
        logger.error("DATABASE_URL is not set")
        return 1
    model = load_model(settings.model_dir)
    engine = create_engine(settings.database_url.get_secret_value(), pool_size=2, max_overflow=0)
    cf = CodeforcesGateway.from_settings(settings)
    try:
        sessions = create_session_factory(engine)
        recommender = RecommenderService(sessions, model)
        sync = HandleSyncService(
            sessions,
            cf,
            policy=SyncPolicy(
                debounce=timedelta(seconds=settings.sync_debounce_seconds),
                page_size=settings.sync_page_size,
                max_incremental_pages=settings.sync_max_incremental_pages,
            ),
            on_synced=recommender.on_synced,
        )
        report = await run_nightly(
            sessions=sessions,
            catalog_source=cf,
            sync=sync,
            recommender=recommender,
            config=NightlyConfig.from_settings(settings),
        )
        return report.exit_code
    finally:
        await cf.aclose()
        await engine.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
