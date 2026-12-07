"""Nightly job (``cpcoach_api.jobs.nightly``): catalog refresh, re-sync of recently viewed
handles, precomputed lists, health smoke check, time budget and exit code. Codeforces is
respx with the recorded fixtures; the health endpoint is an ``httpx.MockTransport``."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import select, update

from cpcoach_api.config import DEFAULT_MODEL_DIR, Settings
from cpcoach_api.db.models import CFHandle, RecommendationList
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.jobs.nightly import NightlyConfig, NightlyReport, main, run_nightly
from cpcoach_api.ml_runtime.model import load_model
from cpcoach_api.repositories.handles import recently_viewed
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.recommender import RecommenderService
from cpcoach_api.services.sync import HandleSyncService

NOW = datetime(2026, 12, 8, 2, 0, tzinfo=UTC)
HEALTH_OK = {"status": "ok", "git_sha": "abc", "model_version": "m", "db": "ok"}


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@dataclass
class Env:
    sessions: SessionFactory
    clock: Clock
    sync: HandleSyncService
    recommender: RecommenderService
    gateway: CodeforcesGateway
    cf: respx.MockRouter
    health_calls: list[str]

    def http(self, status: int = 200, body: dict[str, Any] | None = None) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            self.health_calls.append(str(request.url))
            return httpx.Response(status, json=HEALTH_OK if body is None else body)

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def run(self, **kwargs: Any) -> NightlyReport:
        config = kwargs.pop("config", NightlyConfig(api_base_url="https://api.test"))
        http = kwargs.pop("http", None) or self.http()
        async with http:
            return await run_nightly(
                sessions=self.sessions,
                catalog_source=self.gateway,
                sync=self.sync,
                recommender=self.recommender,
                config=config,
                http=http,
                clock=self.clock,
                **kwargs,
            )


def user_info(request: httpx.Request, fixture: Callable[[str], Any]) -> httpx.Response:
    if request.url.params["handles"].lower() == "tourist":
        return httpx.Response(200, json=fixture("user.info.json"))
    return httpx.Response(400, json=fixture("user.info.not_found.json"))


async def add_handle(
    sessions: SessionFactory, handle: str, *, viewed: datetime | None, synced: datetime | None
) -> None:
    async with sessions.begin() as s:
        s.add(CFHandle(handle=handle, last_viewed_at=viewed, last_synced_at=synced))


async def set_viewed(sessions: SessionFactory, handle: str, at: datetime) -> None:
    async with sessions.begin() as s:
        await s.execute(update(CFHandle).where(CFHandle.handle == handle).values(last_viewed_at=at))


async def synced_at(sessions: SessionFactory, handle: str) -> datetime | None:
    async with sessions() as s:
        return (
            await s.execute(select(CFHandle.last_synced_at).where(CFHandle.handle == handle))
        ).scalar_one()


@pytest.fixture
async def env(
    db_settings: Settings,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    cf_fixture: Callable[[str], Any],
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> Any:
    for method in ("user.status", "user.rating", "contest.list", "problemset.problems"):
        cf_mock.get(f"/{method}", name=method).mock(
            return_value=httpx.Response(200, json=cf_fixture(f"{method}.json"))
        )
    cf_mock.get("/user.info", name="user.info").mock(
        side_effect=lambda request: user_info(request, cf_fixture)
    )
    clock = Clock(NOW - timedelta(days=2))
    model = load_model(DEFAULT_MODEL_DIR)
    recommender = RecommenderService(db_sessions, model, clock=clock)
    gateway = fast_gateway_factory()
    sync = HandleSyncService(db_sessions, gateway, clock=clock, on_synced=recommender.on_synced)
    # tourist: first synced two days ago, viewed yesterday.
    await sync.sync("tourist")
    await set_viewed(db_sessions, "tourist", NOW - timedelta(days=1))
    clock.now = NOW
    cf_mock.reset()  # count only the nightly's calls
    yield Env(db_sessions, clock, sync, recommender, gateway, cf_mock, [])
    await gateway.aclose()


async def test_nightly_refreshes_recent_handles_and_precomputes_lists(env: Env) -> None:
    week = NOW - timedelta(days=7)
    await add_handle(env.sessions, "gone_user", viewed=NOW - timedelta(hours=3), synced=week)
    await add_handle(env.sessions, "old_view", viewed=NOW - timedelta(days=8), synced=week)
    await add_handle(env.sessions, "never_synced", viewed=NOW, synced=None)

    report = await env.run()

    assert report.catalog_ok
    assert env.cf.routes["contest.list"].call_count == 1  # forced, even though fresh
    assert env.cf.routes["problemset.problems"].call_count == 1
    # Most recently viewed first; out-of-window and never-synced handles are left alone.
    assert report.handles == 2
    assert report.failed == ["gone_user"]  # renamed/deleted on Codeforces: logged, skipped
    assert report.synced == 1 and report.fresh == 0 and report.skipped == 0
    assert await synced_at(env.sessions, "tourist") == NOW
    assert await synced_at(env.sessions, "old_view") == week
    assert env.cf.routes["user.status"].call_count == 1  # incremental
    # Today's lists exist, so the first visit of the day is served from the cache.
    assert report.lists == 2
    for strategy in ("ltr", "baseline"):
        recs = await env.recommender.recommendations("tourist", strategy)
        assert recs.cached and recs.for_date == NOW.date()
    async with env.sessions() as s:
        lists = (
            await s.execute(
                select(RecommendationList.strategy, RecommendationList.fallback_reason).where(
                    RecommendationList.for_date == NOW.date(),
                    RecommendationList.superseded_at.is_(None),
                )
            )
        ).all()
    # tourist's fixture history is a cold start (< 30 submissions): ltr is served by B2.
    assert lists == [("baseline", "cold_start")]
    assert report.health_ok is True
    assert env.health_calls == ["https://api.test/api/v1/health"]
    assert report.exit_code == 0


async def test_time_budget_skips_the_remaining_handles(env: Env) -> None:
    ticks = itertools.count(0, 100)  # every reading is 100 s later
    report = await env.run(
        config=NightlyConfig(time_budget_s=150, min_handle_budget_s=0),
        monotonic=lambda: float(next(ticks)),
    )
    # t0 = 0; the handle starts at 100 s with 50 s of budget left.
    assert report.handles == 1 and report.synced == 1
    # Less than the minimum per-handle budget left: not started.
    low = await env.run(config=NightlyConfig(time_budget_s=20), monotonic=lambda: 1.0)
    assert low.skipped == 1 and low.synced == 0 and not low.failed
    # Started, then cut off by the budget: skipped, not failed.
    cut = await env.run(
        config=NightlyConfig(time_budget_s=1e-6, min_handle_budget_s=0), monotonic=lambda: 1.0
    )
    assert cut.skipped == 1 and cut.synced == 0 and not cut.failed
    zero = cut
    assert zero.health_ok is None  # API_BASE_URL not set: no ping
    assert zero.exit_code == 0  # incomplete is logged, not a failure


async def test_catalog_and_health_failures_fail_the_job(env: Env) -> None:
    env.cf.routes["contest.list"].mock(
        return_value=httpx.Response(200, json={"status": "FAILED", "comment": "down"})
    )
    report = await env.run(
        config=NightlyConfig(
            api_base_url="https://api.test", health_attempts=2, health_retry_delay_s=0
        ),
        http=env.http(status=502, body={}),
    )
    assert not report.catalog_ok
    assert report.synced == 1  # the handles are still refreshed
    assert report.health_ok is False and len(env.health_calls) == 2
    assert report.exit_code == 1


@pytest.mark.parametrize(
    ("report", "code"),
    [
        (NightlyReport(catalog_ok=True), 0),
        (NightlyReport(catalog_ok=True, synced=2, failed=["a", "b"]), 0),  # half: not systemic
        (NightlyReport(catalog_ok=True, synced=1, failed=["a", "b"]), 1),
        (NightlyReport(catalog_ok=True, health_ok=False), 1),
        (NightlyReport(catalog_ok=True, health_ok=True, fresh=1), 0),
        (NightlyReport(catalog_ok=False), 1),
    ],
)
def test_exit_code(report: NightlyReport, code: int) -> None:
    assert report.exit_code == code


async def test_recently_viewed_order_and_limit(db_sessions: SessionFactory) -> None:
    for i, name in enumerate(["aaa", "bbb", "ccc"]):
        await add_handle(db_sessions, name, viewed=NOW - timedelta(hours=i), synced=NOW)
    async with db_sessions() as s:
        assert await recently_viewed(s, NOW - timedelta(days=1), 2) == ["aaa", "bbb"]
        assert await recently_viewed(s, NOW - timedelta(minutes=30), 10) == ["aaa"]


async def test_main_without_database_url_fails(settings: Settings) -> None:
    assert settings.database_url is None
    assert await main(settings) == 1
