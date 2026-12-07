"""On-demand handle sync + GET /handles/{h} (respx-mocked Codeforces, local/CI Postgres)."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from cpcoach_api.config import Settings
from cpcoach_api.db.models import Attempt, CFHandle, Problem, ProblemTag, RatingChange, Submission
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.main import create_app
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.sync import HandleSyncService, SyncPolicy
from cpcoach_cf_client import AsyncRateLimiter, CodeforcesClient

Fixture = Callable[[str], Any]
TOURIST_NEWEST_ID = 397765879


def ok(result: Any) -> httpx.Response:
    return httpx.Response(200, json={"status": "OK", "result": result})


@dataclass
class FakeCodeforces:
    """In-memory Codeforces for user.info / user.status / user.rating (newest first)."""

    users: dict[str, dict[str, Any]]
    status: dict[str, list[dict[str, Any]]]
    rating: dict[str, list[dict[str, Any]]]
    down: bool = False
    calls: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    def calls_for(self, method: str) -> list[dict[str, str]]:
        return [p for m, p in self.calls if m == method]

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        params = dict(request.url.params)
        self.calls.append((method, params))
        if self.down:
            return httpx.Response(503, text="<html>Codeforces is temporarily unavailable</html>")
        if method == "user.info":
            h = params["handles"]
            user = self.users.get(h.lower())
            if user is None:
                return httpx.Response(
                    400,
                    json={
                        "status": "FAILED",
                        "comment": f"handles: User with handle {h} not found",
                    },
                )
            return ok([user])
        canonical = self.users[params["handle"].lower()]["handle"]
        if method == "user.status":
            subs = self.status[canonical]
            if "from" in params:
                start = int(params["from"]) - 1
                return ok(subs[start : start + int(params["count"])])
            return ok(subs)
        if method == "user.rating":
            return ok(self.rating[canonical])
        return httpx.Response(404)

    def add_submission(self, handle: str, sub: dict[str, Any]) -> None:
        self.status[handle].insert(0, sub)  # newest first, like Codeforces


def new_submission(
    sid: int,
    handle: str,
    contest_id: int,
    index: str,
    *,
    ptype: str = "PRACTICE",
    verdict: str | None = "OK",
    t: int = 1_796_000_000,
    tags: tuple[str, ...] = ("math",),
) -> dict[str, Any]:
    return {
        "id": sid,
        "contestId": contest_id,
        "creationTimeSeconds": t,
        "relativeTimeSeconds": 2147483647,
        "problem": {
            "contestId": contest_id,
            "index": index,
            "name": f"Problem {contest_id}{index}",
            "type": "PROGRAMMING",
            "rating": 1900,
            "tags": list(tags),
        },
        "author": {
            "contestId": contest_id,
            "members": [{"handle": handle}],
            "participantType": ptype,
        },
        "programmingLanguage": "C++20",
        "verdict": verdict,
        "passedTestCount": 10,
    }


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC).replace(microsecond=0)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


@dataclass
class SyncEnv:
    client: httpx.AsyncClient
    cf: FakeCodeforces
    clock: Clock
    app: FastAPI
    sessions: SessionFactory

    @property
    def service(self) -> HandleSyncService:
        svc: HandleSyncService = self.app.state.sync
        return svc

    async def sync(self, handle: str = "tourist") -> httpx.Response:
        return await self.client.post(f"/api/v1/handles/{handle}/sync")


def make_service(app: FastAPI, gateway: CodeforcesGateway, clock: Clock) -> HandleSyncService:
    return HandleSyncService(app.state.db_sessions, gateway, policy=SyncPolicy(), clock=clock)


@pytest.fixture
async def env(
    db_settings: Settings,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    cf_fixture: Fixture,
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> AsyncIterator[SyncEnv]:
    user = cf_fixture("user.info.json")["result"][0]
    fake = FakeCodeforces(
        users={"tourist": user},
        status={"tourist": copy.deepcopy(cf_fixture("user.status.json")["result"])},
        rating={"tourist": cf_fixture("user.rating.json")["result"]},
    )
    cf_mock.route().mock(side_effect=fake.handle)
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        gateway = fast_gateway_factory()
        clock = Clock()
        app.state.sync = make_service(app, gateway, clock)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield SyncEnv(client, fake, clock, app, db_sessions)
        await gateway.aclose()


async def attempts_by_problem(
    sessions: SessionFactory, handle: str = "tourist"
) -> dict[tuple[str, str], Attempt]:
    async with sessions() as s:
        rows = await s.execute(
            select(Attempt, Problem.contest_id, Problem.index)
            .join(Problem, Problem.id == Attempt.problem_id)
            .join(CFHandle, CFHandle.id == Attempt.handle_id)
            .where(CFHandle.handle == handle)
        )
        return {(f"{cid}{idx}", a.context): a for a, cid, idx in rows}


# ----------------------------------------------------------------------------- validation
async def test_get_never_synced_handle_is_404_not_synced(env: SyncEnv) -> None:
    r = await env.client.get("/api/v1/handles/tourist")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_synced"
    assert env.cf.calls == []


@pytest.mark.parametrize("bad", ["ab", "x" * 25, "bad handle", "semi;colon", "émile"])
async def test_invalid_handles_are_rejected(env: SyncEnv, bad: str) -> None:
    for r in (await env.sync(bad), await env.client.get(f"/api/v1/handles/{bad}")):
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "validation_error"
    assert env.cf.calls == []


# ----------------------------------------------------------------------------- first sync
async def test_first_sync_stores_profile_submissions_rating_and_attempts(env: SyncEnv) -> None:
    r = await env.sync("TOURIST")  # any case; Codeforces' spelling is stored

    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["status"], body["first_sync"], body["cf_calls"]) == ("synced", True, 3)
    assert body["new_submissions"] == 15
    profile = body["profile"]
    assert (profile["handle"], profile["rating"], profile["max_rating"]) == ("tourist", 3408, 4009)
    assert profile["rank"] == "legendary grandmaster"
    assert profile["contest_count"] == 8
    assert profile["stale"] is False
    assert profile["counts"] == {
        "submissions": 15,
        "attempts": 13,
        "solved_problems": 4,  # 2279E, 920F, 2155F, 2142H
        "rating_changes": 8,
    }
    # First sync: the whole history in one call (no from/count).
    assert env.cf.calls_for("user.status") == [{"handle": "tourist"}]
    assert [m for m, _ in env.cf.calls] == ["user.info", "user.status", "user.rating"]

    attempts = await attempts_by_problem(env.sessions)
    e = attempts[("2279E", "contest")]
    assert e.solved_at is not None and e.n_wrong_before_ac == 1  # WA, then OK, then in-queue
    assert attempts[("920F", "practice")].solved_at is not None
    assert attempts[("2155F", "contest")].solved_at is not None  # OUT_OF_COMPETITION
    assert attempts[("2159F", "contest")].n_wrong_before_ac == 0  # SKIPPED doesn't count
    assert attempts[("1883A", "practice")].n_wrong_before_ac == 0  # compilation error

    async with env.sessions() as s:
        h = await s.scalar(select(CFHandle).where(CFHandle.handle == "tourist"))
        assert h is not None
        assert h.last_submission_id == TOURIST_NEWEST_ID
        assert h.last_synced_at == env.clock.now == h.last_viewed_at
        queued = await s.get(Submission, (h.id, TOURIST_NEWEST_ID))
        assert queued is not None and queued.verdict is None
        assert queued.created_at == datetime.fromtimestamp(1794066970, UTC)
        p = await s.scalar(select(Problem).where(Problem.contest_id == 2279, Problem.index == "E"))
        assert p is not None and not p.in_problemset and p.rating == 2800
        tags = set(await s.scalars(select(ProblemTag.tag).where(ProblemTag.problem_id == p.id)))
        assert tags == {"brute force", "dfs and similar", "matrices", "meet-in-the-middle"}
        first = await s.scalar(
            select(RatingChange).where(RatingChange.handle_id == h.id, RatingChange.contest_id == 2)
        )
        assert first is not None and (first.old_rating, first.new_rating) == (0, 1602)


async def test_get_after_sync_returns_profile_and_records_view(env: SyncEnv) -> None:
    await env.sync()
    env.clock.advance(hours=2)
    r = await env.client.get("/api/v1/handles/Tourist")
    assert r.status_code == 200
    body = r.json()
    assert body["handle"] == "tourist" and body["stale"] is True
    assert body["counts"]["submissions"] == 15
    async with env.sessions() as s:
        h = await s.scalar(select(CFHandle).where(CFHandle.handle == "tourist"))
        assert h is not None and h.last_viewed_at == env.clock.now
        assert h.last_synced_at == env.clock.now - timedelta(hours=2)


async def test_catalog_rows_are_reused_not_overwritten(env: SyncEnv) -> None:
    async with env.sessions.begin() as s:
        s.add(
            Problem(
                contest_id=920,
                index="F",
                name="SUM and REPLACE",
                rating=2000,
                solved_count=7000,
                in_problemset=True,
            )
        )
    await env.sync()
    async with env.sessions() as s:
        rows = list(await s.scalars(select(Problem).where(Problem.contest_id == 920)))
        assert len(rows) == 1 and rows[0].in_problemset and rows[0].solved_count == 7000


# ----------------------------------------------------------------------------- debounce, lock
async def test_resync_within_5_minutes_is_debounced(env: SyncEnv) -> None:
    await env.sync()
    n_calls = len(env.cf.calls)
    env.clock.advance(minutes=4, seconds=59)
    r = await env.sync()
    assert r.status_code == 200
    body = r.json()
    assert (body["status"], body["cf_calls"], body["new_submissions"]) == ("fresh", 0, 0)
    assert body["profile"]["counts"]["submissions"] == 15
    assert len(env.cf.calls) == n_calls


async def test_concurrent_syncs_of_one_handle_coalesce(env: SyncEnv) -> None:
    a, b = await asyncio.gather(env.sync("tourist"), env.sync("TOURIST"))
    assert a.status_code == b.status_code == 200
    assert sorted([a.json()["status"], b.json()["status"]]) == ["fresh", "synced"]
    assert len(env.cf.calls_for("user.info")) == 1


# ----------------------------------------------------------------------------- incremental
async def test_incremental_sync_pages_back_to_the_watermark(env: SyncEnv) -> None:
    await env.sync()
    env.service.policy = SyncPolicy(page_size=2, max_incremental_pages=5)
    # Contest 2279 was taken part in: practice on its problem F is an upsolve.
    wrong = new_submission(397800001, "tourist", 2279, "F", verdict="WRONG_ANSWER")
    env.cf.add_submission("tourist", wrong)
    env.cf.add_submission("tourist", new_submission(397800002, "tourist", 2279, "F"))
    env.cf.add_submission("tourist", new_submission(397800003, "tourist", 1, "A"))
    # The in-queue submission has since been judged.
    queued = next(s for s in env.cf.status["tourist"] if s["id"] == TOURIST_NEWEST_ID)
    queued["verdict"] = "WRONG_ANSWER"
    env.clock.advance(minutes=6)

    r = await env.sync()

    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["status"], body["first_sync"], body["new_submissions"]) == ("synced", False, 3)
    assert body["cf_calls"] == 4  # user.info + 2 pages + user.rating
    assert env.cf.calls_for("user.status")[1:] == [
        {"handle": "tourist", "from": "1", "count": "2"},
        {"handle": "tourist", "from": "3", "count": "2"},  # holds the watermark: stop
    ]
    assert body["profile"]["counts"]["submissions"] == 18
    attempts = await attempts_by_problem(env.sessions)
    up = attempts[("2279F", "upsolve")]
    assert up.solved_at is not None and up.n_wrong_before_ac == 1
    assert ("1A", "practice") in attempts
    assert attempts[("2279E", "contest")].n_wrong_before_ac == 1  # judged after the AC: same
    async with env.sessions() as s:
        h = await s.scalar(select(CFHandle).where(CFHandle.handle == "tourist"))
        assert h is not None and h.last_submission_id == 397800003
        sub = await s.get(Submission, (h.id, TOURIST_NEWEST_ID))
        assert sub is not None and sub.verdict == "WRONG_ANSWER"


async def test_incremental_sync_with_nothing_new(env: SyncEnv) -> None:
    await env.sync()
    env.clock.advance(minutes=10)
    r = await env.sync()
    body = r.json()
    assert (body["status"], body["new_submissions"], body["cf_calls"]) == ("synced", 0, 3)
    assert env.cf.calls_for("user.status")[-1] == {"handle": "tourist", "from": "1", "count": "200"}
    assert body["profile"]["counts"]["attempts"] == 13


async def test_too_many_pages_falls_back_to_one_full_fetch(env: SyncEnv) -> None:
    await env.sync()
    env.service.policy = SyncPolicy(page_size=2, max_incremental_pages=1)
    for i in range(5):
        env.cf.add_submission("tourist", new_submission(397900000 + i, "tourist", 5, "A"))
    env.clock.advance(minutes=6)
    r = await env.sync()
    body = r.json()
    assert body["new_submissions"] == 5 and body["cf_calls"] == 4
    assert env.cf.calls_for("user.status")[1:] == [
        {"handle": "tourist", "from": "1", "count": "2"},
        {"handle": "tourist"},
    ]


async def test_team_submission_is_stored_for_each_member(env: SyncEnv) -> None:
    shared = new_submission(398000000, "tourist", 7, "B")
    shared["author"]["members"].append({"handle": "Petr"})
    env.cf.add_submission("tourist", shared)
    env.cf.users["petr"] = {"handle": "Petr", "rating": 3000, "maxRating": 3200, "rank": "lgm"}
    env.cf.status["Petr"] = [copy.deepcopy(shared)]
    env.cf.rating["Petr"] = []
    assert (await env.sync("tourist")).status_code == 200
    assert (await env.sync("petr")).status_code == 200
    async with env.sessions() as s:
        owners = list(
            await s.scalars(select(Submission.handle_id).where(Submission.id == 398000000))
        )
        assert len(owners) == 2


async def test_archive_problems_without_contest_are_skipped(env: SyncEnv) -> None:
    sub = new_submission(398100000, "tourist", 1, "A")
    sub["contestId"] = None
    sub["problem"] = {"problemsetName": "acmsguru", "index": "100", "name": "A+B", "tags": []}
    env.cf.add_submission("tourist", sub)
    r = await env.sync()
    assert r.status_code == 200 and r.json()["profile"]["counts"]["submissions"] == 15


# ----------------------------------------------------------------------------- errors
async def test_unknown_codeforces_handle_is_404(env: SyncEnv) -> None:
    r = await env.sync("no_such_user")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "handle_not_found"
    async with env.sessions() as s:
        assert await s.scalar(select(CFHandle)) is None
    assert [m for m, _ in env.cf.calls] == ["user.info"]  # no retries for "not found"


async def test_codeforces_down_is_503_with_retry_after(env: SyncEnv) -> None:
    env.cf.down = True
    r = await env.sync()
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "cf_unavailable"
    assert r.headers["retry-after"] == "30"
    assert len(env.cf.calls) == 2  # retried (fast gateway: 2 attempts), then gave up
    async with env.sessions() as s:
        assert await s.scalar(select(CFHandle)) is None


async def test_bounded_limiter_wait_is_503_with_retry_after(env: SyncEnv) -> None:
    """If the next Codeforces slot is further away than the max wait, fail fast with 503."""
    limiter = AsyncRateLimiter(2.1, max_wait=0.5, clock=lambda: 100.0)
    await limiter.acquire()  # someone else just took the slot: the next one is 2.1 s away
    gateway = CodeforcesGateway(CodeforcesClient(limiter=limiter))
    env.app.state.sync = make_service(env.app, gateway, env.clock)
    try:
        r = await env.sync()
    finally:
        await gateway.aclose()
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "cf_busy"
    assert r.headers["retry-after"] == "3"  # ceil(2.1)
    assert env.cf.calls == []


async def test_sync_without_database_is_503(settings: Settings) -> None:
    app = create_app(settings)  # no DATABASE_URL
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/api/v1/handles/tourist/sync")
    assert r.status_code == 503 and r.json()["error"]["code"] == "db_not_configured"
