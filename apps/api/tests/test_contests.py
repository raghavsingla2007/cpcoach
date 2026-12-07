"""Upcoming contests and the what-if table (task 30): reference-pool selection and permanent
caching (respx-mocked ``contest.ratingChanges``), the two-pool rule, new-account and unrated
users, and errors. Local/CI Postgres."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from cpcoach_api.config import Settings
from cpcoach_api.db.models import ContestPool
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.main import create_app
from cpcoach_api.repositories import handles as hrepo
from cpcoach_api.repositories.catalog import ContestRow, upsert_contests
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.contests import WHAT_IF_RANKS, ContestService
from cpcoach_core.problems import parse_division
from cpcoach_core.rating import what_if

NOW = datetime.now(UTC).replace(microsecond=0)
POOL_SIZE = 3000
UPCOMING = 3001  # Div. 2, in 3 days
REFERENCE = 2990  # most recent settled rated Div. 2
UNRATED = 2995  # newer, but its rating changes are unavailable
TOO_RECENT = 2999  # ended 10 hours ago: not settled
OLDER = 2980


def contest(cid: int, name: str, start: datetime, phase: str = "FINISHED") -> ContestRow:
    return ContestRow(cid, name, parse_division(name), phase, start, 7200)


def pool_ratings() -> list[int]:
    rng = np.random.default_rng(0)
    ratings = rng.normal(1450, 330, POOL_SIZE).round().astype(int).clip(1, 3500).tolist()
    for i in range(0, POOL_SIZE, 10):  # every 10th participant: first contest (displayed 0)
        ratings[i] = 0
    return ratings


@dataclass
class Env:
    client: httpx.AsyncClient
    app: FastAPI
    calls: list[int]
    sessions: SessionFactory

    async def whatif(self, handle: str, contest_id: int = UPCOMING) -> httpx.Response:
        return await self.client.get(
            f"/api/v1/handles/{handle}/whatif", params={"contest_id": contest_id}
        )


async def seed_handle(
    sessions: SessionFactory, handle: str, changes: list[tuple[int, int, int]]
) -> None:
    async with sessions.begin() as s:
        row = await hrepo.upsert_profile(
            s, hrepo.ProfileRow(handle=handle, rating=None, max_rating=None, rank=None)
        )
        await hrepo.replace_rating_changes(
            s,
            row.id,
            [
                hrepo.RatingChangeRow(cid, 100, old, new, NOW - timedelta(days=200 - 10 * i))
                for i, (cid, old, new) in enumerate(changes)
            ],
        )
        await hrepo.mark_synced(
            s, row.id, at=NOW, last_submission_id=None, contest_count=len(changes)
        )


@pytest.fixture
async def env(
    db_settings: Settings,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> AsyncIterator[Env]:
    async with db_sessions.begin() as s:
        await upsert_contests(
            s,
            [
                contest(UPCOMING, "Codeforces Round 1200 (Div. 2)", NOW + timedelta(days=3),
                        "BEFORE"),
                contest(3002, "Codeforces Round 1201 (Div. 1)", NOW + timedelta(days=5), "BEFORE"),
                contest(3003, "Kotlin Heroes: Episode 20", NOW + timedelta(days=6), "BEFORE"),
                contest(2970, "Codeforces Round 1100 (Div. 2)", NOW - timedelta(days=1), "BEFORE"),
                contest(TOO_RECENT, "Codeforces Round 1199 (Div. 2)", NOW - timedelta(hours=12)),
                contest(UNRATED, "Codeforces Round 1198 (Div. 2)", NOW - timedelta(days=4)),
                contest(REFERENCE, "Codeforces Round 1197 (Div. 2)", NOW - timedelta(days=8)),
                contest(OLDER, "Codeforces Round 1190 (Div. 2)", NOW - timedelta(days=20)),
            ],
        )  # fmt: skip
    # Established (10 contests), new account after 2 contests, never rated.
    await seed_handle(db_sessions, "alice", [(1000 + i, 1500, 1520) for i in range(9)]
                      + [(1009, 1520, 1600)])  # fmt: skip
    await seed_handle(db_sessions, "newbie", [(1100, 0, 500), (1101, 500, 820)])
    await seed_handle(db_sessions, "fresh", [])

    calls: list[int] = []
    ratings = pool_ratings()

    def handle(request: httpx.Request) -> httpx.Response:
        cid = int(request.url.params["contestId"])
        calls.append(cid)
        if cid == UNRATED:
            return httpx.Response(
                400,
                json={"status": "FAILED", "comment": "contestId: Rating changes are unavailable"},
            )
        rows: list[dict[str, Any]] = [
            {"contestId": cid, "contestName": "x", "handle": f"p{i}", "rank": i + 1,
             "ratingUpdateTimeSeconds": 1, "oldRating": r, "newRating": r + 1}
            for i, r in enumerate(ratings)
        ]  # fmt: skip
        return httpx.Response(200, json={"status": "OK", "result": rows})

    cf_mock.get("/contest.ratingChanges").mock(side_effect=handle)
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        gateway = fast_gateway_factory()
        app.state.contests = ContestService(app.state.db_sessions, gateway, clock=lambda: NOW)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield Env(client, app, calls, db_sessions)
        await gateway.aclose()


async def test_upcoming(env: Env) -> None:
    r = await env.client.get("/api/v1/contests/upcoming")
    assert r.status_code == 200
    body = r.json()["contests"]
    assert [c["id"] for c in body] == [UPCOMING, 3002, 3003]  # soonest first, future only
    assert body[0]["division"] == "div2" and body[2]["division"] is None
    assert body[0]["url"] == f"https://codeforces.com/contest/{UPCOMING}"


async def test_whatif_established_user(env: Env) -> None:
    r = await env.whatif("alice")
    assert r.status_code == 200, r.text
    w = r.json()
    assert w["is_estimate"] is True
    assert (w["reference_contest_id"], w["reference_contest_name"]) == (
        REFERENCE, "Codeforces Round 1197 (Div. 2)"
    )  # fmt: skip
    assert w["reference_division"] == "div2"
    # Too-recent contest never fetched; the unrated one fetched once and cached as empty.
    assert env.calls == [UNRATED, REFERENCE]
    zeros = sum(1 for x in pool_ratings() if x == 0)
    assert w["pool_size"] == POOL_SIZE - zeros  # established: pool without first-timers
    assert (w["rating"], w["effective_rating"], w["bonus"]) == (1600, 1600, 0)
    rows = w["rows"]
    assert [x["rank"] for x in rows] == list(WHAT_IF_RANKS)
    deltas = [x["delta"] for x in rows]
    assert deltas == sorted(deltas, reverse=True) and deltas[0] > 0 > deltas[-1]
    assert all(x["new_rating"] == 1600 + x["delta"] for x in rows)
    assert [x["beyond_pool"] for x in rows] == [False] * 8 + [True, True]
    # Same numbers as core.rating on the same pool.
    expected = what_if([x for x in pool_ratings() if x], 1600, WHAT_IF_RANKS)
    assert deltas == expected.deltas.tolist()
    assert w["break_even_rank"] == expected.break_even_rank
    assert any("estimate" in a or "assumed" in a for a in w["assumptions"])

    # Cached permanently: no more Codeforces calls.
    again = await env.whatif("alice")
    assert again.json() == w and env.calls == [UNRATED, REFERENCE]
    async with env.sessions() as s:
        pools = {p.contest_id: len(p.old_ratings) for p in await s.scalars(select(ContestPool))}
    assert pools == {UNRATED: 0, REFERENCE: POOL_SIZE}


async def test_whatif_new_account_and_unrated(env: Env) -> None:
    new = (await env.whatif("newbie")).json()
    # 2 contests: displayed 820, effective 820 + 550, third-contest bonus +250.
    assert (new["rating"], new["effective_rating"], new["bonus"]) == (820, 1370, 250)
    plain = what_if([x for x in pool_ratings() if x], 1370, WHAT_IF_RANKS)
    assert [x["delta"] for x in new["rows"]] == (plain.deltas + 250).tolist()
    assert any("+250 bonus" in a for a in new["assumptions"])

    fresh = (await env.whatif("fresh")).json()
    assert (fresh["rating"], fresh["effective_rating"], fresh["bonus"]) == (0, 1400, 500)
    assert fresh["pool_size"] == POOL_SIZE  # first-timer: everyone, first-timers at 1400
    assert all(x["new_rating"] == x["delta"] for x in fresh["rows"])


async def test_whatif_errors(env: Env) -> None:
    r = await env.whatif("nobody")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_synced"
    r = await env.whatif("alice", 999_999)
    assert r.status_code == 404 and r.json()["error"]["code"] == "contest_not_found"
    r = await env.whatif("alice", 3003)  # Kotlin Heroes: no division
    assert r.status_code == 422 and r.json()["error"]["code"] == "division_unknown"
    r = await env.whatif("alice", 3002)  # Div. 1: no finished Div. 1 round stored
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_reference_contest"
    r = await env.client.get("/api/v1/handles/alice/whatif")
    assert r.status_code == 422


async def test_whatif_codeforces_down_is_503(env: Env, cf_mock: respx.MockRouter) -> None:
    cf_mock.get("/contest.ratingChanges").mock(return_value=httpx.Response(503, text="down"))
    r = await env.whatif("alice")
    assert r.status_code == 503 and r.json()["error"]["code"] == "cf_unavailable"
    assert "Retry-After" in r.headers
