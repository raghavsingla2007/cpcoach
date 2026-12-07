"""Contract tests for ``/handles/{h}/analytics/*`` (local/CI Postgres).

A small hand-built history ("alice") with every expected number worked out by hand, plus an
end-to-end run: sync the recorded tourist fixtures (respx), then call every endpoint.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy import insert

from cpcoach_api.config import Settings
from cpcoach_api.db.models import (
    Attempt,
    CFHandle,
    Contest,
    Problem,
    ProblemTag,
    RatingChange,
    Submission,
)
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.main import create_app
from cpcoach_api.schemas.analytics import Overview, RatingHistory, TagMatrix, Upsolve
from cpcoach_api.services.analytics import (
    AnalyticsService,
    ExpectedRates,
    problem_url,
    reach_ceiling,
    streaks,
)
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.sync import HandleSyncService

NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
BASE = "/api/v1/handles"
ENDPOINTS = ("overview", "tags", "rating-history", "upsolve")


def at(month: int, day: int, hour: int = 12, minute: int = 0, year: int = 2026) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


# ----------------------------------------------------------------------------- seed data
# key: (contest_id, index, rating, tags)
PROBLEMS: dict[str, tuple[int, str, int | None, tuple[str, ...]]] = {
    "P1": (1000, "A", 800, ("implementation", "math")),
    "P2": (1000, "B", 1300, ("greedy",)),
    "P3": (1000, "C", 1700, ("dp", "greedy")),
    "P4": (1000, "D", 2400, ("dp",)),  # above reach, never tried -> not an upsolve
    "P5": (1001, "A", 900, ("*special", "math")),  # meta tag is ignored
    "P6": (1001, "B", None, ()),  # unrated, never tried -> not an upsolve
    "P7": (1001, "C", 2600, ("graphs",)),  # above reach but tried in contest -> upsolve
    "P10": (1001, "D", 1600, ("brute force",)),  # untried, within reach -> upsolve
    "P8": (2000, "A", 1000, ("math",)),  # contest 2000: never participated
    "P9": (2000, "B", 1500, ()),  # no tags
    "P11": (2000, "C", None, ("strings",)),  # unrated
}
# (problem, context, first_submit_at, solved_at)
ATTEMPTS: list[tuple[str, str, datetime, datetime | None]] = [
    ("P1", "contest", at(5, 1, 14, 5), at(5, 1, 14, 5)),
    ("P2", "contest", at(5, 1, 14, 30), None),
    ("P2", "upsolve", at(5, 3, 10), at(5, 3, 10)),
    ("P3", "contest", at(5, 1, 14, 50), None),
    ("P5", "contest", at(6, 1, 14, 10), at(6, 1, 14, 10)),
    ("P7", "contest", at(6, 1, 14, 40), None),
    ("P8", "practice", at(6, 13, 23, 30), at(6, 13, 23, 30)),
    ("P9", "practice", at(6, 15, 8), None),
    ("P11", "practice", at(6, 10), None),
]
# (id, problem, created_at, participant_type, verdict)
CEST = timezone(timedelta(hours=2))
SUBMISSIONS: list[tuple[int, str, datetime, str, str]] = [
    (1, "P8", at(1, 10, 10, year=2025), "PRACTICE", "OK"),  # outside the 365-day window
    (2, "P1", at(5, 1, 14, 5), "CONTESTANT", "OK"),
    (3, "P2", at(5, 1, 14, 30), "CONTESTANT", "WRONG_ANSWER"),
    (4, "P3", at(5, 1, 14, 50), "CONTESTANT", "WRONG_ANSWER"),
    (5, "P1", at(5, 2, 9), "PRACTICE", "OK"),
    (6, "P2", at(5, 3, 10), "PRACTICE", "OK"),
    (7, "P5", at(6, 1, 14, 10), "CONTESTANT", "OK"),
    (8, "P7", at(6, 1, 14, 40), "CONTESTANT", "TIME_LIMIT_EXCEEDED"),
    # 01:30 on June 14 in UTC+2 is June 13 in UTC: days are UTC days.
    (9, "P8", datetime(2026, 6, 14, 1, 30, tzinfo=CEST), "PRACTICE", "OK"),
    (10, "P8", at(6, 14, 9), "PRACTICE", "OK"),
    (11, "P9", at(6, 15, 8), "PRACTICE", "WRONG_ANSWER"),
]
# (contest_id, rank, old, new, rated_at); contest 999 is not in the catalog
RATING: list[tuple[int, int, int, int, datetime]] = [
    (999, 1000, 0, 1400, at(4, 1)),
    (1000, 500, 1400, 1450, at(5, 1, 17)),
    (1001, 300, 1450, 1500, at(6, 1, 16)),
]


async def seed_alice(sessions: SessionFactory) -> None:
    async with sessions.begin() as s:
        await s.execute(
            insert(Contest),
            [
                {"id": 1000, "name": "Round 1000 (Div. 2)", "phase": "FINISHED",
                 "start_time": at(5, 1, 14), "duration_s": 7200},
                {"id": 1001, "name": "Round 1001 (Div. 2)", "phase": "FINISHED",
                 "start_time": at(6, 1, 14), "duration_s": 7200},
                {"id": 2000, "name": "Round 2000", "phase": "FINISHED",
                 "start_time": at(3, 1), "duration_s": 7200},
            ],
        )  # fmt: skip
        pid: dict[str, int] = {}
        for key, (cid, idx, rating, tags) in PROBLEMS.items():
            pid[key] = await s.scalar(
                insert(Problem)
                .values(contest_id=cid, index=idx, name=f"Problem {cid}{idx}", rating=rating,
                        in_problemset=True)
                .returning(Problem.id)
            )  # fmt: skip
            for tag in tags:
                await s.execute(insert(ProblemTag).values(problem_id=pid[key], tag=tag))
        hid = await s.scalar(
            insert(CFHandle)
            .values(handle="alice", rating=1500, max_rating=1500, rank="specialist",
                    contest_count=3, last_synced_at=NOW - timedelta(minutes=10))
            .returning(CFHandle.id)
        )  # fmt: skip
        await s.execute(
            insert(Attempt),
            [
                {"handle_id": hid, "problem_id": pid[p], "context": ctx, "first_submit_at": first,
                 "solved_at": solved, "n_wrong_before_ac": 0}
                for p, ctx, first, solved in ATTEMPTS
            ],
        )  # fmt: skip
        await s.execute(
            insert(Submission),
            [
                {"handle_id": hid, "id": sid, "problem_id": pid[p],
                 "contest_id": PROBLEMS[p][0], "created_at": t, "relative_time_s": 0,
                 "participant_type": ptype, "verdict": verdict, "language": "C++20"}
                for sid, p, t, ptype, verdict in SUBMISSIONS
            ],
        )  # fmt: skip
        await s.execute(
            insert(RatingChange),
            [
                {"handle_id": hid, "contest_id": cid, "rank": rank, "old_rating": old,
                 "new_rating": new, "rated_at": t}
                for cid, rank, old, new, t in RATING
            ],
        )  # fmt: skip
        # A synced handle with no history at all.
        await s.execute(
            insert(CFHandle).values(handle="newbie", last_synced_at=NOW - timedelta(minutes=1))
        )


@dataclass
class Env:
    client: httpx.AsyncClient
    app: FastAPI

    async def get(self, path: str, handle: str = "alice", **params: Any) -> httpx.Response:
        return await self.client.get(f"{BASE}/{handle}/analytics/{path}", params=params)


@pytest.fixture
async def env(db_settings: Settings, db_sessions: SessionFactory) -> AsyncIterator[Env]:
    await seed_alice(db_sessions)
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        app.state.analytics = AnalyticsService(app.state.db_sessions, clock=lambda: NOW)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield Env(client, app)


def assert_contract(model: type[BaseModel], body: dict[str, Any]) -> None:
    """The body validates against the response model and has exactly its fields."""
    model.model_validate(body)
    assert set(body) == set(model.model_fields)


# ----------------------------------------------------------------------------- overview
async def test_overview(env: Env) -> None:
    r = await env.get("overview")
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(Overview, body)
    assert body["handle"] == "alice"
    assert body["submissions"] == {
        "total": 11,
        "accepted": 7,
        "first_at": "2025-01-10T10:00:00Z",
        "last_at": "2026-06-15T08:00:00Z",
    }
    assert body["problems"] == {
        "attempted": 8,
        "solved": 4,  # P1, P2 (upsolved), P5, P8
        "solve_rate": 0.5,
        "solved_last_30d": 2,  # first solves since May 16 12:00: P5, P8
        "hardest_solved_rating": 1300,
        "avg_solved_rating": 1000.0,  # (800 + 1300 + 900 + 1000) / 4
    }
    assert body["attempts"] == {"total": 9, "solved": 4, "solve_rate": 0.4444}
    assert body["by_context"] == [
        {"context": "contest", "attempts": 5, "solved": 2, "solve_rate": 0.4},
        {"context": "practice", "attempts": 3, "solved": 1, "solve_rate": 0.3333},
        {"context": "upsolve", "attempts": 1, "solved": 1, "solve_rate": 1.0},
    ]
    # Accepted days: 2025-01-10, May 1-3 (run of 3), Jun 1, Jun 13-14 (run of 2, ends yesterday).
    assert body["streak"] == {"current": 2, "longest": 3, "last_active_on": "2026-06-14"}
    assert body["activity_days"] == 365
    assert body["activity"] == [
        {"date": "2026-05-01", "submissions": 3, "accepted": 1},
        {"date": "2026-05-02", "submissions": 1, "accepted": 1},
        {"date": "2026-05-03", "submissions": 1, "accepted": 1},
        {"date": "2026-06-01", "submissions": 2, "accepted": 1},
        {"date": "2026-06-13", "submissions": 1, "accepted": 1},  # UTC day of the +02:00 one
        {"date": "2026-06-14", "submissions": 1, "accepted": 1},
        {"date": "2026-06-15", "submissions": 1, "accepted": 0},
    ]


async def test_overview_of_handle_without_history(env: Env) -> None:
    r = await env.get("overview", handle="newbie")
    assert r.status_code == 200
    body = r.json()
    assert body["submissions"] == {"total": 0, "accepted": 0, "first_at": None, "last_at": None}
    assert body["problems"]["solve_rate"] is None
    assert body["problems"]["hardest_solved_rating"] is None
    assert body["attempts"] == {"total": 0, "solved": 0, "solve_rate": None}
    assert body["by_context"] == [] and body["activity"] == []
    assert body["streak"] == {"current": 0, "longest": 0, "last_active_on": None}


# ----------------------------------------------------------------------------- tags
async def test_tag_band_matrix(env: Env) -> None:
    r = await env.get("tags")
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(TagMatrix, body)
    assert body["band"] == 200

    def cell(band: int | None, attempts: int, solved: int, rate: float | None) -> dict[str, Any]:
        return {
            "band_start": band,
            "attempts": attempts,
            "solved": solved,
            "solve_rate": rate,
            "expected_rate": None,  # no skill-model provider in this fixture
        }

    # Column totals count every attempt once (P9 has no tags; P11 is unrated -> null, last).
    assert body["bands"] == [
        cell(800, 2, 2, 1.0),
        cell(1000, 1, 1, 1.0),
        cell(1200, 2, 1, 0.5),
        cell(1400, 1, 0, 0.0),
        cell(1600, 1, 0, 0.0),
        cell(2600, 1, 0, 0.0),
        cell(None, 1, 0, 0.0),
    ]
    rows = {t["tag"]: t for t in body["tags"]}
    assert [t["tag"] for t in body["tags"]] == [
        "greedy", "math", "dp", "graphs", "implementation", "strings",
    ]  # fmt: skip
    assert "*special" not in rows
    assert rows["math"] == {
        "tag": "math",
        "attempts": 3,
        "solved": 3,
        "solve_rate": 1.0,
        "expected_rate": None,
        "cells": [cell(800, 2, 2, 1.0), cell(1000, 1, 1, 1.0)],
    }
    # P2: contest miss + upsolve = 2 attempts, 1 solved (attempts are the unit).
    assert rows["greedy"]["cells"] == [cell(1200, 2, 1, 0.5), cell(1600, 1, 0, 0.0)]
    assert rows["strings"]["cells"] == [cell(None, 1, 0, 0.0)]


async def test_tag_band_width_parameter(env: Env) -> None:
    r = await env.get("tags", band=500)
    assert r.status_code == 200
    body = r.json()
    assert body["band"] == 500
    math = next(t for t in body["tags"] if t["tag"] == "math")
    assert [(c["band_start"], c["attempts"]) for c in math["cells"]] == [(500, 2), (1000, 1)]


async def test_tag_matrix_takes_expected_rates_from_the_provider(env: Env) -> None:
    calls: list[int] = []

    async def provider(handle_id: int, width: int) -> ExpectedRates:
        calls.append(width)
        return ExpectedRates(
            cells={(None, 1200): 0.61234, ("greedy", 1200): 0.7, ("greedy", 1600): 0.4},
            rows={"greedy": 0.55},
        )

    env.app.state.analytics = AnalyticsService(
        env.app.state.db_sessions, clock=lambda: NOW, expected=provider
    )
    body = (await env.get("tags")).json()
    assert calls == [200]
    bands = {b["band_start"]: b["expected_rate"] for b in body["bands"]}
    assert bands[1200] == 0.6123 and bands[800] is None and bands[None] is None
    greedy = next(t for t in body["tags"] if t["tag"] == "greedy")
    assert greedy["expected_rate"] == 0.55
    assert [c["expected_rate"] for c in greedy["cells"]] == [0.7, 0.4]
    strings = next(t for t in body["tags"] if t["tag"] == "strings")
    assert strings["expected_rate"] is None  # only an unrated problem: no prediction


async def test_tag_matrix_without_expected_rates_when_the_provider_fails(env: Env) -> None:
    async def broken(handle_id: int, width: int) -> ExpectedRates:
        raise RuntimeError("boom")

    env.app.state.analytics = AnalyticsService(
        env.app.state.db_sessions, clock=lambda: NOW, expected=broken
    )
    r = await env.get("tags")
    assert r.status_code == 200
    body = r.json()
    assert all(b["expected_rate"] is None for b in body["bands"])
    assert body["tags"] and all(t["expected_rate"] is None for t in body["tags"])


@pytest.mark.parametrize("band", [0, 50, 150, 1100, "x"])
async def test_tag_band_width_is_validated(env: Env, band: object) -> None:
    r = await env.get("tags", band=band)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


# ----------------------------------------------------------------------------- rating history
async def test_rating_history(env: Env) -> None:
    r = await env.get("rating-history")
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(RatingHistory, body)
    assert (body["current"], body["max"], body["min"], body["contests"]) == (1500, 1500, 1400, 3)
    assert body["points"] == [
        {"contest_id": 999, "contest_name": None, "rank": 1000, "old_rating": 0,
         "new_rating": 1400, "delta": 1400, "rated_at": "2026-04-01T12:00:00Z"},
        {"contest_id": 1000, "contest_name": "Round 1000 (Div. 2)", "rank": 500,
         "old_rating": 1400, "new_rating": 1450, "delta": 50, "rated_at": "2026-05-01T17:00:00Z"},
        {"contest_id": 1001, "contest_name": "Round 1001 (Div. 2)", "rank": 300,
         "old_rating": 1450, "new_rating": 1500, "delta": 50, "rated_at": "2026-06-01T16:00:00Z"},
    ]  # fmt: skip


async def test_rating_history_of_unrated_handle(env: Env) -> None:
    body = (await env.get("rating-history", handle="newbie")).json()
    assert body == {
        "handle": "newbie",
        "current": None,
        "max": None,
        "min": None,
        "contests": 0,
        "points": [],
    }


# ----------------------------------------------------------------------------- upsolve
async def test_upsolve(env: Env) -> None:
    r = await env.get("upsolve")
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(Upsolve, body)
    assert body["max_problem_rating"] == 1800  # rating 1500 + 300
    # Missed in contest: P2 (upsolved later), P3, P7.
    assert body["stats"] == {"missed": 3, "upsolved": 1, "upsolve_rate": 0.3333}
    assert body["total"] == 3
    assert [(p["contest_id"], p["index"], p["tried"]) for p in body["problems"]] == [
        (1001, "C", True),  # tried, most recent contest (rated 2400+ but tried: kept)
        (1000, "C", True),  # tried
        (1001, "D", False),  # untried, within reach
    ]
    first = body["problems"][0]
    assert first == {
        "contest_id": 1001,
        "index": "C",
        "name": "Problem 1001C",
        "rating": 2600,
        "tags": ["graphs"],
        "contest_name": "Round 1001 (Div. 2)",
        "participated_at": "2026-06-01T16:00:00Z",  # latest of attempts and rating update
        "tried": True,
        "url": "https://codeforces.com/contest/1001/problem/C",
    }
    assert body["problems"][1]["tags"] == ["dp", "greedy"]


async def test_upsolve_limit(env: Env) -> None:
    body = (await env.get("upsolve", limit=1)).json()
    assert body["total"] == 3
    assert [p["index"] for p in body["problems"]] == ["C"]


@pytest.mark.parametrize("limit", [0, 101])
async def test_upsolve_limit_is_validated(env: Env, limit: int) -> None:
    assert (await env.get("upsolve", limit=limit)).status_code == 422


async def test_upsolve_of_handle_without_history(env: Env) -> None:
    body = (await env.get("upsolve", handle="newbie")).json()
    assert body["max_problem_rating"] == 1500  # unrated: 1200 + 300
    assert body["stats"] == {"missed": 0, "upsolved": 0, "upsolve_rate": None}
    assert (body["total"], body["problems"]) == (0, [])


# ----------------------------------------------------------------------------- common contract
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_handle_is_case_insensitive(env: Env, path: str) -> None:
    r = await env.get(path, handle="ALICE")
    assert r.status_code == 200
    assert r.json()["handle"] == "alice"
    assert "x-request-id" in r.headers


@pytest.mark.parametrize("path", ENDPOINTS)
async def test_unsynced_handle_is_404_not_synced(env: Env, path: str) -> None:
    r = await env.get(path, handle="nobody")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_synced"


@pytest.mark.parametrize("path", ENDPOINTS)
@pytest.mark.parametrize("bad", ["ab", "x" * 25, "semi;colon"])
async def test_invalid_handle_is_422(env: Env, path: str, bad: str) -> None:
    r = await env.get(path, handle=bad)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


async def test_analytics_without_database_is_503(settings: Settings) -> None:
    app = create_app(settings)  # no DATABASE_URL
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get(f"{BASE}/alice/analytics/overview")
    assert r.status_code == 503 and r.json()["error"]["code"] == "db_not_configured"


def test_openapi_documents_the_analytics_endpoints(settings: Settings) -> None:
    spec = create_app(settings).openapi()
    expected = {
        "overview": "Overview",
        "tags": "TagMatrix",
        "rating-history": "RatingHistory",
        "upsolve": "Upsolve",
    }
    for path, schema in expected.items():
        op = spec["paths"][f"/api/v1/handles/{{handle}}/analytics/{path}"]["get"]
        ok = op["responses"]["200"]["content"]["application/json"]["schema"]
        assert ok == {"$ref": f"#/components/schemas/{schema}"}
        assert "404" in op["responses"]
        handle = next(p for p in op["parameters"] if p["name"] == "handle")
        assert handle["schema"]["pattern"] == r"^[A-Za-z0-9_.-]{3,24}$"
    tags_params = spec["paths"]["/api/v1/handles/{handle}/analytics/tags"]["get"]["parameters"]
    band = next(p for p in tags_params if p["name"] == "band")["schema"]
    assert (band["default"], band["multipleOf"], band["minimum"], band["maximum"]) == (
        200, 100, 100, 1000,
    )  # fmt: skip


# ----------------------------------------------------------------------------- end to end
async def test_sync_then_analytics_on_recorded_fixtures(
    db_settings: Settings,
    db_engine: object,
    cf_mock: respx.MockRouter,
    cf_fixture: Callable[[str], Any],
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> None:
    for method in ("user.info", "user.status", "user.rating"):
        cf_mock.get(f"/{method}").mock(
            return_value=httpx.Response(200, json=cf_fixture(f"{method}.json"))
        )
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        gateway = fast_gateway_factory()
        app.state.sync = HandleSyncService(app.state.db_sessions, gateway)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            synced = await client.post(f"{BASE}/tourist/sync")
            assert synced.status_code == 200, synced.text
            counts = synced.json()["profile"]["counts"]
            got = {p: await client.get(f"{BASE}/tourist/analytics/{p}") for p in ENDPOINTS}
        await gateway.aclose()

    assert {p: r.status_code for p, r in got.items()} == dict.fromkeys(ENDPOINTS, 200)
    overview = got["overview"].json()
    assert overview["problems"]["solved"] == counts["solved_problems"] == 4
    assert overview["attempts"]["total"] == counts["attempts"] == 13
    assert overview["submissions"]["total"] == counts["submissions"] == 15
    history = got["rating-history"].json()
    assert history["contests"] == counts["rating_changes"] == 8
    assert history["points"][0]["old_rating"] == 0
    tags = got["tags"].json()
    assert sum(b["attempts"] for b in tags["bands"]) == 13
    upsolve = got["upsolve"].json()
    assert upsolve["max_problem_rating"] == 3408 + 300
    assert all(p["tried"] or (p["rating"] or 0) <= 3708 for p in upsolve["problems"])


# ----------------------------------------------------------------------------- pure helpers
@pytest.mark.parametrize(
    ("days", "today", "expected"),
    [
        ([], date(2026, 1, 10), (0, 0)),
        ([date(2026, 1, 10)], date(2026, 1, 10), (1, 1)),
        ([date(2026, 1, 9)], date(2026, 1, 10), (1, 1)),  # yesterday still counts
        ([date(2026, 1, 8)], date(2026, 1, 10), (0, 1)),  # a full day missed: broken
        ([date(2026, 1, d) for d in (1, 2, 3, 5, 6)], date(2026, 1, 6), (2, 3)),
        ([date(2025, 12, 31), date(2026, 1, 1)], date(2026, 1, 1), (2, 2)),  # year boundary
    ],
)
def test_streaks(days: list[date], today: date, expected: tuple[int, int]) -> None:
    assert streaks(days, today) == expected


def test_problem_url() -> None:
    assert problem_url(1950, "B2") == "https://codeforces.com/contest/1950/problem/B2"
    assert problem_url(104_000, "A") == "https://codeforces.com/gym/104000/problem/A"


@pytest.mark.parametrize(
    ("rating", "ceiling"), [(None, 1500), (400, 1100), (800, 1100), (2100, 2400)]
)
def test_reach_ceiling(rating: int | None, ceiling: int) -> None:
    assert reach_ceiling(rating) == ceiling
