"""Catalog sync: problemset.problems + contest.list into Postgres (respx, recorded fixtures)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from cpcoach_api.config import Settings
from cpcoach_api.db.models import Contest, Problem, ProblemTag
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.main import create_app
from cpcoach_api.services import codeforces as cf_module
from cpcoach_api.services.catalog import (
    problem_rows,
    refresh_catalog,
    refresh_catalog_in_background,
)
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_cf_client import ProblemsetProblems
from cpcoach_core.problems import parse_division

Fixture = Callable[[str], Any]


def mock_catalog(
    cf_mock: respx.MockRouter, cf_fixture: Fixture, problemset: Any = None
) -> tuple[respx.Route, respx.Route]:
    contests = cf_mock.get("/contest.list", params={"gym": "false"}).mock(
        return_value=httpx.Response(200, json=cf_fixture("contest.list.json"))
    )
    problems = cf_mock.get("/problemset.problems").mock(
        return_value=httpx.Response(200, json=problemset or cf_fixture("problemset.problems.json"))
    )
    return contests, problems


async def tags_of(session: AsyncSession, contest_id: int, index: str) -> list[str]:
    rows = await session.scalars(
        select(ProblemTag.tag)
        .join(Problem)
        .where(Problem.contest_id == contest_id, Problem.index == index)
        .order_by(ProblemTag.tag)
    )
    return list(rows)


# ----------------------------------------------------------------------------- pure helpers
@pytest.mark.parametrize(
    ("name", "division"),
    [
        ("Codeforces Round 1139 (Div. 2)", "div2"),
        ("Codeforces Round 1133 (Div. 1)", "div1"),
        ("Codeforces Round 1138 (Div. 3)", "div3"),
        ("Codeforces Round 999 (Div. 4)", "div4"),
        ("Educational Codeforces Round 197 (Rated for Div. 2)", "div2"),
        ("Codeforces Round 1000 (Div. 1 + Div. 2)", "div1+2"),
        ("Codeforces Global Round 30", "div1+2"),
        ("Kotlin Heroes: Practice 15", None),
        ("2026-2027 ICPC, NERC, Northern Eurasia Finals (Unrated, Online Mirror)", None),
        ("Codeforces Round (Div. 2 + Div. 3)", None),
    ],
)
def test_parse_division(name: str, division: str | None) -> None:
    assert parse_division(name) == division


def test_problem_rows(cf_fixture: Fixture) -> None:
    data = cf_fixture("problemset.problems.json")["result"]
    data["problems"].append({"problemsetName": "acmsguru", "index": "100", "name": "A+B"})
    data["problems"].append(copy.deepcopy(data["problems"][0]))  # duplicate: kept once
    rows = {(r.contest_id, r.index): r for r in problem_rows(ProblemsetProblems(**data))}
    assert len(rows) == 14  # acmsguru skipped, duplicate merged
    assert rows[(2294, "F")].solved_count == 105
    assert rows[(2211, "H")].rating == 3500 and rows[(2211, "H")].tags == ()
    assert rows[(2294, "E")].tags == tuple(sorted(rows[(2294, "E")].tags))


# ----------------------------------------------------------------------------- DB sync
async def test_refresh_catalog_inserts_everything(
    db_sessions: SessionFactory,
    fast_cf: CodeforcesGateway,
    cf_mock: respx.MockRouter,
    cf_fixture: Fixture,
) -> None:
    contests_route, problems_route = mock_catalog(cf_mock, cf_fixture)
    assert fast_cf.last_ok_at is None

    result = await refresh_catalog(db_sessions, fast_cf)

    assert (result.contests, result.problems) == (8, 14)
    assert result.tags == sum(
        len(set(p["tags"])) for p in cf_fixture("problemset.problems.json")["result"]["problems"]
    )
    assert contests_route.call_count == problems_route.call_count == 1
    assert fast_cf.last_ok_at is not None
    async with db_sessions() as s:
        c = await s.get(Contest, 2294)
        assert c is not None
        assert (c.name, c.division, c.phase, c.duration_s) == (
            "Codeforces Round 1139 (Div. 2)",
            "div2",
            "FINISHED",
            7200,
        )
        assert c.start_time == datetime.fromtimestamp(1796481300, UTC)
        assert c.is_rated is None
        p = await s.scalar(select(Problem).where(Problem.contest_id == 2294, Problem.index == "F"))
        assert p is not None
        assert (p.name, p.rating, p.solved_count, p.in_problemset) == (
            "Homecoming",
            None,
            105,
            True,
        )
        assert await tags_of(s, 2294, "F") == ["dfs and similar", "dp", "implementation", "trees"]


async def test_fresh_catalog_is_not_refetched_until_stale(
    db_sessions: SessionFactory,
    fast_cf: CodeforcesGateway,
    cf_mock: respx.MockRouter,
    cf_fixture: Fixture,
) -> None:
    contests_route, problems_route = mock_catalog(cf_mock, cf_fixture)
    await refresh_catalog(db_sessions, fast_cf)

    again = await refresh_catalog(db_sessions, fast_cf)
    assert not again.refreshed
    assert contests_route.call_count == problems_route.call_count == 1  # no CF calls

    later = datetime.now(UTC) + timedelta(hours=25)
    stale = await refresh_catalog(db_sessions, fast_cf, now=later)
    assert stale.refreshed
    assert contests_route.call_count == problems_route.call_count == 2

    forced = await refresh_catalog(db_sessions, fast_cf, force=True)
    assert forced.refreshed and problems_route.call_count == 3


async def test_refresh_updates_rows_and_replaces_tags(
    db_sessions: SessionFactory,
    fast_cf: CodeforcesGateway,
    cf_mock: respx.MockRouter,
    cf_fixture: Fixture,
) -> None:
    # A problem first seen in someone's submissions (not yet in the catalog).
    async with db_sessions.begin() as s:
        s.add(Problem(contest_id=2294, index="A", name="Domino String", in_problemset=False))
    mock_catalog(cf_mock, cf_fixture)
    await refresh_catalog(db_sessions, fast_cf)

    body = cf_fixture("problemset.problems.json")
    first = body["result"]["problems"][0]
    assert (first["contestId"], first["index"]) == (2294, "F")
    first["rating"] = 2600  # rated after the contest
    first["tags"] = ["dp", "trees"]  # tags edited
    mock_catalog(cf_mock, cf_fixture, problemset=body)
    await refresh_catalog(db_sessions, fast_cf, force=True)

    async with db_sessions() as s:
        f = await s.scalar(select(Problem).where(Problem.contest_id == 2294, Problem.index == "F"))
        assert f is not None and f.rating == 2600
        assert await tags_of(s, 2294, "F") == ["dp", "trees"]
        a = await s.scalar(select(Problem).where(Problem.contest_id == 2294, Problem.index == "A"))
        assert a is not None and a.in_problemset and a.solved_count == 9687
        assert await s.scalar(select(func.count()).select_from(Problem)) == 14  # no duplicate


async def test_background_refresh_never_raises(
    db_sessions: SessionFactory,
    fast_cf: CodeforcesGateway,
    cf_mock: respx.MockRouter,
) -> None:
    cf_mock.get("/contest.list").mock(
        return_value=httpx.Response(400, json={"status": "FAILED", "comment": "boom"})
    )
    await refresh_catalog_in_background(db_sessions, fast_cf, max_age=timedelta(hours=24))
    assert fast_cf.last_ok_at is None  # a failed call is not "ok"
    async with db_sessions() as s:
        assert await s.scalar(select(func.count()).select_from(Contest)) == 0


async def test_startup_refresh_and_health_cf_last_ok_at(
    db_settings: Settings,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    cf_fixture: Fixture,
    monkeypatch: pytest.MonkeyPatch,
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> None:
    """The app refreshes a stale (empty) catalog in the background on startup, and /health
    then reports when Codeforces last answered: the egress check after a deploy."""
    monkeypatch.setattr(
        cf_module.CodeforcesGateway,
        "from_settings",
        classmethod(lambda cls, s: fast_gateway_factory()),
    )
    mock_catalog(cf_mock, cf_fixture)
    app = create_app(db_settings.model_copy(update={"catalog_sync_on_startup": True}))
    async with app.router.lifespan_context(app):
        await app.state.catalog_task
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = (await client.get("/api/v1/health")).json()
    assert body["db"] == "ok"
    assert body["cf_last_ok_at"] is not None
    assert datetime.fromisoformat(body["cf_last_ok_at"]) <= datetime.now(UTC)
    async with db_sessions() as s:
        assert await s.scalar(select(func.count()).select_from(Contest)) == 8
