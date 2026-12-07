"""Skills, recommendations and the model card (task 28): a generated Codeforces world is synced
through the real sync path (respx-mocked Codeforces, local/CI Postgres), then every endpoint is
exercised: LTR vs baseline, caching, gate-failed and cold-start fallbacks, post-sync refresh
(superseded lists, solved_at, refit skills) and the online hit rate."""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from cpcoach_api.config import DEFAULT_MODEL_DIR, Settings
from cpcoach_api.db.models import RecommendationItem, RecommendationList, SkillEstimate
from cpcoach_api.db.session import SessionFactory
from cpcoach_api.main import create_app
from cpcoach_api.ml_runtime.model import ModelLoadError, load_model
from cpcoach_api.repositories.catalog import (
    ContestRow,
    ProblemRow,
    upsert_contests,
    upsert_problemset,
)
from cpcoach_api.repositories.handles import get_handle
from cpcoach_api.repositories.history import load_user_history
from cpcoach_api.services.analytics import AnalyticsService
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.recommender import RecommenderService, expected_tag_band
from cpcoach_api.services.sync import HandleSyncService, SyncPolicy
from cpcoach_core.problems import TAGS
from cpcoach_core.skill import build_observations, expected_solve
from cpcoach_core.user_state import build_user_state

DAY = 86_400
TAG_SETS = (("dp",), ("greedy",), ("math", "greedy"), ("graphs",), ("dp", "math"), ("strings",))


def ok(result: Any) -> httpx.Response:
    return httpx.Response(200, json={"status": "OK", "result": result})


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC).replace(microsecond=0)

    def __call__(self) -> datetime:
        return self.now


@dataclass
class World:
    """Generated catalog + users in Codeforces JSON shapes (user.status newest first)."""

    now: int
    contests: list[dict[str, Any]] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)
    users: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rating: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    next_id: int = 1

    def sub(self, handle: str, p: dict[str, Any], t: int, ptype: str, verdict: str) -> None:
        self.status.setdefault(handle, []).insert(
            0,
            {
                "id": self.next_id,
                "contestId": p["contestId"],
                "creationTimeSeconds": int(t),
                "relativeTimeSeconds": 2147483647,
                "problem": p,
                "author": {"contestId": p["contestId"], "members": [{"handle": handle}],
                           "participantType": ptype},
                "programmingLanguage": "C++20",
                "verdict": verdict,
                "passedTestCount": 3,
            },
        )  # fmt: skip
        self.next_id += 1

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        params = dict(request.url.params)
        if method == "user.info":
            u = self.users.get(params["handles"].lower())
            if u is None:
                return httpx.Response(400, json={"status": "FAILED", "comment": "not found"})
            return ok([u])
        h = self.users[params["handle"].lower()]["handle"]
        if method == "user.status":
            subs = self.status.get(h, [])
            if "from" in params:
                start = int(params["from"]) - 1
                return ok(subs[start : start + int(params["count"])])
            return ok(subs)
        if method == "user.rating":
            return ok(self.rating.get(h, []))
        return httpx.Response(404)


def make_world(now: int, seed: int = 5) -> World:
    rng = np.random.default_rng(seed)
    w = World(now=now)
    for i in range(80):
        cid = 2000 + i
        start = now - (400 - 5 * i) * DAY
        w.contests.append(
            {"id": cid, "name": f"Codeforces Round {cid} (Div. 2)", "type": "CF",
             "phase": "FINISHED", "durationSeconds": 7200, "startTimeSeconds": start}
        )  # fmt: skip
        for k, idx in enumerate("ABCDEF"):
            w.problems.append(
                {"contestId": cid, "index": idx, "name": f"P{cid}{idx}", "type": "PROGRAMMING",
                 "rating": 800 + 300 * k + 100 * (i % 3), "tags": list(TAG_SETS[(i + k) % 6])}
            )  # fmt: skip
    by_contest = {c["id"]: [p for p in w.problems if p["contestId"] == c["id"]] for c in w.contests}

    # alice: rated ~1700, takes part in every 4th round, practises a lot (weak at dp).
    w.users["alice"] = {"handle": "alice", "rating": 1700, "maxRating": 1750, "rank": "expert"}
    shown = 0
    for n, c in enumerate(w.contests[::4][:15]):
        t0 = c["startTimeSeconds"]
        for k, p in enumerate(by_contest[c["id"]][:4]):
            w.sub("alice", p, t0 + 600 * (k + 1), "CONTESTANT", "OK" if k < 3 else "WRONG_ANSWER")
        new = shown + (500 if n == 0 else int(rng.integers(-30, 60)))
        w.rating.setdefault("alice", []).append(
            {"contestId": c["id"], "contestName": c["name"], "handle": "alice", "rank": 100,
             "ratingUpdateTimeSeconds": t0 + 4 * 3600, "oldRating": shown, "newRating": new}
        )  # fmt: skip
        shown = new
    for t in np.sort(rng.uniform(now - 380 * DAY, now - 4 * DAY, 160)).astype(int):
        open_ = [c for c in w.contests if c["startTimeSeconds"] + 7200 < t]
        c = open_[int(rng.integers(len(open_)))]
        p = by_contest[c["id"]][int(rng.integers(1, 5))]
        weak = "dp" in p["tags"]
        w.sub(
            "alice", p, int(t), "PRACTICE", "WRONG_ANSWER" if weak or rng.random() < 0.2 else "OK"
        )
        if not weak and rng.random() < 0.8:
            w.sub("alice", p, int(t) + 300, "PRACTICE", "OK")
    # newbie: a handful of submissions (cold start).
    w.users["newbie"] = {"handle": "newbie", "rank": "newbie"}
    for k in range(5):
        w.sub("newbie", by_contest[2070][k % 2], now - (10 - k) * DAY, "PRACTICE", "OK")
    return w


async def seed_catalog(sessions: SessionFactory, w: World) -> None:
    async with sessions.begin() as s:
        await upsert_contests(
            s,
            [
                ContestRow(c["id"], c["name"], "div2", c["phase"],
                           datetime.fromtimestamp(c["startTimeSeconds"], UTC), 7200)
                for c in w.contests
            ],
        )  # fmt: skip
        await upsert_problemset(
            s,
            [
                ProblemRow(p["contestId"], p["index"], p["name"], p["rating"], 10, tuple(p["tags"]))
                for p in w.problems
            ],
        )


@dataclass
class Env:
    client: httpx.AsyncClient
    app: FastAPI
    world: World
    clock: Clock
    sessions: SessionFactory

    @property
    def recommender(self) -> RecommenderService:
        svc: RecommenderService = self.app.state.recommender
        return svc

    async def sync(self, handle: str = "alice") -> httpx.Response:
        return await self.client.post(f"/api/v1/handles/{handle}/sync")

    async def recs(self, handle: str = "alice", strategy: str = "ltr") -> httpx.Response:
        return await self.client.get(
            f"/api/v1/handles/{handle}/recommendations", params={"strategy": strategy}
        )


@pytest.fixture
async def env(
    db_settings: Settings,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    fast_gateway_factory: Callable[[], CodeforcesGateway],
) -> AsyncIterator[Env]:
    clock = Clock()
    world = make_world(int(clock.now.timestamp()))
    cf_mock.route().mock(side_effect=world.handle)
    await seed_catalog(db_sessions, world)
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        gateway = fast_gateway_factory()
        rec = RecommenderService(app.state.db_sessions, app.state.model, clock=clock)
        app.state.recommender = rec
        app.state.sync = HandleSyncService(
            app.state.db_sessions, gateway, policy=SyncPolicy(), clock=clock,
            on_synced=rec.on_synced,
        )  # fmt: skip
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield Env(client, app, world, clock, db_sessions)
        await gateway.aclose()


def solved_keys(world: World, handle: str) -> set[tuple[int, str]]:
    return {
        (s["problem"]["contestId"], s["problem"]["index"])
        for s in world.status.get(handle, [])
        if s["verdict"] == "OK"
    }


# ----------------------------------------------------------------------------- endpoints
async def test_ltr_recommendations_with_reasons_and_caching(env: Env) -> None:
    assert (await env.sync()).status_code == 200
    r = await env.recs()
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["strategy"], body["requested_strategy"], body["fallback_reason"]) == (
        "ltr", "ltr", None
    )  # fmt: skip
    assert body["cached"] is False
    health = (await env.client.get("/api/v1/health")).json()
    assert body["model_version"] == health["model_version"]
    items = body["items"]
    assert [it["rank"] for it in items] == list(range(1, 11))
    scores = [it["score"] for it in items]
    assert scores == sorted(scores, reverse=True)
    solved = solved_keys(env.world, "alice")
    for it in items:
        assert (it["contest_id"], it["index"]) not in solved  # never recommend solved problems
        assert (
            it["url"] == f"https://codeforces.com/contest/{it['contest_id']}/problem/{it['index']}"
        )
        kinds = [x["kind"] for x in it["reasons"]]
        assert 1 <= len(kinds) <= 4 and kinds[-1] == "solve_chance"
        assert 0 < it["est_solve_chance"] < 1
        assert all("score" not in x["text"].lower() for x in it["reasons"])
        assert it["is_upsolve"] == ("upsolve" in kinds)
    every_kind = {x["kind"] for it in items for x in it["reasons"]}
    assert every_kind & {"upsolve", "weak_tag", "recent_contest", "retry", "stale_tag",
                         "stretch", "consolidate", "level"}  # fmt: skip
    assert all(len(it["reasons"]) >= 2 for it in items)  # never just the solve chance

    again = (await env.recs()).json()
    assert again["cached"] is True
    assert [i["contest_id"] * 10 + ord(i["index"]) for i in again["items"]] == [
        i["contest_id"] * 10 + ord(i["index"]) for i in items
    ]
    base = (await env.recs(strategy="baseline")).json()
    assert (base["strategy"], base["fallback_reason"], base["cached"]) == ("baseline", None, False)
    assert len(base["items"]) == 10


async def test_weak_tag_reason_names_theta_and_sigma(env: Env) -> None:
    await env.sync()
    base = (await env.recs(strategy="baseline")).json()  # B2 favours weak tags
    weak = [x for it in base["items"] for x in it["reasons"] if x["kind"] == "weak_tag"]
    assert weak, "alice fails every dp problem: dp must show up as a weak tag"
    w = weak[0]
    assert w["data"]["tag"] == "dp"
    assert w["data"]["theta"] < w["data"]["theta_global"] - 50
    d = w["data"]
    assert f"θ {d['theta']:.0f}, {d['deficit']:.0f} ± {d['deficit_sigma']:.0f} below" in w["text"]


async def test_skills(env: Env) -> None:
    await env.sync()
    r = await env.client.get("/api/v1/handles/ALICE/skills")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["handle"] == "alice" and body["rating"] == 1700
    tags = body["tags"]
    assert {t["tag"] for t in tags} == set(TAGS)
    assert [t["delta"] for t in tags] == sorted(t["delta"] for t in tags)
    dp = next(t for t in tags if t["tag"] == "dp")
    assert dp["n_obs"] > 10 and dp["delta"] < -50 and dp["sigma"] > 0
    assert dp["delta_sigma"] > 0 and dp["delta"] < -dp["delta_sigma"]
    assert body["global_skill"]["delta_sigma"] == 0
    assert tags[0]["tag"] == "dp"  # the weakest
    assert body["global_skill"]["delta"] == 0
    assert datetime.fromisoformat(body["computed_at"]) == env.clock.now  # refit on sync


async def test_heatmap_expected_rates_show_the_weak_tag(env: Env) -> None:
    await env.sync()
    env.app.state.analytics = AnalyticsService(
        env.sessions, clock=env.clock, expected=env.recommender.expected_rates
    )
    r = await env.client.get("/api/v1/handles/alice/analytics/tags", params={"band": 300})
    assert r.status_code == 200, r.text
    body = r.json()
    cells = [c for row in body["tags"] for c in row["cells"]] + body["bands"]
    assert cells and all(0 < c["expected_rate"] < 1 for c in cells)  # all problems are rated
    rows = {t["tag"]: t for t in body["tags"]}
    gap = {tag: rows[tag]["solve_rate"] - rows[tag]["expected_rate"] for tag in rows}
    # alice fails every dp practice attempt: far below what her overall level implies, and
    # further below than her other tags.
    assert gap["dp"] < -0.1
    assert gap["dp"] < min(g for tag, g in gap.items() if tag != "dp")


async def test_expected_rates_match_a_direct_computation(env: Env) -> None:
    await env.sync()
    async with env.sessions() as s:
        row = await get_handle(s, "alice")
        assert row is not None
        history = await load_user_history(s, row.id)
    rates = await env.recommender.expected_rates(row.id, 500)
    view = await env.recommender.catalog()
    state = build_user_state(
        history.submissions,
        history.rating_changes,
        view.catalog,
        as_of=int(env.clock.now.timestamp()),
        params=env.recommender.model.bundle.skill,
    )
    obs = build_observations(state.attempts, view.catalog, state.history, as_of=state.as_of)
    p = expected_solve(state.skill, obs)
    band = np.floor(obs.difficulty / 500) * 500
    j = TAGS.index("greedy")
    sel = obs.tags[:, j] & (band == 1000)
    assert sel.any()
    assert rates.cells[("greedy", 1000)] == pytest.approx(float(p[sel].mean()))
    assert rates.cells[(None, 1000)] == pytest.approx(float(p[band == 1000].mean()))
    assert rates.rows["greedy"] == pytest.approx(float(p[obs.tags[:, j]].mean()))
    assert expected_tag_band(state, view.catalog, 500) == rates


async def test_gate_failed_serves_b2(env: Env) -> None:
    await env.sync()
    m = env.recommender.model
    failed = dataclasses.replace(
        m,
        booster=None,
        bundle=dataclasses.replace(m.bundle, metadata={**m.bundle.metadata, "gate_passed": False}),
    )
    env.recommender.model = failed
    body = (await env.recs(strategy="ltr")).json()
    assert (body["requested_strategy"], body["strategy"], body["fallback_reason"]) == (
        "ltr", "baseline", "gate_failed"
    )  # fmt: skip
    assert len(body["items"]) == 10
    card = (await env.client.get("/api/v1/model")).json()
    assert card["gate_passed"] is False and card["default_strategy"] == "baseline"


async def test_cold_start_handle_gets_b2(env: Env) -> None:
    assert (await env.sync("newbie")).status_code == 200
    body = (await env.recs("newbie", "ltr")).json()
    assert (body["strategy"], body["fallback_reason"]) == ("baseline", "cold_start")
    again = (await env.recs("newbie", "ltr")).json()
    assert again["cached"] is True and again["fallback_reason"] == "cold_start"
    base = (await env.recs("newbie", "baseline")).json()
    assert (base["strategy"], base["fallback_reason"], base["cached"]) == ("baseline", None, True)


async def test_sync_supersedes_lists_marks_solved_and_hit_rate(env: Env) -> None:
    await env.sync()
    first = (await env.recs()).json()
    top = first["items"][0]
    # Next day alice solves the top recommendation and syncs again.
    env.clock.now += timedelta(days=1)
    p = next(
        x for x in env.world.problems
        if (x["contestId"], x["index"]) == (top["contest_id"], top["index"])
    )  # fmt: skip
    env.world.sub("alice", p, int(env.clock.now.timestamp()) - 60, "PRACTICE", "OK")
    assert (await env.sync()).json()["new_submissions"] == 1

    async with env.sessions() as s:
        lists = list(await s.scalars(select(RecommendationList)))
        items = list(
            await s.scalars(select(RecommendationItem).where(RecommendationItem.rank == 1))
        )
        skills = list(await s.scalars(select(SkillEstimate)))
    assert len(lists) == 1
    assert items[0].solved_at is not None
    assert {sk.computed_at for sk in skills} == {env.clock.now}  # refit after the sync

    # The superseding happens for *today's* lists: generate one today, sync, regenerate.
    today = (await env.recs()).json()
    assert today["cached"] is False and today["for_date"] != first["for_date"]
    env.clock.now += timedelta(minutes=10)
    await env.sync()
    regenerated = (await env.recs()).json()
    assert regenerated["cached"] is False
    assert all(
        (i["contest_id"], i["index"]) != (top["contest_id"], top["index"])
        for i in regenerated["items"]
    )
    async with env.sessions() as s:
        states = [(x.for_date, x.superseded_at is not None) for x in await s.scalars(
            select(RecommendationList).order_by(RecommendationList.id))]  # fmt: skip
    assert [sup for _, sup in states] == [False, True, False]

    # A week later the first list is old enough for the online hit rate.
    env.clock.now += timedelta(days=7)
    card = (await env.client.get("/api/v1/model")).json()
    ltr = next(o for o in card["online"] if o["strategy"] == "ltr")
    assert ltr["hits"] >= 1 and ltr["items"] >= 10 and 0 < ltr["hit_rate"] <= 1


async def test_model_card(env: Env) -> None:
    r = await env.client.get("/api/v1/model")
    assert r.status_code == 200, r.text
    card = r.json()
    assert card["gate_passed"] is True and card["default_strategy"] == "ltr"
    assert set(card["splits"]) == {"train", "validation", "test"}
    assert set(card["test_metrics"]) == {"all", "with_positive"}
    assert {"B1", "B2", "B3", "LTR"} <= set(card["test_metrics"]["all"]["methods"])
    assert card["headline_pair"] == "LTR-B3"
    assert card["gate"]["difference"]["lo"] > 0
    assert card["online"] == []


async def test_errors(env: Env) -> None:
    r = await env.recs("nobody")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_synced"
    r = await env.client.get("/api/v1/handles/nobody/skills")
    assert r.status_code == 404
    await env.sync()
    r = await env.recs(strategy="magic")
    assert r.status_code == 422


# ----------------------------------------------------------------------------- fail fast
def test_tampered_bundle_fails_fast(tmp_path: Path) -> None:
    bad = tmp_path / "models"
    shutil.copytree(DEFAULT_MODEL_DIR, bad)
    load_model(bad)  # an intact copy loads
    with (bad / "skill.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ModelLoadError, match="sha256"):
        load_model(bad)


async def test_app_refuses_to_start_with_a_bad_bundle(settings: Settings, tmp_path: Path) -> None:
    bad = tmp_path / "models"
    shutil.copytree(DEFAULT_MODEL_DIR, bad)
    (bad / "feature_spec.json").write_text('{"version": 1, "features": []}')
    app = create_app(settings.model_copy(update={"model_dir": bad}))
    with pytest.raises(ModelLoadError):
        async with app.router.lifespan_context(app):
            pass
