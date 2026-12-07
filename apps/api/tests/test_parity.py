"""Train/serve parity golden test (PLAN.md §8): offline (snapshot) vs online (Postgres) inputs.

One synthetic Codeforces world (catalog, a fixture user's submissions and rating history, in
the exact JSON shape Codeforces returns) goes through **both real pipelines**:

* offline: raw crawl files -> ``cpcoach_ml.dataset.build_snapshot`` -> Parquet ->
  ``cpcoach_ml.dataset.load`` (what training reads);
* online: respx-served Codeforces -> catalog refresh + handle sync into Postgres ->
  ``cpcoach_api.repositories.history`` (what serving reads).

The same ``cpcoach_core`` code then builds the user state, candidates and features at several
anchors; everything must be identical (bit-for-bit for the float32 feature matrix).
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import respx

from cpcoach_api.db.session import SessionFactory
from cpcoach_api.repositories import handles as handles_repo
from cpcoach_api.repositories.history import load_problem_records, load_user_history
from cpcoach_api.services.catalog import refresh_catalog
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_api.services.sync import HandleSyncService
from cpcoach_core.candidates import generate_candidates
from cpcoach_core.features import FEATURE_NAMES, build_features
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import TAGS, ProblemCatalog
from cpcoach_core.skill import SkillParams
from cpcoach_core.user_state import build_user_state
from cpcoach_ml.dataset import build_snapshot
from cpcoach_ml.dataset.load import iter_users, load_catalog

C = 1_796_578_818  # crawl date of the synthetic world (2026-12-06T17:40:18Z)
DAY = 86_400
HANDLE = "Parity_User"
GYM = 100_500
PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)
ANCHORS = (C - 420 * DAY, C - 200 * DAY, C - 60 * DAY, C - 15 * DAY, C)
DIVS = ("(Div. 2)", "(Div. 1)", "(Div. 3)", "(Div. 4)", "(Div. 1 + Div. 2)")


# --------------------------------------------------------------------------- the world
def make_world(seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    contests, problems, stats = [], [], []
    for i in range(80):
        cid = 1001 + i
        start = C - (800 - 10 * i) * DAY
        name = (
            f"Educational Codeforces Round {cid} (Rated for Div. 2)"
            if i % 7 == 3
            else f"Codeforces Round {cid} {DIVS[i % len(DIVS)]}"
        )
        contests.append(
            {"id": cid, "name": name, "type": "CF", "phase": "FINISHED", "frozen": False,
             "durationSeconds": 7200, "startTimeSeconds": start}
        )  # fmt: skip
        for k, idx in enumerate(["A", "B", "C", "D1", "D2", "E", "F"]):
            p: dict[str, Any] = {
                "contestId": cid, "index": idx, "name": f"P{cid}{idx}", "type": "PROGRAMMING",
                "tags": sorted(rng.choice(TAGS, size=int(rng.integers(0, 4)), replace=False)),
            }  # fmt: skip
            if not (idx == "F" and i % 5 == 0):  # some problems are unrated
                p["rating"] = int(800 + 300 * k + 100 * int(rng.integers(0, 3)))
            if i % 11 == 0:
                p["tags"] = [*p["tags"], "*special"]
            problems.append(p)
            stats.append(
                {"contestId": cid, "index": idx, "solvedCount": int(rng.integers(0, 9999))}
            )
    by_contest = {c["id"]: [p for p in problems if p["contestId"] == c["id"]] for c in contests}

    subs: list[dict[str, Any]] = []
    sid = 10_000_000

    def add(p: dict[str, Any], t: int, ptype: str, verdict: str | None) -> None:
        nonlocal sid
        sid += int(rng.integers(1, 50))
        s: dict[str, Any] = {
            "id": sid, "contestId": p["contestId"], "creationTimeSeconds": int(t),
            "relativeTimeSeconds": 2147483647, "problem": p,
            "author": {"contestId": p["contestId"], "members": [{"handle": HANDLE}],
                       "participantType": ptype, "ghost": False},
            "programmingLanguage": "C++20", "testset": "TESTS", "passedTestCount": 3,
            "timeConsumedMillis": 15, "memoryConsumedBytes": 0,
        }  # fmt: skip
        if verdict is not None:
            s["verdict"] = verdict
        subs.append(s)

    # Rated contests: every third contest from i = 6 on; a post-2020 new account (old 0).
    rating_changes, shown = [], 0
    rated = [c for i, c in enumerate(contests) if i >= 6 and i % 3 == 0]
    for n, c in enumerate(rated):
        start = c["startTimeSeconds"]
        for k, p in enumerate(by_contest[c["id"]][:5]):
            t = start + 600 * (k + 1)
            if rng.random() < 0.3:
                add(p, t, "CONTESTANT", "WRONG_ANSWER")
            add(p, t + 300, "CONTESTANT", "OK" if k < 3 or rng.random() < 0.3 else "WRONG_ANSWER")
        new = (
            shown + int(rng.integers(-60, 160)) + ([500, 350, 250, 150, 100, 50][n] if n < 6 else 0)
        )
        rating_changes.append(
            {"contestId": c["id"], "contestName": c["name"], "handle": HANDLE, "rank": 100 + n,
             "ratingUpdateTimeSeconds": start + 4 * 3600, "oldRating": shown, "newRating": new}
        )  # fmt: skip
        shown = new
    # Virtual participations and out-of-competition runs.
    for c in contests[5:60:9]:
        add(by_contest[c["id"]][0], c["startTimeSeconds"] + 30 * DAY, "VIRTUAL", "OK")
        add(
            by_contest[c["id"]][1],
            c["startTimeSeconds"] + 30 * DAY + 900,
            "VIRTUAL",
            "TIME_LIMIT_EXCEEDED",
        )
    add(by_contest[1002][0], contests[1]["startTimeSeconds"] + 60, "OUT_OF_COMPETITION", "OK")
    # Practice (incl. upsolves of rated and virtual contests), compile errors, skipped.
    verdicts = ["OK", "OK", "OK", "WRONG_ANSWER", "TIME_LIMIT_EXCEEDED", "COMPILATION_ERROR",
                "SKIPPED", "RUNTIME_ERROR"]  # fmt: skip
    for t in np.sort(rng.uniform(C - 780 * DAY, C - 2 * 3600, 900)):
        c = contests[int(rng.integers(0, len(contests)))]
        if c["startTimeSeconds"] + 7200 > t:
            continue
        p = by_contest[c["id"]][int(rng.integers(0, 7))]
        add(p, int(t), "PRACTICE", verdicts[int(rng.integers(0, len(verdicts)))])
    # A gym problem (not in the catalog, unrated) and one still in queue.
    gym = {"contestId": GYM, "index": "C", "name": "Gym", "type": "PROGRAMMING", "tags": []}
    add(gym, C - 50 * DAY, "PRACTICE", "OK")
    add(by_contest[1070][2], C - 3 * 3600, "PRACTICE", None)

    subs.sort(key=lambda s: s["id"])
    # Other users' first solves (popularity), keyed by problem.
    solves = [
        ((p["contestId"], p["index"]), int(rng.uniform(c["startTimeSeconds"], C)))
        for c in contests
        for p in by_contest[c["id"]]
        for _ in range(int(rng.integers(0, 6)))
    ]
    user = {"handle": HANDLE, "rating": shown, "maxRating": shown, "rank": "expert",
            "lastOnlineTimeSeconds": C - DAY, "registrationTimeSeconds": C - 900 * DAY,
            "contribution": 0, "friendOfCount": 0}  # fmt: skip
    return {
        "contests": contests,
        "problemset": {"problems": problems, "problemStatistics": stats},
        "submissions": subs,  # oldest first
        "rating": rating_changes,
        "user": user,
        "solves": solves,
    }


# --------------------------------------------------------------------------- offline path
def write_raw_crawl(raw: Path, world: dict[str, Any]) -> None:
    """The files the crawler writes (one gzip member per JSON line) + sample + manifest."""
    raw.mkdir(parents=True)
    changes_by_contest: dict[int, list[dict[str, Any]]] = {}
    for rc in world["rating"]:
        changes_by_contest.setdefault(rc["contestId"], []).append(rc)
    records = {
        "rated_list": [{"method": "user.ratedList", "key": None, "result": [world["user"]]}],
        "contest_list": [{"method": "contest.list", "key": None, "result": world["contests"]}],
        "rating_changes": [
            {"method": "contest.ratingChanges", "key": str(cid), "result": rows}
            for cid, rows in changes_by_contest.items()
        ],
        "user_status": [
            {"method": "user.status", "key": HANDLE, "result": world["submissions"][::-1]}
        ],
        "problemset": [
            {"method": "problemset.problems", "key": None, "result": world["problemset"]}
        ],
    }
    sizes = {}
    for name, recs in records.items():
        path = raw / f"{name}.jsonl.gz"
        with path.open("wb") as f:
            for rec in recs:
                line = json.dumps({"fetched_at": C, "params": {}, **rec}) + "\n"
                f.write(gzip.compress(line.encode()))
        sizes[path.name] = path.stat().st_size
    (raw / "sample.json").write_text(
        json.dumps({"seed": 1, "users": [{"handle": HANDLE, "band": "1600-1900"}]})
    )
    (raw / "manifest.json").write_text(
        json.dumps(
            {
                "crawl_date": datetime.fromtimestamp(C, UTC).isoformat(),
                "crawl_finished_at": datetime.fromtimestamp(C + 3600, UTC).isoformat(),
                "status": "complete",
                "limit": None,
                "items": {},
                "sample": {"seed": 1},
                "files": sizes,
            }
        )
    )


# --------------------------------------------------------------------------- online path
def fake_codeforces(world: dict[str, Any]) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        result: Any = {
            "contest.list": world["contests"],
            "problemset.problems": world["problemset"],
            "user.info": [world["user"]],
            "user.status": world["submissions"][::-1],  # newest first
            "user.rating": world["rating"],
        }.get(method)
        if result is None:
            return httpx.Response(404)
        return httpx.Response(200, json={"status": "OK", "result": result})

    return handle


# --------------------------------------------------------------------------- the test
ProblemId = tuple[int, str]  # (contest id, index): comparable across the two key types


def popularity_for(ids: list[ProblemId], world: dict[str, Any]) -> SolveTimes:
    """Other users' solves mapped onto a catalog's rows (``ids[row]``)."""
    row = {pid: r for r, pid in enumerate(ids)}
    return SolveTimes.build(len(ids), [(row[k], t) for k, t in world["solves"]])


async def test_offline_and_online_features_are_identical(
    tmp_path: Path,
    db_sessions: SessionFactory,
    cf_mock: respx.MockRouter,
    fast_gateway_factory: Any,
) -> None:
    world = make_world()

    # ---- offline: raw crawl -> snapshot -> loader
    write_raw_crawl(tmp_path / "raw", world)
    snap = build_snapshot(tmp_path / "raw", tmp_path / "snapshots").path
    off_catalog = load_catalog(snap)
    [off_user] = list(iter_users(snap, [HANDLE]))

    # ---- online: Codeforces (respx) -> catalog refresh + handle sync -> repositories
    cf_mock.route().mock(side_effect=fake_codeforces(world))
    gateway: CodeforcesGateway = fast_gateway_factory()
    try:
        await refresh_catalog(db_sessions, gateway, force=True)
        now = datetime.fromtimestamp(C + DAY, UTC)
        await HandleSyncService(db_sessions, gateway, clock=lambda: now).sync(HANDLE)
    finally:
        await gateway.aclose()
    async with db_sessions() as session:
        handle_row = await handles_repo.get_handle(session, HANDLE)
        assert handle_row is not None
        on_history = await load_user_history(session, handle_row.id)
        on_records = await load_problem_records(session)
    on_catalog = ProblemCatalog.build(on_records)

    # (contest id, index) per catalog row, to compare rows across the two key types.
    on_index = {r.key: r.index for r in on_records}
    off_index = dict(
        pl.read_parquet(snap / "problems.parquet", columns=["problem_key", "index"]).rows()
    )
    off_ids = [
        (int(c), off_index[k])
        for k, c in zip(off_catalog.keys, off_catalog.contest_id, strict=True)
    ]
    on_ids = [
        (int(c), on_index[k]) for k, c in zip(on_catalog.keys, on_catalog.contest_id, strict=True)
    ]

    # ---- the raw inputs agree
    assert len(off_user.submissions) == len(on_history.submissions) == len(world["submissions"])
    assert [s.created_at for s in off_user.submissions] == [
        s.created_at for s in on_history.submissions
    ]
    assert off_user.rating_changes == on_history.rating_changes
    on_rated = ~np.isnan(on_catalog.rating)
    off_rated = ~np.isnan(off_catalog.rating)
    assert [off_ids[r] for r in np.flatnonzero(off_rated)] == [
        on_ids[r] for r in np.flatnonzero(on_rated)
    ]

    off_pop, on_pop = popularity_for(off_ids, world), popularity_for(on_ids, world)
    checked = 0
    for t in ANCHORS:
        off = build_user_state(
            off_user.submissions, off_user.rating_changes, off_catalog, as_of=t, params=PARAMS
        )
        on = build_user_state(
            on_history.submissions, on_history.rating_changes, on_catalog, as_of=t,
            params=PARAMS,
        )  # fmt: skip
        assert off.rating == on.rating and off.rated == on.rated
        assert np.array_equal(off.skill.theta, on.skill.theta)
        assert np.array_equal(off.skill.sigma, on.skill.sigma)
        assert off.skill.as_rows() == on.skill.as_rows()

        off_counts, on_counts = off_pop.counts_at(t), on_pop.counts_at(t)
        oc = generate_candidates(off, off_catalog, off_counts)
        nc = generate_candidates(on, on_catalog, on_counts)
        assert [off_ids[r] for r in oc.rows] == [on_ids[r] for r in nc.rows], t
        assert np.array_equal(oc.is_upsolve, nc.is_upsolve)
        assert len(oc) > 50 and oc.is_upsolve.any()

        xo = build_features(off, off_catalog, oc.rows, off_counts)
        xn = build_features(on, on_catalog, nc.rows, on_counts)
        assert xo.shape == (len(oc), len(FEATURE_NAMES))
        assert np.array_equal(xo, xn, equal_nan=True), _first_diff(xo, xn)
        checked += 1
    assert checked == len(ANCHORS)

    # Serving at T >= C uses popularity frozen at C (problem_stats.npz): same numbers.
    frozen = SolveTimes.frozen(on_pop.counts_at(C), at=C)
    assert np.array_equal(frozen.counts_at(C + 10 * DAY), on_pop.counts_at(C + 10 * DAY))


def _first_diff(a: np.ndarray, b: np.ndarray) -> str:
    bad = np.argwhere(~((a == b) | (np.isnan(a) & np.isnan(b))))
    if not len(bad):
        return "identical"
    i, j = bad[0]
    return f"row {i} feature {FEATURE_NAMES[j]}: {a[i, j]!r} != {b[i, j]!r}"
