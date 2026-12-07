"""Small synthetic snapshots for tests and smoke runs (never real Codeforces data).

``synthetic`` simulates users whose attempts follow the skill model itself (a rating plus a
strong per-user ``dp`` offset), so evaluation code has a known signal to find;
``write_snapshot`` writes the tables in the snapshot layout ``load.py`` reads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cpcoach_core.skill import K, sigmoid

from .snapshot import SCHEMAS

DAY = 86_400
C = 1_796_578_818  # crawl date of the synthetic world: 2026-12-06T17:40:18Z
TAG_SETS = (["dp"], ["greedy"], ["math", "greedy"], ["graphs"], ["dp", "math"])


def synthetic(n_users: int = 16, seed: int = 0) -> dict[str, pl.DataFrame]:
    """Users whose solves follow the skill model (rating + per-tag offsets)."""
    rng = np.random.default_rng(seed)
    contests = [
        {
            "id": cid,
            "name": f"Codeforces Round {cid} (Div. 2)",
            "type": "CF",
            "phase": "FINISHED",
            "frozen": False,
            "duration_s": 7200,
            "start_time": C - (400 - cid) * 3 * DAY,
            "rating_changes_rows": None,
        }
        for cid in range(1, 121)
    ]
    problems: list[dict[str, Any]] = []
    for cid in range(1, 121):
        for k, idx in enumerate("ABCDE"):
            problems.append(
                {
                    "problem_key": f"{cid}{idx}",
                    "contest_id": cid,
                    "problemset_name": None,
                    "index": idx,
                    "name": f"P{cid}{idx}",
                    "type": "PROGRAMMING",
                    "points": None,
                    "rating": 800 + 300 * k + 100 * (cid % 3),
                    "tags": TAG_SETS[(cid + k) % len(TAG_SETS)],
                    "solved_count": 10,
                    "in_problemset": True,
                }
            )
    by_key = {str(p["problem_key"]): p for p in problems}
    keys = sorted(by_key)
    users: list[dict[str, Any]] = []
    subs: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    sid = 1
    for u in range(n_users):
        handle = f"user{u:02d}"
        rating = float(rng.uniform(1000, 2200))
        dp_offset = float(rng.choice([-400.0, 400.0]))  # a strong, real tag effect
        users.append(
            {
                "handle": handle,
                "band": "x",
                "rating": int(rating),
                "max_rating": int(rating),
                "rank": "x",
                "last_online_at": C,
                "registered_at": C - 2000 * DAY,
                "has_submissions": True,
                "n_submissions": 0,
            }
        )
        for j, t in enumerate(range(C - 900 * DAY, C - 20 * DAY, 60 * DAY)):
            changes.append(
                {
                    "contest_id": 1 + j,
                    "handle": handle,
                    "rank": 1,
                    "old_rating": 1500,
                    "new_rating": int(rating),
                    "rated_at": t,
                }
            )
        for t in np.sort(rng.uniform(C - 500 * DAY, C - DAY, 150)).astype(int):
            key = keys[int(rng.integers(len(keys)))]
            p = by_key[key]
            offset = dp_offset if "dp" in p["tags"] else 0.0
            solved = rng.random() < float(
                sigmoid(np.array([K * (rating + offset - p["rating"]) + 1.5]))[0]
            )
            for v in (["WRONG_ANSWER"] if rng.random() < 0.3 else []) + (
                ["OK"] if solved else ["WRONG_ANSWER"]
            ):
                subs.append(
                    {
                        "handle": handle,
                        "id": sid,
                        "contest_id": p["contest_id"],
                        "problem_key": key,
                        "problem_contest_id": p["contest_id"],
                        "problem_index": p["index"],
                        "problem_rating": p["rating"],
                        "created_at": int(t) + sid % 50,
                        "relative_time_s": None,
                        "participant_type": "PRACTICE",
                        "is_team": False,
                        "ghost": False,
                        "verdict": v,
                        "testset": "TESTS",
                        "passed_test_count": 1,
                        "language": "C++",
                    }
                )
                sid += 1
    return {
        "users": pl.DataFrame(users, schema=SCHEMAS["users"]),
        "submissions": pl.DataFrame(subs, schema=SCHEMAS["submissions"]),
        "contests": pl.DataFrame(contests, schema=SCHEMAS["contests"]),
        "rating_changes": pl.DataFrame(changes, schema=SCHEMAS["rating_changes"]),
        "problems": pl.DataFrame(problems, schema=SCHEMAS["problems"]),
    }


def write_snapshot(path: Path, tables: dict[str, pl.DataFrame]) -> Path:
    path.mkdir(parents=True)
    for name, df in tables.items():
        df.write_parquet(path / f"{name}.parquet")
    (path / "manifest.json").write_text(
        json.dumps(
            {"version": "synthetic", "crawl_date": "2026-12-06T17:40:18+00:00", "crawl_date_ts": C}
        )
    )
    return path


# --------------------------------------------------------------------------- raw crawl fixture
def synthetic_raw_crawl(raw: Path, n_users: int = 30, seed: int = 0) -> Path:
    """A small synthetic Codeforces world written as **raw crawl files** (the crawler's format:
    one gzip member per JSON line + ``sample.json`` + ``manifest.json``), for the end-to-end
    pipeline smoke test (raw -> ``build_snapshot`` -> queries -> train -> eval -> export).

    Users take part in rated rounds (contest submissions + rating changes), then practise:
    mostly recent rounds near their rating, upsolves of rounds they took part in, with solves
    drawn from the skill model, so the ranking task has real (recency and difficulty) signal.
    """
    import gzip
    from datetime import UTC, datetime

    rng = np.random.default_rng(seed)
    n_contests = 120
    contests: list[dict[str, Any]] = [
        {
            "id": 1000 + i,
            "name": f"Codeforces Round {1000 + i} (Div. {1 + i % 3})",
            "type": "CF",
            "phase": "FINISHED",
            "frozen": False,
            "durationSeconds": 7200,
            "startTimeSeconds": C - (n_contests - i) * 6 * DAY,
        }
        for i in range(n_contests)
    ]
    tags = (["dp"], ["greedy"], ["math", "greedy"], ["graphs"], ["dp", "math"], ["strings"])
    problems: list[dict[str, Any]] = [
        {
            "contestId": c["id"],
            "index": idx,
            "name": f"P{c['id']}{idx}",
            "type": "PROGRAMMING",
            "rating": 800 + 300 * k + 100 * (c["id"] % 3),
            "tags": tags[(c["id"] + k) % len(tags)],
        }
        for c in contests
        for k, idx in enumerate("ABCDEF")
    ]
    by_contest = {c["id"]: [p for p in problems if p["contestId"] == c["id"]] for c in contests}
    starts = np.array([c["startTimeSeconds"] for c in contests], dtype=np.float64)

    users: list[dict[str, Any]] = []
    sample: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    changes: dict[int, list[dict[str, Any]]] = {}
    sid = 1
    for u in range(n_users):
        handle = f"syn{u:03d}"
        rating = float(rng.uniform(900, 2300))
        dp_offset = float(rng.choice([-300.0, 0.0, 300.0]))
        subs: list[dict[str, Any]] = []

        def add(
            p: dict[str, Any],
            t: int,
            ptype: str,
            verdict: str,
            h: str = handle,
            out: list[dict[str, Any]] = subs,
        ) -> None:
            nonlocal sid
            out.append(
                {
                    "id": sid,
                    "contestId": p["contestId"],
                    "creationTimeSeconds": int(t),
                    "relativeTimeSeconds": 2147483647,
                    "problem": p,
                    "author": {"members": [{"handle": h}], "participantType": ptype,
                               "ghost": False},
                    "programmingLanguage": "C++20",
                    "verdict": verdict,
                    "testset": "TESTS",
                    "passedTestCount": 1,
                }
            )  # fmt: skip
            sid += 1

        def p_solve(
            p: dict[str, Any], bias: float, r: float = rating, dp: float = dp_offset
        ) -> float:
            off = dp if "dp" in p["tags"] else 0.0
            return float(sigmoid(np.array([K * (r + off - p["rating"]) + bias]))[0])

        shown = 1500
        took_part: list[int] = []
        for i, c in enumerate(contests):
            if i % 8 != u % 8:
                continue
            t0 = c["startTimeSeconds"]
            took_part.append(c["id"])
            for k, p in enumerate(by_contest[c["id"]]):
                if rng.random() < p_solve(p, 0.5):
                    add(p, t0 + 600 * (k + 1), "CONTESTANT", "OK")
                elif k < 4:
                    add(p, t0 + 600 * (k + 1), "CONTESTANT", "WRONG_ANSWER")
            new = int(shown + rng.integers(-40, 60))
            changes.setdefault(c["id"], []).append(
                {"contestId": c["id"], "contestName": c["name"], "handle": handle,
                 "rank": 1 + u, "ratingUpdateTimeSeconds": t0 + 4 * 3600,
                 "oldRating": shown, "newRating": new}
            )  # fmt: skip
            shown = new
        for t in np.sort(rng.uniform(C - 700 * DAY, C - DAY, 420)):
            open_ = np.flatnonzero(starts + 7200 < t)
            if len(open_) == 0:
                continue
            ups = [i for i in open_ if contests[i]["id"] in took_part]
            if ups and rng.random() < 0.15:
                ci = int(rng.choice(ups))
            else:  # recent rounds are much more likely to be practised
                w = np.exp(-(t - starts[open_]) / (45 * DAY))
                ci = int(rng.choice(open_, p=w / w.sum()))
            cands = by_contest[contests[ci]["id"]]
            near = np.exp(-(((np.array([p["rating"] for p in cands]) - rating - 50) / 250) ** 2))
            p = cands[int(rng.choice(len(cands), p=near / near.sum()))]
            if rng.random() < 0.25:
                add(p, int(t), "PRACTICE", "WRONG_ANSWER")
            if rng.random() < p_solve(p, 1.5):
                add(p, int(t) + 120, "PRACTICE", "OK")
        users.append(
            {"handle": handle, "rating": shown, "maxRating": shown, "rank": "x",
             "lastOnlineTimeSeconds": C - DAY, "registrationTimeSeconds": C - 2000 * DAY}
        )  # fmt: skip
        sample.append({"handle": handle, "band": "x"})
        subs.sort(key=lambda s: -s["id"])  # user.status is newest first
        statuses.append({"method": "user.status", "key": handle, "result": subs})

    records: dict[str, list[dict[str, Any]]] = {
        "rated_list": [{"method": "user.ratedList", "key": None, "result": users}],
        "contest_list": [{"method": "contest.list", "key": None, "result": contests}],
        "rating_changes": [
            {"method": "contest.ratingChanges", "key": str(cid), "result": rows}
            for cid, rows in sorted(changes.items())
        ],
        "user_status": statuses,
        "problemset": [
            {
                "method": "problemset.problems",
                "key": None,
                "result": {"problems": problems, "problemStatistics": []},
            }
        ],
    }
    raw.mkdir(parents=True)
    sizes = {}
    for name, recs in records.items():
        path = raw / f"{name}.jsonl.gz"
        with path.open("wb") as f:
            for rec in recs:
                line = json.dumps({"fetched_at": C, "params": {}, **rec}) + "\n"
                f.write(gzip.compress(line.encode()))
        sizes[path.name] = path.stat().st_size
    (raw / "sample.json").write_text(json.dumps({"seed": seed, "users": sample}))
    (raw / "manifest.json").write_text(
        json.dumps(
            {
                "crawl_date": datetime.fromtimestamp(C, UTC).isoformat(),
                "crawl_finished_at": datetime.fromtimestamp(C + 3600, UTC).isoformat(),
                "status": "complete",
                "limit": None,
                "items": {},
                "sample": {"seed": seed},
                "files": sizes,
            }
        )
    )
    return raw
