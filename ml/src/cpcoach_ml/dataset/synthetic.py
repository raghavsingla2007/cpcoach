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
