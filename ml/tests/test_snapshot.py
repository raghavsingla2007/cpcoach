"""Snapshot build + validation on tiny hand-made raw crawls (never the real data)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from typer.testing import CliRunner

from cpcoach_cf_client import CodeforcesClient
from cpcoach_ml.cli import app
from cpcoach_ml.crawl.config import CrawlConfig
from cpcoach_ml.crawl.crawler import Crawler
from cpcoach_ml.dataset import SnapshotError, build_snapshot, latest_snapshot
from cpcoach_ml.dataset.snapshot import TABLES, problem_key

C = 1_790_000_000
DAY = 86_400


def _sub(
    sid: int,
    handle: str,
    *,
    cid: int | None = 101,
    index: str = "A",
    ptype: str = "PRACTICE",
    verdict: str | None = "OK",
    created: int = C - 5 * DAY,
    team: bool = False,
    problemset_name: str | None = None,
) -> dict[str, Any]:
    problem: dict[str, Any] = {"index": index, "name": f"P{index}", "type": "PROGRAMMING"}
    if cid is not None:
        problem |= {"contestId": cid, "rating": 1200, "tags": ["math", "dp"]}
    if problemset_name:
        problem["problemsetName"] = problemset_name
    author: dict[str, Any] = {
        "members": [{"handle": handle}],
        "participantType": ptype,
        "ghost": False,
    }
    if team:
        author |= {"teamId": 77, "teamName": "t"}
    sub: dict[str, Any] = {
        "id": sid,
        "creationTimeSeconds": created,
        "relativeTimeSeconds": 600,
        "problem": problem,
        "author": author,
        "programmingLanguage": "C++20",
        "passedTestCount": 5,
        "testset": "TESTS",
    }
    if cid is not None:
        sub["contestId"] = cid
    if verdict is not None:
        sub["verdict"] = verdict
    return sub


def _write_raw(raw: Path, records: dict[str, list[dict[str, Any]]], **manifest: Any) -> None:
    """Write raw files the way RawStore does (one gzip member per JSON line) + manifest."""
    raw.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, recs in records.items():
        path = raw / f"{name}.jsonl.gz"
        with path.open("wb") as f:
            for rec in recs:
                line = json.dumps({"fetched_at": C, "params": {}, **rec}) + "\n"
                f.write(gzip.compress(line.encode()))
        sizes[path.name] = path.stat().st_size
    data = {
        "crawl_date": "2026-09-21T14:13:20+00:00",  # == C
        "crawl_finished_at": "2026-09-21T20:00:00+00:00",
        "status": "complete",
        "limit": None,
        "items": {},
        "sample": {"seed": 7},
        "files": sizes,
    } | manifest
    (raw / "manifest.json").write_text(json.dumps(data))


def _world(raw: Path, **manifest: Any) -> None:
    users = [
        {"handle": "alice", "rating": 1500, "maxRating": 1600, "rank": "specialist",
         "firstName": "Alice", "country": "X", "lastOnlineTimeSeconds": C - DAY,
         "registrationTimeSeconds": C - 900 * DAY},
        {"handle": "bob", "rating": 1300, "maxRating": 1350, "rank": "pupil"},
        {"handle": "carol", "rating": 2000},  # rated but not sampled
    ]  # fmt: skip
    sample = {
        "seed": 7,
        "users": [{"handle": "alice", "band": "mid"}, {"handle": "bob", "band": "low"}],
    }
    (raw).mkdir(parents=True, exist_ok=True)
    (raw / "sample.json").write_text(json.dumps(sample))
    contests = [
        {"id": 101, "name": "Round 101 (Div. 2)", "type": "CF", "phase": "FINISHED",
         "durationSeconds": 7200, "startTimeSeconds": C - 30 * DAY},
        {"id": 102, "name": "Round 102", "type": "CF", "phase": "FINISHED",
         "durationSeconds": 7200, "startTimeSeconds": C - 20 * DAY},
        {"id": 103, "name": "Round 103", "type": "ICPC", "phase": "BEFORE",
         "durationSeconds": 7200, "startTimeSeconds": C + DAY},
    ]  # fmt: skip
    changes = [
        {"contestId": 101, "contestName": "Round 101", "handle": h, "rank": i + 1,
         "ratingUpdateTimeSeconds": C - 29 * DAY, "oldRating": 1400, "newRating": 1450 - i}
        for i, h in enumerate(["alice", "bob", "carol"])
    ]  # fmt: skip
    problemset = {
        "problems": [
            {"contestId": 101, "index": "A", "name": "PA", "type": "PROGRAMMING",
             "rating": 1200, "tags": ["math", "dp"]},
            {"contestId": 101, "index": "B1", "name": "PB1", "type": "PROGRAMMING",
             "points": 1000.0, "tags": []},
        ],
        "problemStatistics": [{"contestId": 101, "index": "A", "solvedCount": 999}],
    }  # fmt: skip
    _write_raw(
        raw,
        {
            "rated_list": [{"method": "user.ratedList", "key": None, "result": users}],
            "contest_list": [{"method": "contest.list", "key": None, "result": contests}],
            "rating_changes": [
                {"method": "contest.ratingChanges", "key": "101", "result": changes},
                {"method": "contest.ratingChanges", "key": "102", "result": []},
            ],
            "user_status": [
                {
                    "method": "user.status",
                    "key": "alice",
                    "result": [
                        _sub(3, "alice", verdict="WRONG_ANSWER", created=C - 6 * DAY),
                        _sub(4, "alice", ptype="CONTESTANT"),
                        _sub(5, "alice", cid=None, index="100", problemset_name="acmsguru"),
                        _sub(6, "alice", cid=105316, index="C"),  # gym: not in problemset
                        _sub(7, "alice", verdict=None),  # still in queue
                        _sub(9, "alice", team=True),
                    ],
                },
                # Team submission 9 also appears in bob's history: kept once per handle.
                {"method": "user.status", "key": "bob", "result": [_sub(9, "bob", team=True)]},
            ],
            "problemset": [{"method": "problemset.problems", "key": None, "result": problemset}],
        },
        **manifest,
    )


def _read(path: Path, table: str) -> pl.DataFrame:
    return pl.read_parquet(path / f"{table}.parquet")


def test_problem_key() -> None:
    assert problem_key(1234, None, "A") == "1234A"
    assert problem_key(1234, None, "B1") == "1234B1"
    assert problem_key(None, "acmsguru", "100") == "acmsguru/100"


def test_build_snapshot_tables_and_manifest(tmp_path: Path) -> None:
    raw, snaps = tmp_path / "raw", tmp_path / "snaps"
    _world(raw)
    result = build_snapshot(raw, snaps)

    assert result.created
    assert latest_snapshot(snaps) == result.path == snaps / result.version
    assert result.version.startswith("20260921T141320Z-")
    m = json.loads((result.path / "manifest.json").read_text())
    assert m == result.manifest
    assert m["crawl_date_ts"] == C
    assert m["tables"]["users"]["rows"] == 2
    assert {t: m["tables"][t]["rows"] for t in TABLES} == {
        "users": 2,
        "submissions": 7,
        "contests": 3,
        "rating_changes": 3,
        "problems": 4,  # 101A, 101B1 (problemset) + acmsguru/100, 105316C (seen only)
    }
    assert set(m["source"]["files"]) == {
        "rated_list.jsonl.gz",
        "contest_list.jsonl.gz",
        "rating_changes.jsonl.gz",
        "user_status.jsonl.gz",
        "problemset.jsonl.gz",
    }
    assert all(len(f["sha256"]) == 64 for f in m["source"]["files"].values())
    counts = m["validation"]["counts"]
    assert counts["submissions_gym"] == 1
    assert counts["submissions_no_verdict"] == 1
    assert counts["contests_with_rating_changes"] == 1
    assert counts["problems_in_problemset"] == 2

    users = _read(result.path, "users")
    assert users["handle"].to_list() == ["alice", "bob"]  # carol is not sampled
    assert "firstName" not in users.columns and "country" not in users.columns
    alice = users.row(0, named=True)
    assert (alice["band"], alice["rating"], alice["n_submissions"]) == ("mid", 1500, 6)

    subs = _read(result.path, "submissions")
    assert subs.select("handle", "id").rows() == [
        ("alice", 3), ("alice", 4), ("alice", 5), ("alice", 6), ("alice", 7), ("alice", 9),
        ("bob", 9),
    ]  # fmt: skip
    by_id = {r["id"]: r for r in subs.filter(pl.col("handle") == "alice").iter_rows(named=True)}
    assert by_id[5]["problem_key"] == "acmsguru/100" and by_id[5]["contest_id"] is None
    assert by_id[4]["participant_type"] == "CONTESTANT"
    assert by_id[9]["is_team"] and not by_id[3]["is_team"]
    assert by_id[7]["verdict"] is None

    problems = {r["problem_key"]: r for r in _read(result.path, "problems").iter_rows(named=True)}
    assert problems["101A"]["solved_count"] == 999 and problems["101A"]["in_problemset"]
    assert problems["101A"]["tags"] == ["dp", "math"]  # sorted
    assert problems["101B1"]["rating"] is None and problems["101B1"]["points"] == 1000.0
    assert not problems["105316C"]["in_problemset"]

    contests = {r["id"]: r for r in _read(result.path, "contests").iter_rows(named=True)}
    assert contests[101]["rating_changes_rows"] == 3
    assert contests[102]["rating_changes_rows"] == 0  # crawled, unrated
    assert contests[103]["rating_changes_rows"] is None  # never crawled

    # The files are plain Parquet that DuckDB (the other reader) can query.
    con = duckdb.connect()
    n = con.execute(
        f"SELECT count(*) FROM read_parquet('{result.path / 'rating_changes.parquet'}')"
    ).fetchone()
    assert n == (3,)


def test_rebuild_is_deterministic_and_idempotent(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _world(raw)
    first = build_snapshot(raw, tmp_path / "a")
    second = build_snapshot(raw, tmp_path / "b")
    assert first.version == second.version
    for t in TABLES:
        assert first.manifest["tables"][t]["sha256"] == second.manifest["tables"][t]["sha256"]

    again = build_snapshot(raw, tmp_path / "a")
    assert not again.created and again.version == first.version
    assert again.manifest == first.manifest  # existing manifest kept
    forced = build_snapshot(raw, tmp_path / "a", force=True)
    assert forced.created and forced.version == first.version
    assert not [p for p in (tmp_path / "a").iterdir() if p.name.startswith(".")]


def test_incomplete_crawl_is_rejected_unless_allowed(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _world(raw, status="incomplete")
    with pytest.raises(SnapshotError, match="not 'complete'"):
        build_snapshot(raw, tmp_path / "snaps")
    assert not (tmp_path / "snaps" / "LATEST").exists()
    assert build_snapshot(raw, tmp_path / "snaps", allow_incomplete=True).created


def test_truncated_raw_file_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _world(raw)
    path = raw / "user_status.jsonl.gz"
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(SnapshotError, match=r"user_status\.jsonl\.gz"):
        build_snapshot(raw, tmp_path / "snaps")


def test_missing_manifest_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="run the crawl first"):
        build_snapshot(tmp_path / "nothing", tmp_path / "snaps")


def test_submission_after_crawl_fails_validation(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _world(raw, crawl_finished_at="2026-09-01T00:00:00+00:00")  # before the submissions
    with pytest.raises(SnapshotError, match="submissions_after_crawl"):
        build_snapshot(raw, tmp_path / "snaps")
    leftovers = list((tmp_path / "snaps").iterdir())
    assert leftovers == []  # the half-built directory is cleaned up


async def test_crawl_fixtures_to_snapshot_end_to_end(
    config: CrawlConfig, cf_client: CodeforcesClient, tmp_path: Path, now: int
) -> None:
    """Fake-Codeforces crawl -> snapshot: the real crawler's raw format parses end to end."""
    result = await Crawler(config, cf_client, config.out_dir, clock=lambda: float(now)).run()
    assert result.status == "complete"
    snap = build_snapshot(config.out_dir, tmp_path / "snaps")
    counts = snap.manifest["validation"]["counts"]
    assert counts["users"] == counts["users_with_submissions"] == config.sample.size
    assert counts["submissions"] == config.sample.size  # one fake submission per user
    assert counts["contests_with_rating_changes"] == 4  # 101-103, 105 (104 unrated)


def test_cli_dataset(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _world(raw)
    runner = CliRunner()
    args = ["dataset", "--raw-dir", str(raw), "--out-dir", str(tmp_path / "snaps")]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    assert (tmp_path / "snaps" / "LATEST").exists()
    bad = runner.invoke(app, ["dataset", "--raw-dir", str(tmp_path / "x"), "--out-dir", "y"])
    assert bad.exit_code == 1
