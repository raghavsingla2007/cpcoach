"""Versioned Parquet snapshot of the raw crawl (PLAN.md §4, roadmap task 9).

Input: a crawl directory (``ml/data/raw``) with ``*.jsonl.gz`` raw responses, ``sample.json`` and
``manifest.json`` (see ``crawl/rawstore.py``). Output::

    <snapshots_dir>/<version>/
        users.parquet           the sampled users (handle, band, profile as of the crawl)
        submissions.parquet     every submission of every sampled user (one row per handle, id)
        contests.parquet        contest.list (non-gym) + how many rating changes were crawled
        rating_changes.parquet  contest.ratingChanges for every crawled contest (all participants)
        problems.parquet        problemset.problems + solvedCount, plus problems only seen in
                                submissions (``in_problemset = false``), tags as list[str]
        manifest.json           crawl date C, row counts, sha256 per table, raw-file provenance
    <snapshots_dir>/LATEST      name of the newest version

``version`` is ``<C as YYYYMMDDTHHMMSSZ>-<8 hex digest of the table hashes>``, so rebuilding the
same crawl gives the same version and identical files (rows are sorted, writes are
deterministic). Raw files are streamed one record at a time and turned into small typed frames
straight away, which keeps memory bounded on a laptop.

Time columns are Unix seconds (int64, UTC), exactly as Codeforces returns them. Profile fields
in ``users`` (rating, rank) are *as of the crawl*: point-in-time code must not use them for an
anchor T < C (use ``rating_changes`` instead).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ..crawl.crawler import (
    CONTEST_LIST,
    MANIFEST_FILE,
    PROBLEMSET,
    RATED_LIST,
    RATING_CHANGES,
    SAMPLE_FILE,
    USER_STATUS,
)
from ..crawl.rawstore import SUFFIX, iter_records

logger = logging.getLogger(__name__)

SNAPSHOT_FORMAT = 1
LATEST_FILE = "LATEST"
SNAPSHOT_MANIFEST = "manifest.json"
TABLES = ("users", "submissions", "contests", "rating_changes", "problems")


class SnapshotError(RuntimeError):
    """The raw crawl cannot be turned into a valid snapshot."""


# --------------------------------------------------------------------------- schemas
USERS_SCHEMA: dict[str, Any] = {
    "handle": pl.String,
    "band": pl.String,
    "rating": pl.Int32,
    "max_rating": pl.Int32,
    "rank": pl.String,
    "max_rank": pl.String,
    "last_online_at": pl.Int64,
    "registered_at": pl.Int64,
    "has_submissions": pl.Boolean,
    "n_submissions": pl.Int32,
}
SUBMISSIONS_SCHEMA: dict[str, Any] = {
    "handle": pl.String,
    "id": pl.Int64,
    "contest_id": pl.Int32,
    "problem_key": pl.String,
    "problem_contest_id": pl.Int32,
    "problem_index": pl.String,
    "problem_rating": pl.Int32,
    "created_at": pl.Int64,
    "relative_time_s": pl.Int64,
    "participant_type": pl.String,
    "is_team": pl.Boolean,
    "ghost": pl.Boolean,
    "verdict": pl.String,
    "testset": pl.String,
    "passed_test_count": pl.Int32,
    "language": pl.String,
}
CONTESTS_SCHEMA: dict[str, Any] = {
    "id": pl.Int32,
    "name": pl.String,
    "type": pl.String,
    "phase": pl.String,
    "frozen": pl.Boolean,
    "duration_s": pl.Int64,
    "start_time": pl.Int64,
    "rating_changes_rows": pl.Int32,  # null: not crawled / skipped (unrated, unavailable)
}
RATING_CHANGES_SCHEMA: dict[str, Any] = {
    "contest_id": pl.Int32,
    "handle": pl.String,
    "rank": pl.Int32,
    "old_rating": pl.Int32,
    "new_rating": pl.Int32,
    "rated_at": pl.Int64,
}
PROBLEMS_SCHEMA: dict[str, Any] = {
    "problem_key": pl.String,
    "contest_id": pl.Int32,
    "problemset_name": pl.String,
    "index": pl.String,
    "name": pl.String,
    "type": pl.String,
    "points": pl.Float64,
    "rating": pl.Int32,
    "tags": pl.List(pl.String),
    "solved_count": pl.Int32,
    "in_problemset": pl.Boolean,
}
SCHEMAS: dict[str, dict[str, Any]] = {
    "users": USERS_SCHEMA,
    "submissions": SUBMISSIONS_SCHEMA,
    "contests": CONTESTS_SCHEMA,
    "rating_changes": RATING_CHANGES_SCHEMA,
    "problems": PROBLEMS_SCHEMA,
}
SORT_KEYS: dict[str, list[str]] = {
    "users": ["handle"],
    "submissions": ["handle", "id"],
    "contests": ["id"],
    "rating_changes": ["contest_id", "rank", "handle"],
    "problems": ["problem_key"],
}
UNIQUE_KEYS: dict[str, list[str]] = {
    "users": ["handle"],
    "submissions": ["handle", "id"],
    "contests": ["id"],
    "rating_changes": ["contest_id", "handle"],
    "problems": ["problem_key"],
}


def problem_key(contest_id: int | None, problemset_name: str | None, index: str) -> str:
    """Stable problem identifier: ``"1234A"`` (contest problems) or ``"acmsguru/100"``."""
    if contest_id is not None:
        return f"{contest_id}{index}"
    return f"{problemset_name or 'problemset'}/{index}"


@dataclass(frozen=True)
class SnapshotResult:
    version: str
    path: Path
    manifest: dict[str, Any]
    created: bool  # False: an identical snapshot already existed


# --------------------------------------------------------------------------- raw readers
def _records(raw_dir: Path, name: str) -> Iterator[dict[str, Any]]:
    yield from iter_records(raw_dir / f"{name}{SUFFIX}")


def _single_result(raw_dir: Path, name: str) -> Any:
    for record in _records(raw_dir, name):
        return record["result"]
    raise SnapshotError(f"{name}{SUFFIX} has no record")


def _keyed_results(
    raw_dir: Path, name: str, stats: dict[str, int]
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """``(key, result rows)`` per item record; a repeated key keeps the first record."""
    seen: set[str] = set()
    for record in _records(raw_dir, name):
        key = str(record["key"])
        if key in seen:
            stats[f"{name}_duplicate_records"] = stats.get(f"{name}_duplicate_records", 0) + 1
            continue
        seen.add(key)
        result = record["result"]
        yield key, result if isinstance(result, list) else []


def _frame(columns: dict[str, list[Any]], schema: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(columns, schema=schema, strict=False)


def _concat(frames: list[pl.DataFrame], schema: dict[str, Any]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame(schema=schema)
    return pl.concat(frames, how="vertical", rechunk=True)


def _problem_columns() -> dict[str, list[Any]]:
    return {name: [] for name in PROBLEMS_SCHEMA}


def _add_problem(
    cols: dict[str, list[Any]], p: dict[str, Any], solved: int | None, in_problemset: bool
) -> str:
    cid = p.get("contestId")
    index = str(p["index"])
    key = problem_key(cid, p.get("problemsetName"), index)
    cols["problem_key"].append(key)
    cols["contest_id"].append(cid)
    cols["problemset_name"].append(p.get("problemsetName"))
    cols["index"].append(index)
    cols["name"].append(p.get("name"))
    cols["type"].append(p.get("type"))
    cols["points"].append(p.get("points"))
    cols["rating"].append(p.get("rating"))
    cols["tags"].append(sorted(str(t) for t in p.get("tags", [])))
    cols["solved_count"].append(solved)
    cols["in_problemset"].append(in_problemset)
    return key


# --------------------------------------------------------------------------- table builders
def build_submissions(
    raw_dir: Path, stats: dict[str, int]
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Returns (submissions, problems seen in submissions, submissions per handle)."""
    sub_frames: list[pl.DataFrame] = []
    prob_frames: list[pl.DataFrame] = []
    per_handle: dict[str, int] = {}
    for handle, rows in _keyed_results(raw_dir, USER_STATUS, stats):
        cols: dict[str, list[Any]] = {name: [] for name in SUBMISSIONS_SCHEMA}
        pcols = _problem_columns()
        for s in rows:
            p = s["problem"]
            author = s.get("author") or {}
            key = _add_problem(pcols, p, None, in_problemset=False)
            cols["handle"].append(handle)
            cols["id"].append(s["id"])
            cols["contest_id"].append(s.get("contestId"))
            cols["problem_key"].append(key)
            cols["problem_contest_id"].append(p.get("contestId"))
            cols["problem_index"].append(p["index"])
            cols["problem_rating"].append(p.get("rating"))
            cols["created_at"].append(s["creationTimeSeconds"])
            cols["relative_time_s"].append(s.get("relativeTimeSeconds"))
            cols["participant_type"].append(author.get("participantType"))
            cols["is_team"].append(author.get("teamId") is not None)
            cols["ghost"].append(bool(author.get("ghost", False)))
            cols["verdict"].append(s.get("verdict"))
            cols["testset"].append(s.get("testset"))
            cols["passed_test_count"].append(s.get("passedTestCount", 0))
            cols["language"].append(s.get("programmingLanguage"))
        per_handle[handle] = len(rows)
        sub_frames.append(_frame(cols, SUBMISSIONS_SCHEMA))
        prob_frames.append(_frame(pcols, PROBLEMS_SCHEMA).unique("problem_key", keep="first"))
    subs = _concat(sub_frames, SUBMISSIONS_SCHEMA)
    before = subs.height
    subs = subs.unique(UNIQUE_KEYS["submissions"], keep="first", maintain_order=True)
    stats["submissions_duplicate_rows"] = before - subs.height
    seen_problems = _concat(prob_frames, PROBLEMS_SCHEMA)
    return subs, seen_problems, per_handle


def build_problems(raw_dir: Path, seen_in_submissions: pl.DataFrame) -> pl.DataFrame:
    result = _single_result(raw_dir, PROBLEMSET)
    solved = {
        problem_key(s.get("contestId"), s.get("problemsetName"), str(s["index"])): s.get(
            "solvedCount"
        )
        for s in result.get("problemStatistics", [])
    }
    cols = _problem_columns()
    for p in result.get("problems", []):
        key = problem_key(p.get("contestId"), p.get("problemsetName"), str(p["index"]))
        _add_problem(cols, p, solved.get(key), in_problemset=True)
    catalog = _frame(cols, PROBLEMS_SCHEMA).unique("problem_key", keep="first")
    # Problems absent from problemset.problems (e.g. some special rounds) still get a row, with
    # name/rating/tags as seen in the submissions (the first copy read wins).
    extra = seen_in_submissions.unique("problem_key", keep="first").join(
        catalog.select("problem_key"), on="problem_key", how="anti"
    )
    return pl.concat([catalog, extra], how="vertical")


def build_contests(raw_dir: Path, stats: dict[str, int]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Returns (contests, rating_changes)."""
    rc_frames: list[pl.DataFrame] = []
    rows_per_contest: dict[int, int] = {}
    for key, rows in _keyed_results(raw_dir, RATING_CHANGES, stats):
        cols: dict[str, list[Any]] = {name: [] for name in RATING_CHANGES_SCHEMA}
        for r in rows:
            cols["contest_id"].append(r["contestId"])
            cols["handle"].append(r["handle"])
            cols["rank"].append(r["rank"])
            cols["old_rating"].append(r["oldRating"])
            cols["new_rating"].append(r["newRating"])
            cols["rated_at"].append(r["ratingUpdateTimeSeconds"])
        rows_per_contest[int(key)] = len(rows)
        rc_frames.append(_frame(cols, RATING_CHANGES_SCHEMA))
    rating_changes = _concat(rc_frames, RATING_CHANGES_SCHEMA)

    cols = {name: [] for name in CONTESTS_SCHEMA}
    for c in _single_result(raw_dir, CONTEST_LIST):
        cols["id"].append(c["id"])
        cols["name"].append(c.get("name"))
        cols["type"].append(c.get("type"))
        cols["phase"].append(c.get("phase"))
        cols["frozen"].append(bool(c.get("frozen", False)))
        cols["duration_s"].append(c.get("durationSeconds"))
        cols["start_time"].append(c.get("startTimeSeconds"))
        cols["rating_changes_rows"].append(rows_per_contest.get(int(c["id"])))
    contests = _frame(cols, CONTESTS_SCHEMA).unique("id", keep="first")
    return contests, rating_changes


def build_users(raw_dir: Path, per_handle: dict[str, int]) -> pl.DataFrame:
    sample_path = raw_dir / SAMPLE_FILE
    if not sample_path.exists():
        raise SnapshotError(f"{sample_path} is missing")
    sample = json.loads(sample_path.read_text("utf-8"))
    bands = {str(u["handle"]): str(u["band"]) for u in sample["users"]}
    profiles: dict[str, dict[str, Any]] = {}
    for u in _single_result(raw_dir, RATED_LIST):
        h = u.get("handle")
        if h in bands:
            profiles[h] = u  # only the sampled users' profiles are kept (no names/avatars)
    cols: dict[str, list[Any]] = {name: [] for name in USERS_SCHEMA}
    for handle, band in bands.items():
        u = profiles.get(handle, {})
        cols["handle"].append(handle)
        cols["band"].append(band)
        cols["rating"].append(u.get("rating"))
        cols["max_rating"].append(u.get("maxRating"))
        cols["rank"].append(u.get("rank"))
        cols["max_rank"].append(u.get("maxRank"))
        cols["last_online_at"].append(u.get("lastOnlineTimeSeconds"))
        cols["registered_at"].append(u.get("registrationTimeSeconds"))
        cols["has_submissions"].append(handle in per_handle)
        cols["n_submissions"].append(per_handle.get(handle, 0))
    return _frame(cols, USERS_SCHEMA)


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def read_raw_manifest(raw_dir: Path, *, allow_incomplete: bool) -> dict[str, Any]:
    path = raw_dir / MANIFEST_FILE
    if not path.exists():
        raise SnapshotError(f"{path} is missing: run the crawl first")
    manifest: dict[str, Any] = json.loads(path.read_text("utf-8"))
    if manifest.get("status") != "complete" and not allow_incomplete:
        raise SnapshotError(
            f"crawl status is {manifest.get('status')!r}, not 'complete' "
            "(rerun the crawl, or pass --allow-incomplete)"
        )
    # Integrity: each raw file must have exactly the size the crawl committed.
    for fname, size in manifest.get("files", {}).items():
        actual = (raw_dir / fname).stat().st_size if (raw_dir / fname).exists() else -1
        if actual != size:
            raise SnapshotError(f"{fname}: {actual} bytes on disk, manifest committed {size}")
    return manifest


def _write_table(df: pl.DataFrame, name: str, out_dir: Path) -> dict[str, Any]:
    df = df.select(list(SCHEMAS[name])).sort(SORT_KEYS[name])
    path = out_dir / f"{name}.parquet"
    df.write_parquet(path, compression="zstd", statistics=True)
    return {"file": path.name, "rows": df.height, "sha256": sha256_file(path)}


def _check_unique(df: pl.DataFrame, name: str) -> None:
    keys = UNIQUE_KEYS[name]
    dupes = df.height - df.select(keys).unique().height
    if dupes:
        raise SnapshotError(f"{name}: {dupes} duplicate rows on {keys}")


# --------------------------------------------------------------------------- entry point
def build_snapshot(
    raw_dir: Path,
    snapshots_dir: Path,
    *,
    allow_incomplete: bool = False,
    force: bool = False,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> SnapshotResult:
    """Build, validate and atomically publish a snapshot; returns its version and manifest."""
    from .validate import validate_snapshot  # duckdb is imported only when validating

    raw_manifest = read_raw_manifest(raw_dir, allow_incomplete=allow_incomplete)
    crawl_date = _parse_iso(raw_manifest["crawl_date"])
    finished = raw_manifest.get("crawl_finished_at")
    stats: dict[str, int] = {}

    logger.info("reading raw crawl", extra={"raw_dir": str(raw_dir)})
    submissions, seen_problems, per_handle = build_submissions(raw_dir, stats)
    problems = build_problems(raw_dir, seen_problems)
    del seen_problems
    contests, rating_changes = build_contests(raw_dir, stats)
    users = build_users(raw_dir, per_handle)
    tables = {
        "users": users,
        "submissions": submissions,
        "contests": contests,
        "rating_changes": rating_changes,
        "problems": problems,
    }
    for name, df in tables.items():
        _check_unique(df, name)

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=snapshots_dir))
    tmp.chmod(0o755)  # mkdtemp creates 0700
    try:
        table_meta = {name: _write_table(df, name, tmp) for name, df in tables.items()}
        del tables, users, submissions, contests, rating_changes, problems
        digest = hashlib.sha256(
            "".join(f"{n}:{table_meta[n]['sha256']};" for n in TABLES).encode()
        ).hexdigest()
        version = f"{crawl_date:%Y%m%dT%H%M%SZ}-{digest[:8]}"
        validation = validate_snapshot(tmp, table_meta, crawl_finished_at=finished)
        manifest: dict[str, Any] = {
            "format": SNAPSHOT_FORMAT,
            "version": version,
            # The crawl date C (PLAN.md §5.5): every split is relative to it.
            "crawl_date": crawl_date.isoformat(timespec="seconds"),
            "crawl_date_ts": int(crawl_date.timestamp()),
            "crawl_finished_at": finished,
            "created_at": clock().isoformat(timespec="seconds"),
            "source": {
                "raw_dir": str(raw_dir),
                "status": raw_manifest.get("status"),
                "limit": raw_manifest.get("limit"),
                "items": raw_manifest.get("items"),
                "files": {
                    fname: {"bytes": size, "sha256": sha256_file(raw_dir / fname)}
                    for fname, size in sorted(raw_manifest.get("files", {}).items())
                },
                "sample_seed": (raw_manifest.get("sample") or {}).get("seed"),
            },
            "tables": table_meta,
            "content_sha256": digest,
            "build_stats": stats,
            "validation": validation,
        }
        (tmp / SNAPSHOT_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")

        final = snapshots_dir / version
        created = True
        if final.exists():
            if not force:
                logger.info("identical snapshot already exists", extra={"version": version})
                shutil.rmtree(tmp)
                created = False
                manifest = json.loads((final / SNAPSHOT_MANIFEST).read_text("utf-8"))
            else:
                shutil.rmtree(final)
        if created:
            os.replace(tmp, final)
        _write_latest(snapshots_dir, version)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return SnapshotResult(version=version, path=final, manifest=manifest, created=created)


def _write_latest(snapshots_dir: Path, version: str) -> None:
    tmp = snapshots_dir / f".{LATEST_FILE}.tmp"
    tmp.write_text(version + "\n", "utf-8")
    os.replace(tmp, snapshots_dir / LATEST_FILE)


def latest_snapshot(snapshots_dir: Path) -> Path:
    """Directory of the snapshot named in ``LATEST`` (what training reads)."""
    pointer = snapshots_dir / LATEST_FILE
    if not pointer.exists():
        raise SnapshotError(f"{pointer} is missing: run `make dataset` first")
    return snapshots_dir / pointer.read_text("utf-8").strip()
