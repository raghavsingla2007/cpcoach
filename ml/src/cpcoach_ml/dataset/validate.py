"""Snapshot validation with DuckDB, reading the *written* Parquet files back.

Using a second reader (not the Polars frames that produced the files) checks that the files are
readable and complete. Hard checks raise ``SnapshotError``; the counts end up in the manifest
and in the ``cpcoach-ml dataset`` log.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from .snapshot import TABLES, SnapshotError

# Submissions may be created while the crawl is still running, but never after it ended.
_CLOCK_SLACK_S = 3600


def validate_snapshot(
    snapshot_dir: Path, table_meta: dict[str, dict[str, Any]], *, crawl_finished_at: str | None
) -> dict[str, Any]:
    con = duckdb.connect(":memory:")
    try:
        for name in TABLES:
            path = (snapshot_dir / f"{name}.parquet").as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")

        def scalar(sql: str) -> Any:
            row = con.execute(sql).fetchone()
            return None if row is None else row[0]

        counts: dict[str, Any] = {
            name: int(scalar(f"SELECT count(*) FROM {name}")) for name in TABLES
        }
        counts |= {
            "users_with_submissions": scalar("SELECT count(*) FROM users WHERE has_submissions"),
            "submission_handles": scalar("SELECT count(DISTINCT handle) FROM submissions"),
            "contests_finished": scalar("SELECT count(*) FROM contests WHERE phase = 'FINISHED'"),
            "contests_with_rating_changes": scalar(
                "SELECT count(*) FROM contests WHERE rating_changes_rows > 0"
            ),
            "rating_change_handles": scalar("SELECT count(DISTINCT handle) FROM rating_changes"),
            "problems_in_problemset": scalar("SELECT count(*) FROM problems WHERE in_problemset"),
            "problems_rated": scalar("SELECT count(*) FROM problems WHERE rating IS NOT NULL"),
            "submissions_ok": scalar("SELECT count(*) FROM submissions WHERE verdict = 'OK'"),
            "submissions_no_verdict": scalar(
                "SELECT count(*) FROM submissions WHERE verdict IS NULL"
            ),
            "submissions_gym": scalar(
                "SELECT count(*) FROM submissions WHERE problem_contest_id >= 100000"
            ),
            "submissions_problem_not_in_problemset": scalar(
                "SELECT count(*) FROM submissions s JOIN problems p USING (problem_key) "
                "WHERE NOT p.in_problemset"
            ),
        }
        first, last = con.execute(
            "SELECT min(created_at), max(created_at) FROM submissions"
        ).fetchone() or (None, None)
        counts["submissions_first_at"] = first
        counts["submissions_last_at"] = last

        finished_ts = (
            int(datetime.fromisoformat(crawl_finished_at).timestamp())
            if crawl_finished_at
            else None
        )
        failures = {
            # Every table round-trips with the row count that was written.
            **{f"rows_match_{name}": counts[name] != table_meta[name]["rows"] for name in TABLES},
            "submissions_of_unsampled_handles": scalar(
                "SELECT count(*) FROM submissions s ANTI JOIN users u USING (handle)"
            ),
            "submissions_without_problem": scalar(
                "SELECT count(*) FROM submissions s ANTI JOIN problems p USING (problem_key)"
            ),
            "rating_changes_without_contest": scalar(
                "SELECT count(*) FROM rating_changes r ANTI JOIN contests c ON r.contest_id = c.id"
            ),
            "users_submission_count_mismatch": scalar(
                "SELECT count(*) FROM users u LEFT JOIN "
                "(SELECT handle, count(*) AS n FROM submissions GROUP BY handle) s USING (handle) "
                "WHERE u.n_submissions < coalesce(s.n, 0)"
            ),
            "submissions_after_crawl": (
                scalar(
                    "SELECT count(*) FROM submissions "
                    f"WHERE created_at > {finished_ts + _CLOCK_SLACK_S}"
                )
                if finished_ts is not None
                else 0
            ),
        }
    finally:
        con.close()

    failed = {k: int(v) for k, v in failures.items() if v}
    if failed:
        raise SnapshotError(f"snapshot validation failed: {failed}")
    return {"counts": counts, "checks_passed": sorted(failures)}
